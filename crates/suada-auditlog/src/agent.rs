//! [`Audit`]: an agent's tool calls, rulings and rejections, audited.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;

use futures_util::FutureExt as _;
use serde_json::value::RawValue;
use suada_agent::{AgentBuilder, ApprovalOutcome, JudgedCall, Permission};
use suada_agent::{Verdict, VerdictHook, VerdictKind, calling_agent};
use suada_core::BoxFuture;
use suada_tools::middleware::Middleware;
use suada_tools::{Tool, ToolCx, ToolDescriptor, ToolError, ToolErrorKind, ToolOutput};
use tokio::time::Instant;

use crate::error::{Chain, Error};
use crate::event::{
    Action, Actor, Approval, ApprovalDecision, Event, MAX_ID, MAX_NAME, MAX_TEXT, Outcome,
    PolicyDecision, Ruling, SecurityViolation, ToolInvocation, clip,
};
use crate::log::AuditLog;

/// Who is behind a session. An [`Actor`] is everyone's, for a program with
/// one tenant; a closure looks the session up:
///
/// ```
/// use suada_auditlog::{Actor, Actors};
///
/// // Sessions here are called `tenant/user/conversation`.
/// let actors = |session: &str| {
///     let mut parts = session.split('/');
///     let tenant = parts.next().unwrap_or("unknown");
///     Actor::tenant(tenant).with_actor(parts.next().unwrap_or("unknown"))
/// };
/// assert_eq!(actors.actor("acme/alice/7").tenant_id, "acme");
/// ```
pub trait Actors: Send + Sync {
    /// Who acts in the session `session_key`: that of the user, also for
    /// what a worker does. Called for every event, on the agent's loop:
    /// keep it quick.
    fn actor(&self, session_key: &str) -> Actor;
}

impl Actors for Actor {
    fn actor(&self, _: &str) -> Actor {
        self.clone()
    }
}

impl<F: Fn(&str) -> Actor + Send + Sync> Actors for F {
    fn actor(&self, session_key: &str) -> Actor {
        self(session_key)
    }
}

tokio::task_local! {
    /// Who acts in the current task, whatever the session says.
    static ACTING: Actor;
}

impl Actor {
    /// Does `work` as this actor: what an [`Audit`] records meanwhile names
    /// it, whatever its [`Actors`] say. For what a session key does not
    /// tell: the address a request came from, or the manager who resumes
    /// another user's run.
    ///
    /// ```no_run
    /// # use std::collections::HashMap;
    /// use futures_util::StreamExt as _;
    /// use suada_agent::{Agent, Decision};
    /// use suada_auditlog::Actor;
    ///
    /// # async fn example(agent: Agent) -> Result<(), suada_agent::AgentError> {
    /// let waiting = agent.pending_approvals("acme/alice/7").await?;
    /// let approve = waiting.into_iter().map(|a| (a.id, Decision::Approve));
    /// let approve: HashMap<_, _> = approve.collect();
    /// let manager = Actor::tenant("acme").with_actor("bob");
    /// manager
    ///     .scope(async {
    ///         let mut run = agent.resume("acme/alice/7", approve);
    ///         while let Some(event) = run.next().await { /* ... */ }
    ///     })
    ///     .await;
    /// # Ok(()) }
    /// ```
    ///
    /// It covers the current task: poll the run's stream inside `work`.
    /// Work a run leaves to the background is recorded as the session's.
    pub async fn scope<F: Future>(self, work: F) -> F::Output {
        ACTING.scope(self, work).await
    }
}

/// How much of a tool call its record holds. Arguments and results are
/// often personal data: ask for more only where the trail needs it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Detail {
    /// Who, which tool, how it ended, how long it took, and the arguments'
    /// fingerprint when the log has a key.
    #[default]
    Metadata,
    /// The arguments too, cut at 4 KiB.
    Request,
    /// And what the tool returned, or the error's message.
    Full,
}

/// Audits agents: every tool call that ran, every ruling of the permission
/// policy, of plan mode and of a human, and every run or model call a hook
/// rejected.
///
/// A call the model got wrong leaves no record, for nothing was done or
/// decided: of a tool there is none of, or whose references do not
/// resolve. Nor does one that repeats another of its turn and shares its
/// result.
///
/// ```
/// # use std::sync::Arc;
/// use suada_agent::Agent;
/// use suada_auditlog::{Actor, Audit, AuditLog, JsonLines};
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), suada_auditlog::Error> {
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
/// let log = AuditLog::builder(JsonLines::new(std::io::stderr())).build()?;
/// let audit = Audit::builder(log.clone(), Actor::tenant("acme")).build();
/// let agent = audit.instrument(Agent::builder(llm, sessions)).build();
/// // ...
/// log.close().await?;
/// # Ok(())
/// # }
/// ```
///
/// Events are [offered](AuditLog::offer): an agent does not wait for its
/// audit, unless it must ([`fail_closed`](AuditBuilder::fail_closed)). One
/// that cannot be queued is logged as an error through [`tracing`].
#[derive(Clone)]
pub struct Audit {
    /// One for all clones: by it, an agent instrumented twice is audited
    /// once.
    shared: Arc<Shared>,
}

struct Shared(Arc<Inner>);

type DetailOf = dyn Fn(&ToolDescriptor) -> Option<Detail> + Send + Sync;

struct Inner {
    log: AuditLog,
    actors: Box<dyn Actors>,
    detail: Box<DetailOf>,
    fail_closed: bool,
    allowed: bool,
}

impl Audit {
    /// Starts configuring an audit into `log`, of what `actors` do.
    pub fn builder(log: AuditLog, actors: impl Actors + 'static) -> AuditBuilder {
        AuditBuilder {
            inner: Inner {
                log,
                actors: Box::new(actors),
                detail: Box::new(|_| Some(Detail::Metadata)),
                fail_closed: false,
                allowed: false,
            },
        }
    }

    /// Audits the agent `builder` makes, whatever is set on it later. The
    /// rulings on its workers' calls are audited with it, but not what
    /// their tools do: instrument each worker's agent too, with this same
    /// `Audit`, and nothing is recorded twice.
    pub fn instrument(&self, builder: AgentBuilder) -> AgentBuilder {
        let tools = Arc::clone(&self.shared) as Arc<dyn Middleware>;
        let verdicts = Arc::clone(&self.shared) as Arc<dyn VerdictHook>;
        builder.outer_tool_layer(tools).on_verdict(verdicts)
    }
}

impl fmt::Debug for Audit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.shared.0.fmt(f)
    }
}

impl fmt::Debug for Inner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: actors and the detail policy are closures.
        f.debug_struct("Audit")
            .field("log", &self.log)
            .field("fail_closed", &self.fail_closed)
            .field("allowed", &self.allowed)
            .finish_non_exhaustive()
    }
}

/// Configures an [`Audit`].
#[derive(Debug)]
#[must_use = "call `build`"]
pub struct AuditBuilder {
    inner: Inner,
}

impl AuditBuilder {
    /// Records this much of every tool call; [`Detail::Metadata`] unless
    /// set.
    pub fn detail(self, detail: Detail) -> Self {
        self.detail_of(move |_| Some(detail))
    }

    /// Decides per tool how much is recorded, `None` for nothing. Asked
    /// once per tool, when the agent is built.
    pub fn detail_of(
        mut self,
        detail: impl Fn(&ToolDescriptor) -> Option<Detail> + Send + Sync + 'static,
    ) -> Self {
        self.inner.detail = Box::new(detail);
        self
    }

    /// No record, no action: a tool runs only once a `started` record of
    /// the call is stored, and fails without running if it cannot be. Each
    /// call then waits for the sink. Rulings and approvals are not waited
    /// for: they stop nothing. Off by default.
    pub const fn fail_closed(mut self, yes: bool) -> Self {
        self.inner.fail_closed = yes;
        self
    }

    /// Records the policy's `allow` rulings too, not only `deny` and
    /// `confirm`. Off by default.
    pub const fn record_allowed(mut self, yes: bool) -> Self {
        self.inner.allowed = yes;
        self
    }

    /// The audit.
    pub fn build(self) -> Audit {
        Audit {
            shared: Arc::new(Shared(Arc::new(self.inner))),
        }
    }
}

impl Inner {
    /// An event of whoever is behind `session_key`, done by `agent`. Names the model made up are cut
    /// to fit, so that no record is lost to a limit.
    fn event(&self, session_key: &str, agent: Option<&str>, action: impl Into<Action>) -> Event {
        let actor = ACTING
            .try_with(Actor::clone)
            .unwrap_or_else(|_| self.actors.actor(session_key));
        let mut event = Event::new(actor, action);
        if !session_key.is_empty() {
            event = event.with_session(clip(session_key, MAX_ID));
        }
        if let Some(agent) = agent {
            event = event.with_context("agent", clip(agent, MAX_TEXT));
        }
        event
    }

    /// The arguments' fingerprint, the same for a call's ruling, approval
    /// and run: of the text the tool is given, which has no space around it
    /// and is `{}` where the model gave none.
    fn fingerprint(&self, arguments: &str) -> Option<String> {
        self.log.fingerprint(match arguments.trim() {
            "" => "{}",
            trimmed => trimmed,
        })
    }

    fn offer(&self, event: &Event) {
        let kind = event.action.kind();
        if let Err(err) = self.log.offer(event) {
            tracing::error!(kind, error = %Chain(&err), "auditlog: event lost");
        }
    }

    fn policy(&self, call: JudgedCall<'_>, permission: Permission) -> Option<PolicyDecision> {
        let decision = match permission {
            Permission::Allow if self.allowed => Ruling::Allow,
            Permission::Deny => Ruling::Deny,
            Permission::Confirm => Ruling::Confirm,
            _ => return None,
        };
        Some(self.ruling(call, decision))
    }

    fn ruling(&self, call: JudgedCall<'_>, decision: Ruling) -> PolicyDecision {
        let mut ruled = PolicyDecision::new(clip(call.tool, MAX_NAME), decision);
        ruled.call_id = Some(clip(call.id, MAX_ID));
        ruled.args_hmac = self.fingerprint(call.arguments);
        ruled
    }

    fn approval(&self, call: JudgedCall<'_>, outcome: ApprovalOutcome) -> Action {
        let decision = match outcome {
            ApprovalOutcome::Approved => Approval::Approved,
            ApprovalOutcome::Answered => Approval::Answered,
            ApprovalOutcome::TimedOut => Approval::TimedOut,
            ApprovalOutcome::Cancelled => Approval::Cancelled,
            ApprovalOutcome::NoApprover => Approval::NoApprover,
            // Whatever is added later, only an approval is one.
            _ => Approval::Denied,
        };
        let mut ruled = ApprovalDecision::new(clip(call.tool, MAX_NAME), decision);
        ruled.call_id = Some(clip(call.id, MAX_ID));
        ruled.args_hmac = self.fingerprint(call.arguments);
        ruled.into()
    }
}

impl VerdictHook for Shared {
    fn on_verdict(&self, verdict: &Verdict<'_>) {
        let action = match verdict.kind {
            VerdictKind::Policy { call, permission } => {
                self.0.policy(call, permission).map(Into::into)
            }
            VerdictKind::PlanMode { call } => {
                let mut ruled = self.0.ruling(call, Ruling::Deny);
                ruled.policy = Some("plan_mode".to_owned());
                Some(ruled.into())
            }
            VerdictKind::Approval { call, outcome } => Some(self.0.approval(call, outcome)),
            VerdictKind::HookRejected { error } => {
                let mut violation = SecurityViolation::new("hook_rejected");
                violation.detail = Some(clip(&error.to_string(), MAX_TEXT));
                Some(violation.into())
            }
            _ => None,
        };
        let Some(action) = action else {
            return;
        };
        let event = self.0.event(verdict.session_key, verdict.agent, action);
        self.0.offer(&event);
    }
}

impl VerdictHook for Audit {
    fn on_verdict(&self, verdict: &Verdict<'_>) {
        self.shared.on_verdict(verdict);
    }
}

impl Middleware for Audit {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        self.shared.wrap(next)
    }
}

impl Middleware for Shared {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        match (self.0.detail)(next.descriptor()) {
            None => next,
            Some(detail) => Arc::new(AuditedTool {
                next,
                detail,
                audit: Arc::clone(&self.0),
            }),
        }
    }
}

struct AuditedTool {
    next: Arc<dyn Tool>,
    detail: Detail,
    audit: Arc<Inner>,
}

impl AuditedTool {
    /// The record of a call before it has run, as if it never finished.
    fn invocation(&self, args: &RawValue, cx: &ToolCx) -> ToolInvocation {
        let tool = clip(&self.descriptor().name, MAX_NAME);
        let mut call = ToolInvocation::new(tool, Outcome::Cancelled);
        let id = |id: &str| (!id.is_empty()).then(|| clip(id, MAX_ID));
        call.call_id = id(&cx.model_call_id);
        call.correlation_id = id(&cx.call_id);
        call.args_hmac = self.audit.fingerprint(args.get());
        call.args = (self.detail >= Detail::Request).then(|| clip(args.get(), MAX_TEXT));
        call
    }

    /// Stores that `call` is about to run.
    async fn announce(&self, call: &ToolInvocation, cx: &ToolCx) -> Result<(), Error> {
        let mut started = call.clone();
        started.outcome = Outcome::Started;
        let event = self
            .audit
            .event(&cx.session_key, calling_agent(cx), started);
        self.audit.log.record(&event).await
    }
}

impl Tool for AuditedTool {
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let call = self.invocation(args, cx);
            // Before the announcement: a call cancelled while that is being
            // stored must not stay `started` for ever.
            let mut running = Running {
                audit: &self.audit,
                cx,
                start: Instant::now(),
                call: Some(call.clone()),
            };
            if self.audit.fail_closed
                && let Err(err) = self.announce(&call, cx).await
            {
                // It may be stored yet, by a sink that was too slow to say
                // so: the record that it did not run still follows.
                let name = &self.descriptor().name;
                let error = Chain(&err);
                tracing::error!(tool = %name, %error, "auditlog: call refused, not audited");
                let message = format!("{name} did not run: the call could not be audited");
                return Err(ToolError::permanent(message).with_source(err));
            }
            // The time to store the announcement is not the tool's.
            running.start = Instant::now();
            let work = async { self.next.call(args, cx).await };
            match AssertUnwindSafe(work).catch_unwind().await {
                Ok(result) => {
                    running.finished(&result, self.detail);
                    result
                }
                Err(panic) => {
                    running.panicked();
                    drop(running);
                    resume_unwind(panic)
                }
            }
        })
    }
}

/// A call under way. Recorded when dropped, so a call cut off by a
/// timeout or a cancelled run is on the trail too.
struct Running<'a> {
    audit: &'a Inner,
    cx: &'a ToolCx,
    start: Instant,
    call: Option<ToolInvocation>,
}

impl Running<'_> {
    fn panicked(&mut self) {
        if let Some(call) = &mut self.call {
            call.outcome = Outcome::Failure;
            call.error_kind = Some("panic".to_owned());
        }
    }

    fn finished(&mut self, result: &Result<ToolOutput, ToolError>, detail: Detail) {
        let Some(call) = &mut self.call else {
            return;
        };
        let full = detail >= Detail::Full;
        match result {
            Ok(output) => {
                call.outcome = Outcome::Success;
                call.result = full.then(|| clip(&output.text, MAX_TEXT));
            }
            Err(err) => {
                call.outcome = Outcome::Failure;
                call.error_kind = Some(kind_name(err.kind()).to_owned());
                // It may quote the arguments, or what a backend answered.
                call.error = full.then(|| clip(err.message(), MAX_TEXT));
            }
        }
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if let Some(mut call) = self.call.take() {
            call.duration = Some(self.start.elapsed());
            // `Actors` is the program's. Its panic, in a drop, could abort
            // the process.
            let record = || {
                let (session, agent) = (&self.cx.session_key, calling_agent(self.cx));
                self.audit.offer(&self.audit.event(session, agent, call));
            };
            if catch_unwind(AssertUnwindSafe(record)).is_err() {
                tracing::error!("auditlog: event lost, the actor lookup panicked");
            }
        }
    }
}

const fn kind_name(kind: ToolErrorKind) -> &'static str {
    match kind {
        ToolErrorKind::User => "user",
        ToolErrorKind::Transient => "transient",
        ToolErrorKind::Permanent => "permanent",
        ToolErrorKind::Timeout => "timeout",
        ToolErrorKind::Cancelled => "cancelled",
        _ => "other",
    }
}
