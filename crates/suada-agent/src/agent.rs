//! [`Agent`]: the configured loop, shared across sessions.

use std::collections::HashMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use suada_core::event::ErrorEvent;
use suada_core::memory::NoteStore;
use suada_core::{LlmProvider, Message, Role, SessionManager};
use suada_tools::middleware::Middleware;
use suada_tools::{Registry, Selector};
use tracing::{Instrument as _, Span};

use crate::anti_loop::LoopPolicy;
use crate::approval::{ApprovalRequest, Approver, Decision, PlanApprover};
use crate::budget::{BudgetLimit, BudgetTracker};
use crate::compaction::Compactor;
use crate::content::ContentCapture;
use crate::context::{DEFAULT_COMPACTION_WINDOW, Policy, PromptCache, tool_tokens};
use crate::cost::ModelPricing;
use crate::dynamic::DynamicContext;
use crate::error::AgentError;
use crate::gate::{GateConfig, PlanModes};
use crate::hint::ToolErrorFormatter;
use crate::hooks::{
    EventHook, Hooks, HooksBuilder, LlmCallHook, RetryHook, RunHook, ToolResultHook,
};
use crate::inbox::Inbox;
use crate::lineage::{Inherited, Lineage};
use crate::memory::{Background, Consolidator, Memory, MemoryConfig, MemoryScope};
use crate::permission::PermissionPolicy;
use crate::profile::ProfileSummarizer;
use crate::reflect::Reflection;
use crate::retry::RetryPolicy;
use crate::session_lock::SessionLocks;
use crate::sink::{AnswerSink, Observed, Queue, RunStream, Sink, StreamSink};
use crate::turn::{Start, Turn};
use crate::verdict::VerdictHook;

/// Iterations a run may take when the builder does not set a cap.
const DEFAULT_MAX_ITERS: NonZeroU32 = NonZeroU32::MIN.saturating_add(14);

/// Tool calls of one wave that run at once when the builder does not set a
/// cap. Waves are usually smaller, so the cap only bites on wide fan-outs.
const DEFAULT_MAX_PARALLEL_TOOL_CALLS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(7);

/// An agent: a model, its tools and a session store, driven as a `ReAct`
/// loop. Cheap to clone and safe to share; one `Agent` serves any number of
/// concurrent sessions.
///
/// Runs on one session key take turns: a run started while another on the
/// key is in progress waits for it to end (or for its stream to be
/// dropped), so neither saves over the other's turn. This holds for one
/// `Agent` and its clones; agents in other processes sharing a store are
/// not coordinated.
///
/// ```
/// # futures_executor::block_on(async {
/// use std::sync::Arc;
///
/// use suada_agent::Agent;
/// use suada_core::Message;
/// use suada_history::InMemorySessions;
/// use suada_llm::fake::{ScriptedProvider, Turn};
///
/// let llm = Arc::new(ScriptedProvider::new([Turn::text("Hello!")]));
/// let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
/// let agent = Agent::builder(llm, sessions).build();
///
/// let answer = agent.answer("session-1", Message::user("hi")).await?;
/// assert_eq!(answer, "Hello!");
/// # Ok::<(), suada_agent::AgentError>(())
/// # }).unwrap();
/// ```
#[derive(Clone)]
pub struct Agent {
    inner: Arc<Inner>,
}

/// Everything a run reads. Immutable once built.
pub(crate) struct Inner {
    /// What traces call the agent.
    pub(crate) llm: Arc<dyn LlmProvider>,
    pub(crate) sessions: Arc<dyn SessionManager>,
    pub(crate) tools: Registry,
    pub(crate) max_iters: NonZeroU32,
    pub(crate) limits: ToolLimits,
    pub(crate) retry: Option<RetryPolicy>,
    /// Whether requests carry the tool-chaining hint: enabled, and the
    /// agent has two or more tools to chain.
    pub(crate) chaining_hint: bool,
    pub(crate) error_formatter: Option<Box<dyn ToolErrorFormatter>>,
    pub(crate) reflection: Option<Reflection>,
    pub(crate) loop_policy: LoopPolicy,
    pub(crate) session_locks: SessionLocks,
    pub(crate) context: ContextConfig,
    /// What the agents its tools run take from this one.
    pub(crate) settings: Arc<Inherited>,
    /// The thinking budget every model call asks for.
    pub(crate) thinking_budget: Option<NonZeroU32>,
    pub(crate) gate: GateConfig,
    /// Whether any call can stop at the gate: a permission policy is set,
    /// or a tool requires confirmation. Without either, a wave skips the
    /// gated-duplicate scan.
    pub(crate) may_gate: bool,
    pub(crate) plan_modes: PlanModes,
    pub(crate) hooks: Hooks,
    pub(crate) memory: MemoryWiring,
    /// Narrows the tools each run offers to those its task needs.
    pub(crate) selector: Option<Selector>,
    emit_thoughts: bool,
    /// Set once the missing-approval-handler warning has been logged.
    pub(crate) warned_unconfirmed: AtomicBool,
}

/// Cross-session memory: where runs read notes, the scope they read, and
/// the consolidation after them.
#[derive(Default)]
pub(crate) struct MemoryWiring {
    pub(crate) notes: Option<Memory>,
    pub(crate) scope: Option<Box<dyn MemoryScope>>,
    pub(crate) consolidator: Option<Arc<Consolidator>>,
    /// Keeps each session's behavior profile; not scoped like the notes.
    pub(crate) profiles: Option<Arc<ProfileSummarizer>>,
    pub(crate) background: Background,
}

impl MemoryWiring {
    /// Whether runs touch memory at all.
    pub(crate) const fn is_set(&self) -> bool {
        self.notes.is_some() || self.consolidator.is_some()
    }

    /// The scope of `session_key`: the session key itself unless a
    /// [`MemoryScope`] says otherwise; `None` leaves memory alone.
    pub(crate) fn scope_of(&self, session_key: &str) -> Option<String> {
        // An empty scope fails closed either way (Go: `""` loads nothing).
        match &self.scope {
            Some(scope) => scope.scope(session_key).filter(|s| !s.is_empty()),
            None => (!session_key.is_empty()).then(|| session_key.to_owned()),
        }
    }
}

impl fmt::Debug for MemoryWiring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the scope is a trait object.
        f.debug_struct("MemoryWiring")
            .field("notes", &self.notes)
            .field("scope", &self.scope.is_some())
            .field("consolidator", &self.consolidator)
            .field("profiles", &self.profiles)
            .field("background", &self.background)
            .finish()
    }
}

impl Agent {
    /// A builder for an agent on `llm` that stores sessions in `sessions`.
    pub fn builder(llm: Arc<dyn LlmProvider>, sessions: Arc<dyn SessionManager>) -> AgentBuilder {
        AgentBuilder {
            llm,
            sessions,
            tools: Registry::default(),
            tool_layers: Vec::new(),
            outer_tool_layers: Vec::new(),
            max_iters: DEFAULT_MAX_ITERS,
            limits: ToolLimits::default(),
            retry: None,
            chaining_hint: true,
            error_formatter: None,
            reflection: None,
            loop_policy: LoopPolicy::new(),
            history_window: None,
            token_budget: None,
            prompt_cache: PromptCache::Conversation,
            compactor: None,
            settings: Inherited::default(),
            thinking_budget: None,
            gate: GateConfig::default(),
            hooks: HooksBuilder::default(),
            memory: MemoryWiring::default(),
            selector: None,
            emit_thoughts: true,
        }
    }

    /// Starts a run that adds `input` to the session `session_key` and
    /// streams what happens until the final answer.
    ///
    /// The run makes progress only while the stream is polled, and the
    /// stream ends with [`DoneEvent`](suada_core::event::DoneEvent) or
    /// [`ErrorEvent`]. Dropping it cancels the run; see [`RunStream`].
    ///
    /// ```
    /// # futures_executor::block_on(async {
    /// use std::sync::Arc;
    ///
    /// use futures_util::StreamExt as _;
    /// use suada_agent::Agent;
    /// use suada_core::Message;
    /// use suada_core::event::EventKind;
    /// use suada_history::InMemorySessions;
    /// use suada_llm::fake::{ScriptedProvider, Turn};
    ///
    /// let llm = Arc::new(ScriptedProvider::new([Turn::text("Hello!")]));
    /// let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    ///
    /// let mut run = agent.run("session-1", Message::user("hi"));
    /// while let Some(ev) = run.next().await {
    ///     match ev.kind {
    ///         EventKind::Content(c) => print!("{}", c.text),
    ///         EventKind::Error(e) => return Err(e.message),
    ///         _ => {}
    ///     }
    /// }
    /// # Ok::<(), String>(())
    /// # }).unwrap();
    /// ```
    pub fn run(&self, session_key: impl Into<String>, input: Message) -> RunStream {
        self.stream(session_key.into(), Start::Input(input))
    }

    /// Decides the tool calls a run left waiting on deferred approvals (see
    /// [`AgentBuilder::defer_approvals`]) and carries that run on: approved
    /// calls run, denied ones get the denial result, a call given an
    /// [`Answer`](Decision::Answer) has that text for its result and does not
    /// run, calls of the turn that waited behind an approval run now, and a
    /// waiting call with no decision is asked again (deferred again). Once
    /// every call of the turn has a result, the loop goes on as in a run,
    /// and later calls are gated afresh. `decisions` maps the ID of a
    /// waiting call, from the
    /// [`ActionRequiredEvent`](suada_core::event::ActionRequiredEvent) or
    /// [`pending_approvals`](Self::pending_approvals), to the decision. No
    /// later call has that ID, so a decision that comes late, or twice, is
    /// refused.
    ///
    /// The waiting calls are read from the stored history, so this works
    /// from any process sharing the store, after a restart too. The stream
    /// opens with a
    /// [`ContinuedEvent`](suada_core::event::ContinuedEvent). It ends with
    /// [`AgentError::NothingToResume`] when no call waits, and
    /// [`AgentError::UnknownApproval`] when a decision names a call that
    /// does not wait, without storing anything. Runs on one session take
    /// turns, so two resumes of one turn never both run a call.
    pub fn resume(
        &self,
        session_key: impl Into<String>,
        decisions: HashMap<String, Decision>,
    ) -> RunStream {
        self.stream(session_key.into(), Start::Resume(decisions))
    }

    /// Carries on from the stored history without a new message: after a
    /// run that stopped at the iteration or tool-call cap, failed, or was
    /// cut off. Tool calls left without a result are answered as
    /// interrupted first. The stream opens with a
    /// [`ContinuedEvent`](suada_core::event::ContinuedEvent); a session
    /// that ended on a final answer (or is empty) ends it with
    /// [`AgentError::NothingToContinue`] instead, storing nothing.
    pub fn continue_run(&self, session_key: impl Into<String>) -> RunStream {
        self.stream(session_key.into(), Start::Continue)
    }

    /// Answers the last user message again: the history is cut back to
    /// before it (keeping no half tool turn) and the message is run anew,
    /// replacing what followed it. The stream opens with a
    /// [`RegeneratedEvent`](suada_core::event::RegeneratedEvent) naming the
    /// superseded answer; a session without a user message ends it with
    /// [`AgentError::NothingToRegenerate`], storing nothing. Spend already
    /// recorded in a [`BudgetTracker`] is not refunded.
    pub fn regenerate(&self, session_key: impl Into<String>) -> RunStream {
        self.stream(session_key.into(), Start::Regenerate)
    }

    fn stream(&self, key: String, start: Start) -> RunStream {
        let inner = Arc::clone(&self.inner);
        let queue = Arc::new(Queue::new(inner.emit_thoughts));
        let stream = StreamSink::new(Arc::clone(&queue));
        let run = async move {
            let lineage = Arc::new(Lineage::root(key, &inner.settings));
            let mut sink = Observed::new(stream, &inner.hooks.on_event, &lineage.key);
            let result = Turn::new(&inner, &lineage, &mut sink).run(start).await;
            if let Err(err) = result {
                sink.emit(ErrorEvent::new(err).into()).await;
            }
        };
        // The run starts when the stream is first polled, often elsewhere
        // (a streaming HTTP body): it belongs to the span it was asked in.
        RunStream::new(Box::pin(run.instrument(Span::current())), queue)
    }

    /// Waits until the memory consolidations and behavior profiles that
    /// runs started in the background (see
    /// [`AgentBuilder::memory_consolidator`] and
    /// [`AgentBuilder::profile_summarizer`]) have finished, those started
    /// meanwhile included. Call it before the process exits, after new runs
    /// have stopped: the tokio runtime drops background work when it shuts
    /// down, and dropping the agent cancels it. It stops nothing and the
    /// agent stays usable; bound the wait with `tokio::time::timeout` when
    /// a consolidation's model or store may hang.
    pub async fn shutdown(&self) {
        self.inner.memory.background.idle().await;
    }

    /// The tool calls of the session's last turn that wait on a deferred
    /// approval, one per distinct call (identical calls share a decision),
    /// to ask again after a restart or to route a reply to
    /// [`resume`](Self::resume).
    ///
    /// # Errors
    ///
    /// [`AgentError::LoadHistory`] if the history cannot be read.
    pub async fn pending_approvals(
        &self,
        session_key: &str,
    ) -> Result<Vec<ApprovalRequest>, AgentError> {
        let history = self
            .inner
            .sessions
            .history(session_key)
            .await
            .map_err(AgentError::LoadHistory)?;
        Ok(crate::turn::awaiting_approval(
            &self.inner,
            &session_key.into(),
            &history,
        ))
    }

    /// Copies the session up to its last user message into a new session
    /// and returns the new key (`<key>-fork-<8 hex digits>`): "redo my
    /// last turn" without losing the original. Run the new session with
    /// another message. The copy is the store's
    /// [`fork`](SessionManager::fork), so whatever else the store keeps per
    /// session comes along as it decides. Waits for a run in progress on
    /// the session to end.
    ///
    /// # Errors
    ///
    /// [`AgentError::NothingToFork`] when the session has no user message;
    /// [`AgentError::LoadHistory`] or [`AgentError::SaveHistory`] when the
    /// store fails.
    pub async fn fork_at_last_user(&self, session_key: &str) -> Result<String, AgentError> {
        let inner = &self.inner;
        let _session = inner.session_locks.lock(session_key).await;
        let history = inner
            .sessions
            .history(session_key)
            .await
            .map_err(AgentError::LoadHistory)?;
        let Some(user) = history.iter().rposition(|m| m.role == Role::User) else {
            return Err(AgentError::NothingToFork {
                session: session_key.to_owned(),
            });
        };
        // A random name could, however rarely, be a session already: draw
        // again rather than overwrite it, holding the name's lock so a run
        // cannot start on it between the check and the save.
        let (fork, _fork_session) = loop {
            let fork = format!("{session_key}-fork-{:08x}", fastrand::u32(..));
            let lock = inner.session_locks.lock(&fork).await;
            let taken = inner
                .sessions
                .history(&fork)
                .await
                .map_err(AgentError::LoadHistory)?;
            if crate::turn::is_fresh(&taken) {
                break (fork, lock);
            }
        };
        inner
            .sessions
            .fork(session_key, user, &fork)
            .await
            .map_err(AgentError::SaveHistory)?;
        Ok(fork)
    }

    /// The store the agent keeps its sessions in.
    pub fn sessions(&self) -> &Arc<dyn SessionManager> {
        &self.inner.sessions
    }

    /// Puts the session `session_key` in plan mode, or takes it out. In
    /// plan mode the model is told to answer with a plan and offered an
    /// `exit_plan_mode` tool to submit it; every other tool call is
    /// refused. A submitted plan goes to the
    /// [`plan_approver`](AgentBuilder::plan_approver): approved, the session
    /// leaves plan mode and the run goes on with its tools; denied, the
    /// model is asked to revise. Takes effect at the next model or tool
    /// call, in a run in progress too.
    ///
    /// The mode lives in this agent (and its clones), not in the store: a
    /// restart forgets it. Turn it off when a session is deleted, or the
    /// entry stays.
    pub fn set_plan_mode(&self, session_key: &str, on: bool) {
        self.inner.plan_modes.set(session_key, on);
    }

    /// Whether the session `session_key` is in plan mode; see
    /// [`set_plan_mode`](Self::set_plan_mode).
    pub fn is_plan_mode(&self, session_key: &str) -> bool {
        self.inner.plan_modes.is_on(session_key)
    }

    /// Runs `input` to completion and returns the answer text: the
    /// content of the run's last model response, or the self-critique
    /// revision that replaced it (see [`AgentBuilder::reflect`]). Text a
    /// response streamed before calling tools is left out; [`Agent::run`]
    /// shows every [`ContentEvent`](suada_core::event::ContentEvent).
    ///
    /// # Errors
    ///
    /// The [`AgentError`] that ended the run.
    pub async fn answer(&self, session_key: &str, input: Message) -> Result<String, AgentError> {
        let lineage = Lineage::root(session_key, &self.inner.settings);
        let (sink, result) = self
            .run_into(AnswerSink::default(), lineage, None, input)
            .await;
        result.map(|()| sink.text)
    }

    /// The agent's own settings, for a [`Lineage`].
    pub(crate) fn settings(&self) -> &Arc<Inherited> {
        &self.inner.settings
    }

    /// Whether the agent's thoughts are streamed.
    pub(crate) fn emits_thoughts(&self) -> bool {
        self.inner.emit_thoughts
    }

    /// Runs `input` where `lineage` says, every event going into `sink`,
    /// and hands the sink back. The error that ended the run is returned,
    /// and its event delivered without it.
    pub(crate) async fn run_into<S: Sink>(
        &self,
        sink: S,
        lineage: Lineage,
        inbox: Option<Inbox>,
        input: Message,
    ) -> (S, Result<(), AgentError>) {
        let lineage = Arc::new(lineage);
        let mut sink = Observed::new(sink, &self.inner.hooks.on_event, &lineage.key);
        let result = Turn::new(&self.inner, &lineage, &mut sink)
            .with_inbox(inbox)
            .run(Start::Input(input))
            .await;
        if let Err(err) = &result {
            let event = ErrorEvent {
                message: ErrorEvent::message_for(err),
                error: None,
            };
            sink.emit(event.into()).await;
        }
        (sink.sink, result)
    }
}

impl fmt::Debug for Agent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the provider and store are trait objects.
        f.debug_struct("Agent")
            .field("name", &self.inner.settings.name)
            .field("tools", &self.inner.tools)
            .field("max_iters", &self.inner.max_iters)
            .field("limits", &self.inner.limits)
            .field("retry", &self.inner.retry)
            .field("chaining_hint", &self.inner.chaining_hint)
            .field(
                "tool_error_formatter",
                &self.inner.error_formatter.is_some(),
            )
            .field("reflection", &self.inner.reflection)
            .field("loop_policy", &self.inner.loop_policy)
            .field("context", &self.inner.context)
            .field("settings", &self.inner.settings)
            .field("thinking_budget", &self.inner.thinking_budget)
            .field("gate", &self.inner.gate)
            .field("plan_modes", &self.inner.plan_modes)
            .field("hooks", &self.inner.hooks)
            .field("memory", &self.inner.memory)
            .field("selector", &self.inner.selector)
            .field("emit_thoughts", &self.inner.emit_thoughts)
            .finish_non_exhaustive()
    }
}

/// Configures an [`Agent`]. Start from [`Agent::builder`].
#[must_use = "call `build` to get an agent"]
pub struct AgentBuilder {
    llm: Arc<dyn LlmProvider>,
    sessions: Arc<dyn SessionManager>,
    tools: Registry,
    tool_layers: Vec<Box<dyn Middleware>>,
    outer_tool_layers: Vec<Arc<dyn Middleware>>,
    max_iters: NonZeroU32,
    limits: ToolLimits,
    retry: Option<RetryPolicy>,
    chaining_hint: bool,
    error_formatter: Option<Box<dyn ToolErrorFormatter>>,
    reflection: Option<Reflection>,
    loop_policy: LoopPolicy,
    history_window: Option<NonZeroUsize>,
    token_budget: Option<NonZeroU64>,
    prompt_cache: PromptCache,
    compactor: Option<Compactor>,
    settings: Inherited,
    thinking_budget: Option<NonZeroU32>,
    gate: GateConfig,
    hooks: HooksBuilder,
    memory: MemoryWiring,
    selector: Option<Selector>,
    emit_thoughts: bool,
}

/// What shapes the messages each request sends.
#[derive(Debug)]
pub(crate) struct ContextConfig {
    pub(crate) policy: Policy,
    /// Requests ask for a prompt-cache breakpoint after their system
    /// prompt.
    pub(crate) prompt_cache: PromptCache,
    pub(crate) compactor: Option<Compactor>,
}

/// How a run executes tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ToolLimits {
    /// Calls of one turn that run at once; `None` is unlimited.
    pub(crate) parallel: Option<NonZeroUsize>,
    /// Calls of one turn that run at all; `None` is unlimited.
    pub(crate) per_turn: Option<NonZeroUsize>,
    /// Calls of one run before it stops; `None` is unlimited.
    pub(crate) per_run: Option<NonZeroU32>,
    /// Start safe calls while the model is still streaming.
    pub(crate) speculative: bool,
}

impl Default for ToolLimits {
    fn default() -> Self {
        Self {
            parallel: Some(DEFAULT_MAX_PARALLEL_TOOL_CALLS),
            per_turn: None,
            per_run: None,
            speculative: false,
        }
    }
}

impl AgentBuilder {
    /// The tools the model may call. None by default.
    pub fn tools(mut self, tools: Registry) -> Self {
        self.tools = tools;
        self
    }

    /// Caps the model calls of one run. A run still asking for tools at the
    /// cap ends with [`AgentError::MaxIterations`]. Default 15.
    pub const fn max_iters(mut self, max_iters: NonZeroU32) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Caps how many tool calls of one model turn run at the same time;
    /// the rest wait for a free slot, so the turn's results are the same
    /// either way. `None` lifts the cap. Default 8.
    ///
    /// ```
    /// # use std::{num::NonZeroUsize, sync::Arc};
    /// # use suada_agent::Agent;
    /// # use suada_history::InMemorySessions;
    /// # use suada_llm::fake::ScriptedProvider;
    /// # let llm = Arc::new(ScriptedProvider::new([]));
    /// # let sessions = Arc::new(InMemorySessions::new());
    /// let agent = Agent::builder(llm, sessions)
    ///     .max_parallel_tool_calls(NonZeroUsize::new(4))
    ///     .build();
    /// ```
    pub const fn max_parallel_tool_calls(mut self, limit: Option<NonZeroUsize>) -> Self {
        self.limits.parallel = limit;
        self
    }

    /// Caps how many tool calls of one model turn run at all. Calls past
    /// the cap do not run; each is answered with an error result telling
    /// the model to ask for fewer. Unlimited by default.
    pub const fn max_tool_calls_per_turn(mut self, limit: NonZeroUsize) -> Self {
        self.limits.per_turn = Some(limit);
        self
    }

    /// Caps the tool calls of one run. The turn that reaches the cap still
    /// runs all its calls. The model is then asked once more, with tools
    /// forbidden ([`ToolChoice::None`](suada_core::ToolChoice::None)) and an
    /// instruction to answer from the results it has and to say what is
    /// unfinished; that call counts toward
    /// [`max_iters`](Self::max_iters). If no iteration is left, or the reply
    /// is empty or still asks for tools, the run ends with
    /// [`AgentError::ToolCallsExhausted`] and nothing more is stored.
    /// Either way a
    /// [`LimitExhaustedEvent`](suada_core::event::LimitExhaustedEvent)
    /// reports the cap. Unlimited by default.
    pub const fn max_tool_calls_per_run(mut self, limit: NonZeroU32) -> Self {
        self.limits.per_run = Some(limit);
        self
    }

    /// Starts each tool call as soon as the model has finished streaming
    /// its arguments, while the rest of the response is still arriving.
    /// Only calls that are safe to run unasked are started early: the tool
    /// exists, is marked
    /// [`read_only`](suada_tools::ToolDescriptor::read_only), needs no
    /// confirmation, and the call is within the per-turn and parallel caps.
    /// A response that then fails cancels them, but a started call may
    /// already have run, which is why side-effecting tools never start
    /// early. Off by default.
    pub const fn speculative_tools(mut self, enable: bool) -> Self {
        self.limits.speculative = enable;
        self
    }

    /// Retries a model call that failed with a transient error; see
    /// [`RetryPolicy`]. Off by default: a failed call ends the run.
    ///
    /// HTTP providers retry too, but only before their response starts
    /// (the Anthropic provider: two retries). This layer also covers a
    /// response that fails partway, before anything reached the consumer.
    /// The two multiply for a failure before the response: with both at
    /// their defaults, an overloaded API is tried (1 + 2) x (1 + 3) = 12
    /// times. Keep one of them small, or turn the provider's off.
    pub const fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = Some(policy);
        self
    }

    /// Whether requests tell the model it may chain tool calls within one
    /// turn by writing `<output_of:ID.field>` in an argument. On by default;
    /// sent only when the agent has two or more tools and no system
    /// message already mentions `<output_of:`. References are resolved
    /// either way.
    pub const fn tool_chaining_hint(mut self, enable: bool) -> Self {
        self.chaining_hint = enable;
        self
    }

    /// Shapes the result the model reads for a failed tool call, in place
    /// of the default recovery hint; see [`ToolErrorFormatter`].
    pub fn tool_error_formatter(mut self, formatter: impl ToolErrorFormatter + 'static) -> Self {
        self.error_formatter = Some(Box::new(formatter));
        self
    }

    /// Reviews each final answer in self-critique rounds before the run
    /// ends; see [`Reflection`]. Off by default.
    ///
    /// Each round streams its draft as
    /// [`ContentEvent`](suada_core::event::ContentEvent)s tagged with the
    /// source `reflect:<round>`, and a revision that is kept arrives as a
    /// [`ReflectedEvent`](suada_core::event::ReflectedEvent): the last one
    /// is the answer, and the one stored. [`Agent::answer`] returns it.
    pub fn reflect(mut self, reflection: Reflection) -> Self {
        self.reflection = Some(reflection);
        self
    }

    /// When the loop detector warns the model and stops the run; see
    /// [`LoopPolicy`]. On by default: a warning at a streak of three model
    /// decisions repeating one tool to no effect, a stop
    /// ([`AgentError::LoopDetected`]) at five.
    pub const fn loop_detection(mut self, policy: LoopPolicy) -> Self {
        self.loop_policy = policy;
        self
    }

    /// Bounds each request to the system prompt plus about the last
    /// `window` messages of the stored history, so cost and latency stop
    /// growing with the age of a session. Off by default: requests carry
    /// the whole history.
    ///
    /// The cut is request-only: the session keeps every message. It
    /// always starts at a user message, so tool calls stay paired with
    /// their results, and it moves in steps of half the window, so the
    /// request prefix stays stable for provider prompt caching. A request
    /// holds half the window to the whole of it, more when a single turn
    /// is longer than the window. Each cut is reported on a
    /// [`ContextTraceEvent`](suada_core::event::ContextTraceEvent). The
    /// window runs before the token budget, which then trims payloads
    /// inside it.
    pub const fn history_window(mut self, window: NonZeroUsize) -> Self {
        self.history_window = Some(window);
        self
    }

    /// Sets the estimated token ceiling of a request (four bytes per
    /// token). Off by default; long tool and assistant messages outside
    /// the last three are trimmed either way. Those a run adds are
    /// trimmed in steps that each save about 16k tokens, and at once under
    /// budget pressure: trimming a message already sent makes the provider
    /// read what follows it again instead of from its prompt cache.
    ///
    /// The estimate counts four bytes of text or tool-call arguments a
    /// token and 1600 tokens an image; the tools' definitions, counted the
    /// same way, are taken off the budget up front.
    ///
    /// Past 85% of the budget, every tool result is clipped to its first
    /// 500 characters; if the request is still over it, everything but
    /// the last message is trimmed. The stored history keeps every
    /// message whole. Each rewrite is reported on a
    /// [`ContextTraceEvent`](suada_core::event::ContextTraceEvent).
    pub const fn max_token_budget(mut self, budget: NonZeroU64) -> Self {
        self.token_budget = Some(budget);
        self
    }

    /// Folds the turns the history window drops into a running summary;
    /// see [`Compactor`]. Without a
    /// [`history_window`](Self::history_window), a window of 100 messages
    /// applies.
    pub fn compactor(mut self, compactor: Compactor) -> Self {
        self.compactor = Some(compactor);
        self
    }

    /// Adds text computed at call time to each request; see
    /// [`DynamicContext`].
    pub fn dynamic_context(mut self, context: impl DynamicContext + 'static) -> Self {
        self.settings.dynamic = Some(Arc::new(context));
        self
    }

    /// Where each request asks for prompt-cache breakpoints; see
    /// [`PromptCache`]. Default [`PromptCache::Conversation`]. Providers
    /// without a prompt cache ignore it; the stored history is not marked.
    pub const fn prompt_cache(mut self, cache: PromptCache) -> Self {
        self.prompt_cache = cache;
        self
    }

    /// Prices the agent's model calls at `pricing`, so a run's
    /// [`RunCostEvent`](suada_core::event::RunCostEvent) reports dollars,
    /// labelled with `model`. A call whose provider reported what it billed
    /// ([`TokenUsage::cost_usd`](suada_core::TokenUsage::cost_usd)) counts
    /// that instead. Without pricing, a run reports its cost only when a
    /// provider billed something or the compactor is priced.
    ///
    /// The event comes before the run's last event, `done` or the error,
    /// whatever ended it. Usage of every model call the run made counts,
    /// critique rounds and the compactor's included (see
    /// [`Compactor::with_pricing`] for a summarizer on another model).
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use suada_agent::{Agent, ModelPricing};
    /// # use suada_history::InMemorySessions;
    /// # use suada_llm::fake::ScriptedProvider;
    /// # let llm = Arc::new(ScriptedProvider::new([]));
    /// # let sessions = Arc::new(InMemorySessions::new());
    /// let agent = Agent::builder(llm, sessions)
    ///     .pricing("claude-sonnet-4-5", ModelPricing::new(3.0, 15.0))
    ///     .build();
    /// ```
    pub fn pricing(mut self, model: impl Into<String>, pricing: ModelPricing) -> Self {
        self.settings.pricing = Some((model.into(), pricing));
        self
    }

    /// Names the agent in traces and metrics (`gen_ai.agent.name`): a
    /// fixed name such as `support`, not one made per user or per run.
    /// Without one, a worker goes by its worker name and other agents by
    /// none.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.settings.name = Some(name.into());
        self
    }

    /// Records what is said on the spans of the agent's runs, its
    /// compactor's calls and its workers' runs included: system
    /// instructions, messages, replies, tool arguments and results. Off by
    /// default: it is personal data in most products, and traces are
    /// widely read. `None` keeps it off, so
    /// [`ContentCapture::from_env`] can be passed as is.
    pub fn capture_content(mut self, capture: impl Into<Option<ContentCapture>>) -> Self {
        self.settings.capture = capture.into();
        self
    }

    /// Records every model call's spend in `tracker`, under the run's
    /// session key, and stops the session's runs once it reaches the
    /// tracker's limit; see [`BudgetTracker`]. Dollars are resolved as for
    /// [`pricing`](Self::pricing). This caps what a session spends across
    /// calls; [`max_token_budget`](Self::max_token_budget) bounds the size
    /// of one request.
    pub fn budget(mut self, tracker: Arc<BudgetTracker>) -> Self {
        self.settings.budgets = vec![tracker];
        self
    }

    /// Asks every call to the agent's model (main calls, retries, critique
    /// rounds, so they share the main calls' prompt cache) to reason for
    /// about `tokens` before it answers; the compactor's summaries, perhaps
    /// on another model, go without. Providers map it to their own setting (Anthropic: an effort
    /// level on current models, a `budget_tokens` cap on older ones; see
    /// [`GenerateRequest::thinking_budget`](suada_core::GenerateRequest::thinking_budget));
    /// those without one ignore it. Off by default.
    pub const fn thinking_budget(mut self, tokens: NonZeroU32) -> Self {
        self.thinking_budget = Some(tokens);
        self
    }

    /// Decides, before approval is asked, which tool calls run without
    /// asking, which ask, and which never run; see [`PermissionPolicy`]
    /// and [`PermissionRules`](crate::PermissionRules). Without one, a call
    /// asks for approval exactly when its tool
    /// [requires confirmation](suada_tools::ToolDescriptor::requires_confirmation).
    pub fn permissions(mut self, policy: impl PermissionPolicy + 'static) -> Self {
        self.gate.permissions = Some(Box::new(policy));
        self
    }

    /// Asks `approver` about each tool call that needs approval, and waits
    /// for its decision; see [`Approver`]. Without one (and without
    /// [`defer_approvals`](Self::defer_approvals)) such calls are refused,
    /// the model is told approval is not set up, and an
    /// [`ActionRequiredEvent`](suada_core::event::ActionRequiredEvent)
    /// reports each.
    ///
    /// One prompt is open at a time: calls of a turn that need approval
    /// are asked in call order, while the turn's other calls run. A call
    /// the model repeats in one turn with the same arguments (whatever
    /// their key order or spacing) is asked once and run once, and each
    /// copy gets its result. The prompt is preceded by a
    /// [`ThoughtEvent`](suada_core::event::ThoughtEvent); a denial is
    /// reported by a
    /// [`HitlDeniedEvent`](suada_core::event::HitlDeniedEvent), and the
    /// model reads that the user refused.
    pub fn approver(mut self, approver: impl Approver + 'static) -> Self {
        self.settings.approver = Some(Arc::new(approver));
        self
    }

    /// How long a prompt waits for the [`approver`](Self::approver). When
    /// it passes, the approver's future is dropped, a
    /// [`HitlTimedOutEvent`](suada_core::event::HitlTimedOutEvent) reports
    /// it, and the model reads that the prompt expired (not that the user
    /// refused). No limit by default. The
    /// [`plan_approver`](Self::plan_approver) is not timed.
    pub const fn approval_timeout(mut self, timeout: Duration) -> Self {
        self.settings.approval_timeout = Some(timeout);
        self
    }

    /// Makes approvals durable: a call that needs approval does not wait.
    /// The run reports it with an
    /// [`ActionRequiredEvent`](suada_core::event::ActionRequiredEvent)
    /// naming the call, finishes the turn's other calls (calls that
    /// depend on a waiting one's output wait too), saves the turn with the
    /// waiting calls unanswered, and ends with
    /// [`AgentError::ApprovalPending`]. Answer later, from any process
    /// sharing the store, with [`Agent::resume`]. For approvals that can
    /// take longer than a process lives (chat, email). Takes precedence
    /// over the [`approver`](Self::approver); a plan in plan mode still
    /// waits for the [`plan_approver`](Self::plan_approver). Off by default.
    pub const fn defer_approvals(mut self, defer: bool) -> Self {
        self.gate.defer = defer;
        self
    }

    /// Reviews the plans of sessions in plan mode; see
    /// [`Agent::set_plan_mode`] and [`PlanApprover`]. Without one, a
    /// submitted plan is reported by an
    /// [`ActionRequiredEvent`](suada_core::event::ActionRequiredEvent)
    /// (tool `exit_plan_mode`, the plan as its arguments) and denied: take
    /// the session out of plan mode yourself once the user approves.
    pub fn plan_approver(mut self, approver: impl PlanApprover + 'static) -> Self {
        self.gate.plan_approver = Some(Box::new(approver));
        self
    }

    /// Runs `hook` before each run starts; an `Err` stops the run with
    /// nothing stored. May be called more than once: hooks run in the
    /// order added, and the first `Err` stops. See [`RunHook`].
    pub fn before_run(mut self, hook: impl RunHook + 'static) -> Self {
        self.hooks.before_run.push(Box::new(hook));
        self
    }

    /// Runs `hook` before each model call the run makes, retries and
    /// self-critique rounds included; an `Err` ends the run (or, before a
    /// critique round, the critique). May be called more than once: hooks
    /// run in the order added, and the first `Err` stops. See
    /// [`LlmCallHook`].
    pub fn before_llm(mut self, hook: impl LlmCallHook + 'static) -> Self {
        self.hooks.before_llm.push(Box::new(hook));
        self
    }

    /// Shows `hook` every event of every run, and the events of memory
    /// consolidations after them. May be called more than once: hooks see
    /// each event in the order added. See [`EventHook`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use std::sync::atomic::{AtomicU64, Ordering};
    /// # use suada_agent::Agent;
    /// # use suada_core::event::{Event, EventKind};
    /// # use suada_history::InMemorySessions;
    /// # use suada_llm::fake::ScriptedProvider;
    /// # let llm = Arc::new(ScriptedProvider::new([]));
    /// # let sessions = Arc::new(InMemorySessions::new());
    /// let tokens = Arc::new(AtomicU64::new(0));
    /// let counter = Arc::clone(&tokens);
    /// let agent = Agent::builder(llm, sessions)
    ///     .on_event(move |_session: &str, event: &Event| {
    ///         if let EventKind::Usage(u) = &event.kind {
    ///             counter.fetch_add(u.usage.total_tokens, Ordering::Relaxed);
    ///         }
    ///     })
    ///     .build();
    /// ```
    pub fn on_event(mut self, hook: impl EventHook + 'static) -> Self {
        self.hooks.on_event.push(Box::new(hook));
        self
    }

    /// Passes each tool call's outcome through `hook`, which may rewrite
    /// it, before anything else sees it. May be called more than once:
    /// hooks chain in the order added. See [`ToolResultHook`].
    pub fn on_tool_result(mut self, hook: impl ToolResultHook + 'static) -> Self {
        self.hooks.on_tool_result.push(Box::new(hook));
        self
    }

    /// Shows `hook` each model-call retry of the [`retry`](Self::retry)
    /// policy. May be called more than once: hooks run in the order
    /// added. See [`RetryHook`].
    pub fn on_retry(mut self, hook: impl RetryHook + 'static) -> Self {
        self.hooks.on_retry.push(Box::new(hook));
        self
    }

    /// Reports to `hook` each decision on whether something may happen in
    /// the agent's runs and those of the workers they call: permission
    /// rulings, approvals, hook rejections. May be called more than once.
    /// See [`VerdictHook`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use suada_agent::{Agent, Verdict};
    /// # use suada_history::InMemorySessions;
    /// # use suada_llm::fake::ScriptedProvider;
    /// # let llm = Arc::new(ScriptedProvider::new([]));
    /// # let sessions = Arc::new(InMemorySessions::new());
    /// let agent = Agent::builder(llm, sessions)
    ///     .on_verdict(Arc::new(|v: &Verdict<'_>| println!("{v:?}")))
    ///     .build();
    /// ```
    pub fn on_verdict(mut self, hook: Arc<dyn VerdictHook>) -> Self {
        self.settings.verdicts.add(hook);
        self
    }

    /// Wraps every tool of the agent with `middleware` when it is built,
    /// whatever order the builder's methods are called in, a
    /// [`tool_selector`](Self::tool_selector)'s tools included. May be
    /// called more than once: the last is outermost, as for
    /// [`RegistryBuilder::layer`](suada_tools::RegistryBuilder::layer). A
    /// worker's own tools are its own agent's to wrap.
    pub fn tool_layer(mut self, middleware: impl Middleware + 'static) -> Self {
        self.tool_layers.push(Box::new(middleware));
        self
    }

    /// Wraps every tool outside all of its [`tool_layer`](Self::tool_layer)s,
    /// also those set later, so `middleware` sees each call of the model
    /// once, whatever the others retry or refuse: what an audit needs. A
    /// layer set twice wraps once. May be called more than once; the last
    /// is outermost.
    pub fn outer_tool_layer(mut self, middleware: Arc<dyn Middleware>) -> Self {
        let same =
            |m: &Arc<dyn Middleware>| std::ptr::addr_eq(Arc::as_ptr(m), Arc::as_ptr(&middleware));
        if !self.outer_tool_layers.iter().any(same) {
            self.outer_tool_layers.push(middleware);
        }
        self
    }

    /// Gives runs memory across sessions: at the start of each run, the
    /// notes of its [scope](Self::memory_scope) are read from `store`
    /// (the most recent first, within `config`'s count and token budget)
    /// and added to the system prompt of every request it sends, never to
    /// the stored history. A
    /// [`MemoryLoadedEvent`](suada_core::event::MemoryLoadedEvent) reports
    /// what loaded, before anything else of the run. A store that fails
    /// loads nothing and the run goes on. Off by default. Pair it with a
    /// [`memory_consolidator`](Self::memory_consolidator) that writes the
    /// notes.
    pub fn memory(mut self, store: Arc<dyn NoteStore>, config: MemoryConfig) -> Self {
        self.memory.notes = Some(Memory { store, config });
        self
    }

    /// Maps session keys to memory scopes; see [`MemoryScope`]. Without
    /// one, each session is its own scope.
    pub fn memory_scope(mut self, scope: impl MemoryScope + 'static) -> Self {
        self.memory.scope = Some(Box::new(scope));
        self
    }

    /// Consolidates a session into its scope's notes after its runs, as
    /// the consolidator's [`FirePolicy`](crate::FirePolicy) allows: in the
    /// background, on the tokio runtime, started just before the run's
    /// last event (or when a run's stream is dropped mid-way, for what it
    /// stored). The outcome reaches the [`on_event`](Self::on_event)
    /// hooks as a
    /// [`MemoryConsolidatedEvent`](suada_core::event::MemoryConsolidatedEvent),
    /// possibly before the stream's last event; [`Agent::shutdown`] waits
    /// for consolidations in flight, and dropping the agent cancels them.
    /// A run that stopped before its history loaded does not consolidate,
    /// nor does one without a tokio runtime (a warning says so).
    pub fn memory_consolidator(mut self, consolidator: Consolidator) -> Self {
        self.memory.consolidator = Some(Arc::new(consolidator));
        self
    }

    /// Keeps a [behavior profile](suada_core::BehaviorProfile) of each
    /// session's user: each run reads the session's profile once and adds
    /// it to the system prompt of every request it sends (after the markers
    /// the agent looks for there, so a profile quoting one changes
    /// nothing), never to the stored history; a run that saved enough new
    /// messages starts a summary that updates it, in the background as for
    /// a [consolidation](Self::memory_consolidator). The session store must
    /// keep profiles (`SessionManager::profile` and `save_profile`): every
    /// store of `suada-history` does; with one that does not, a warning
    /// says so once and nothing else happens. A profile that cannot be read
    /// or written is logged and the run goes on. Profiles are read only
    /// with a summarizer set. Off by default.
    pub fn profile_summarizer(mut self, summarizer: ProfileSummarizer) -> Self {
        self.memory.profiles = Some(Arc::new(summarizer));
        self
    }

    /// Offers each run only the tools its task needs: once per run, the
    /// selector ranks the agent's tools against the session's last user
    /// message and the run's requests list its picks (and the plan-mode
    /// tool in plan mode). A call to a tool left out still runs. The
    /// selector's registry becomes the agent's tools, in place of
    /// [`tools`](Self::tools). If selection fails, a thought says so and
    /// the run offers every tool. Off by default.
    ///
    /// Selection costs an embedding call per run; it pays off for large
    /// catalogs (dozens of tools), where a short list helps the model
    /// choose and shortens every request.
    pub fn tool_selector(mut self, selector: Selector) -> Self {
        self.selector = Some(selector);
        self
    }

    /// Whether [`Agent::run`] streams
    /// [`ThoughtEvent`](suada_core::event::ThoughtEvent)s: model reasoning
    /// and loop narration. Default on.
    pub const fn emit_thoughts(mut self, emit: bool) -> Self {
        self.emit_thoughts = emit;
        self
    }

    /// The agent.
    pub fn build(mut self) -> Agent {
        if let Some(selector) = &self.selector {
            if !self.tools.is_empty() && self.tools.len() != selector.registry().len() {
                tracing::warn!(
                    "agent: the tool selector's registry replaces the tools set with `tools`"
                );
            }
            self.tools = selector.registry().clone();
        }
        for layer in &self.tool_layers {
            self.tools = self.tools.layered(layer.as_ref());
        }
        for layer in &self.outer_tool_layers {
            self.tools = self.tools.layered(layer.as_ref());
        }
        if self.settings.pricing.is_none()
            && let Some(BudgetLimit::Usd(_)) = self.settings.budgets.iter().find_map(|b| b.limit())
        {
            tracing::warn!(
                "agent: a dollar budget without pricing counts only provider-billed calls; set AgentBuilder::pricing"
            );
        }
        // The tool definitions ride on every request.
        let token_budget = self.token_budget.map(|budget| {
            let tools = tool_tokens(self.tools.specs());
            NonZeroU64::new(budget.get().saturating_sub(tools)).unwrap_or(NonZeroU64::MIN)
        });
        let may_gate = self.gate.permissions.is_some()
            || self
                .tools
                .iter()
                .any(|t| t.descriptor().requires_confirmation);
        Agent {
            inner: Arc::new(Inner {
                llm: self.llm,
                sessions: self.sessions,
                chaining_hint: self.chaining_hint && self.tools.len() >= 2,
                tools: self.tools,
                max_iters: self.max_iters,
                limits: self.limits,
                retry: self.retry,
                error_formatter: self.error_formatter,
                reflection: self.reflection,
                loop_policy: self.loop_policy,
                session_locks: SessionLocks::default(),
                context: ContextConfig {
                    policy: Policy {
                        // A compactor alone still bounds the request.
                        window: self
                            .history_window
                            .or_else(|| self.compactor.as_ref().map(|_| DEFAULT_COMPACTION_WINDOW)),
                        token_budget,
                        one_turn: false,
                        settled: None,
                    },
                    prompt_cache: self.prompt_cache,
                    compactor: self.compactor,
                },
                settings: Arc::new(self.settings),
                thinking_budget: self.thinking_budget,
                may_gate,
                gate: self.gate,
                plan_modes: PlanModes::default(),
                hooks: self.hooks.build(),
                memory: self.memory,
                selector: self.selector,
                emit_thoughts: self.emit_thoughts,
                warned_unconfirmed: AtomicBool::new(false),
            }),
        }
    }
}

impl fmt::Debug for AgentBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentBuilder")
            .field("name", &self.settings.name)
            .field("tools", &self.tools)
            .field("tool_layers", &self.tool_layers.len())
            .field("outer_tool_layers", &self.outer_tool_layers.len())
            .field("max_iters", &self.max_iters)
            .field("limits", &self.limits)
            .field("retry", &self.retry)
            .field("chaining_hint", &self.chaining_hint)
            .field("tool_error_formatter", &self.error_formatter.is_some())
            .field("reflection", &self.reflection)
            .field("loop_policy", &self.loop_policy)
            .field("history_window", &self.history_window)
            .field("token_budget", &self.token_budget)
            .field("prompt_cache", &self.prompt_cache)
            .field("compactor", &self.compactor)
            .field("settings", &self.settings)
            .field("thinking_budget", &self.thinking_budget)
            .field("gate", &self.gate)
            .field("hooks", &self.hooks)
            .field("memory", &self.memory)
            .field("selector", &self.selector)
            .field("emit_thoughts", &self.emit_thoughts)
            .finish_non_exhaustive()
    }
}
