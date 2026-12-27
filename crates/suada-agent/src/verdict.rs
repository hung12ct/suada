//! [`VerdictHook`]: every decision on whether something may happen, as it
//! is made. What an audit trail is written from.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::approval::Decision;
use crate::hooks::HookError;
use crate::permission::Permission;

/// A decision that let something happen or stopped it, as a
/// [`VerdictHook`] sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Verdict<'a> {
    /// The session the user is on; for a worker, that of the run at the
    /// top of the chain.
    pub session_key: &'a str,
    /// The agent that was judged: its
    /// [`name`](crate::AgentBuilder::name), or its worker name.
    pub agent: Option<&'a str>,
    /// What was decided.
    pub kind: VerdictKind<'a>,
}

/// What a [`Verdict`] decided, and who did.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum VerdictKind<'a> {
    /// The [`PermissionPolicy`](crate::PermissionPolicy) ruled on a tool
    /// call. [`Permission::Prompt`] is no opinion, and not reported.
    Policy {
        /// The call.
        call: JudgedCall<'a>,
        /// The ruling.
        permission: Permission,
    },
    /// A human answered, or did not, on a tool call or (tool
    /// `exit_plan_mode`) a plan: through an approver, or a decision handed
    /// to [`Agent::resume`](crate::Agent::resume).
    Approval {
        /// The call.
        call: JudgedCall<'a>,
        /// The answer.
        outcome: ApprovalOutcome,
    },
    /// Plan mode refused a call: until the plan is approved, only
    /// `exit_plan_mode` passes.
    PlanMode {
        /// The call.
        call: JudgedCall<'a>,
    },
    /// A [`RunHook`](crate::RunHook) or [`LlmCallHook`](crate::LlmCallHook)
    /// refused. A spent budget is a limit, not a refusal, and not reported.
    HookRejected {
        /// Why.
        error: &'a HookError,
    },
}

/// A tool call that was judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct JudgedCall<'a> {
    /// The call's ID, as the model gave it.
    pub id: &'a str,
    /// The tool's name.
    pub tool: &'a str,
    /// The arguments judged, as JSON text, references resolved.
    pub arguments: &'a str,
}

/// How an approval ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ApprovalOutcome {
    /// Approved.
    Approved,
    /// Refused.
    Denied,
    /// Answered with the result itself
    /// ([`Decision::Answer`]): the tool did not run.
    Answered,
    /// Nobody answered within the
    /// [`approval_timeout`](crate::AgentBuilder::approval_timeout).
    TimedOut,
    /// The run ended while it was being asked.
    Cancelled,
    /// Refused without asking: the agent has no approver, and does not
    /// defer.
    NoApprover,
}

impl From<&Decision> for ApprovalOutcome {
    fn from(decision: &Decision) -> Self {
        match decision {
            Decision::Approve => Self::Approved,
            Decision::Deny => Self::Denied,
            Decision::Answer(_) => Self::Answered,
        }
    }
}

/// Watches the decisions of an agent's runs, and of the workers they call:
/// set with [`AgentBuilder::on_verdict`](crate::AgentBuilder::on_verdict).
///
/// Each decision is reported when it takes effect, before the call runs or
/// the model hears of it, once in a run: a resume judges the calls it picks
/// up again, and reports that. (The policy itself is consulted more often:
/// to start calls early, to fold repeated ones.) A call that repeats
/// another of its turn and shares its result has no verdict of its own.
/// The hook cannot change the decision.
///
/// It runs on the loop's task, and when a cancelled run is dropped: keep
/// it quick and never block. Any `Fn(&Verdict)` is a verdict hook.
pub trait VerdictHook: Send + Sync {
    /// Called with each decision.
    fn on_verdict(&self, verdict: &Verdict<'_>);
}

impl<F> VerdictHook for F
where
    F: Fn(&Verdict<'_>) + Send + Sync,
{
    fn on_verdict(&self, verdict: &Verdict<'_>) {
        self(verdict);
    }
}

/// The verdict hooks a run reports to: its agent's, and those of the
/// agents above it.
#[derive(Clone, Default)]
pub(crate) struct VerdictHooks(Vec<Arc<dyn VerdictHook>>);

impl VerdictHooks {
    /// Adds `hook`, unless it is there: agents that share one hook report
    /// a decision to it once.
    pub(crate) fn add(&mut self, hook: Arc<dyn VerdictHook>) {
        let same = |h: &Arc<dyn VerdictHook>| std::ptr::addr_eq(Arc::as_ptr(h), Arc::as_ptr(&hook));
        if !self.0.iter().any(same) {
            self.0.push(hook);
        }
    }

    pub(crate) fn extend(&mut self, other: &Self) {
        for hook in &other.0 {
            self.add(Arc::clone(hook));
        }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn report(&self, verdict: &Verdict<'_>) {
        for hook in &self.0 {
            hook.on_verdict(verdict);
        }
    }

    /// [`report`](Self::report) from a drop: a hook that panicked while the
    /// run unwinds would abort the process. Each on its own, so that the
    /// others still hear of it.
    fn report_in_drop(&self, verdict: &Verdict<'_>) {
        for hook in &self.0 {
            let call = AssertUnwindSafe(|| hook.on_verdict(verdict));
            if catch_unwind(call).is_err() {
                tracing::error!("agent: a verdict hook panicked");
            }
        }
    }
}

impl fmt::Debug for VerdictHooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: hooks are trait objects; their count is what shows.
        write!(f, "{}", self.0.len())
    }
}

/// Reports a run's verdicts, for its session and agent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reporter<'a> {
    pub(crate) hooks: &'a VerdictHooks,
    pub(crate) session_key: &'a str,
    pub(crate) agent: Option<&'a str>,
}

impl<'a> Reporter<'a> {
    pub(crate) fn report(self, kind: VerdictKind<'_>) {
        self.hooks.report(&Verdict {
            session_key: self.session_key,
            agent: self.agent,
            kind,
        });
    }

    /// The report owed on an approval about to be asked for; `None`, at no
    /// cost, when nobody listens.
    pub(crate) fn asking(self, id: &str, tool: &str, arguments: &str) -> Option<Asking<'a>> {
        (!self.hooks.is_empty()).then(|| Asking {
            reporter: self,
            id: id.to_owned(),
            tool: tool.to_owned(),
            arguments: arguments.to_owned(),
            outcome: ApprovalOutcome::Cancelled,
        })
    }
}

/// An approval being asked for. Reports when dropped, so a run cancelled
/// mid-prompt leaves a verdict too.
#[derive(Debug)]
pub(crate) struct Asking<'a> {
    reporter: Reporter<'a>,
    id: String,
    tool: String,
    arguments: String,
    outcome: ApprovalOutcome,
}

impl Asking<'_> {
    /// Reports how it ended: `None` when nobody answered in time.
    pub(crate) fn answered(mut self, decision: Option<&Decision>) {
        self.outcome = decision.map_or(ApprovalOutcome::TimedOut, Into::into);
    }
}

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        let Reporter {
            hooks,
            session_key,
            agent,
        } = self.reporter;
        hooks.report_in_drop(&Verdict {
            session_key,
            agent,
            kind: VerdictKind::Approval {
                call: JudgedCall {
                    id: &self.id,
                    tool: &self.tool,
                    arguments: &self.arguments,
                },
                outcome: self.outcome,
            },
        });
    }
}
