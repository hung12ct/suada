//! [`AgentError`]: why a run ended without an answer.

use std::fmt;

use suada_core::memory::MemoryError;
use suada_core::{LlmError, SessionError};

use crate::budget::{BudgetLimit, Exhausted};
use crate::cost::Spend;

/// A run ended without a final answer, or could not start.
///
/// [`Agent::answer`](crate::Agent::answer) returns it; a
/// [`RunStream`](crate::RunStream) ends with an
/// [`ErrorEvent`](suada_core::event::ErrorEvent) carrying it, which
/// in-process consumers can downcast to this type.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AgentError {
    /// The input cannot start a run, and nothing was stored: an assistant
    /// message (the model cannot be asked to follow its own turn), or a
    /// tool result that answers no pending call of the session's last
    /// assistant message. A tool result that does answer one is accepted:
    /// it delivers the result of a call the host ran itself.
    #[error("agent: invalid input: {reason}")]
    InvalidInput {
        /// What is wrong with it.
        reason: &'static str,
    },
    /// The session's history could not be read.
    #[error("agent: load history")]
    LoadHistory(#[source] SessionError),
    /// The session's history could not be saved. The run stops rather than
    /// carry on with work that would not be on record.
    #[error("agent: save history")]
    SaveHistory(#[source] SessionError),
    /// The model call failed, after any retries the
    /// [`RetryPolicy`](crate::RetryPolicy) allowed.
    #[error("agent: LLM generation failed")]
    Llm(#[source] LlmError),
    /// The iteration cap was reached while the model still wanted tools.
    #[error("agent: reached maximum iterations without final answer")]
    MaxIterations {
        /// The configured cap.
        limit: u32,
    },
    /// The run's tool calls reached the cap set by
    /// [`AgentBuilder::max_tool_calls_per_run`](crate::AgentBuilder::max_tool_calls_per_run)
    /// and the model could not answer without tools: no iteration was left
    /// for the closing call, or its reply was empty or still asked for
    /// tools.
    #[error("agent: cumulative tool-call cap exceeded: {used}/{limit}")]
    ToolCallsExhausted {
        /// Calls the run made, counting the whole turn that crossed the cap.
        used: u32,
        /// The configured cap.
        limit: u32,
    },
    /// The model kept calling one tool to no effect, and the loop detector
    /// stopped the run (see [`LoopKind`]). Every call the model asked for
    /// has a result on record, so the session continues cleanly.
    #[error("agent: infinite loop detected: {}", kind.describe(tool))]
    LoopDetected {
        /// The tool the model kept calling.
        tool: String,
        /// What repeated.
        kind: LoopKind,
        /// The streak's length as the detector counts it: for
        /// [`LoopKind::SameArguments`] every call in it, the last one
        /// included; for [`LoopKind::SameResult`] the earlier calls whose
        /// result matched the last one's.
        repeats: u32,
    },
    /// The session's spend reached the limit of the agent's
    /// [`BudgetTracker`](crate::BudgetTracker), checked before each model
    /// call. A run that had not started stores nothing; one in progress
    /// keeps the steps it finished.
    #[error("agent: {}", Exhausted { session, limit: *limit, spent })]
    BudgetExhausted {
        /// The session key.
        session: String,
        /// The limit it reached.
        limit: BudgetLimit,
        /// What it had spent.
        spent: Spend,
    },
    /// The run's tool calls wait on approvals that were deferred (see
    /// [`AgentBuilder::defer_approvals`](crate::AgentBuilder::defer_approvals)).
    /// Not a failure: the turn is saved with those calls unanswered, each
    /// announced by an
    /// [`ActionRequiredEvent`](suada_core::event::ActionRequiredEvent), and
    /// [`Agent::resume`](crate::Agent::resume) carries on once they are
    /// decided.
    #[error("agent: tool calls awaiting approval: {calls} call(s)")]
    ApprovalPending {
        /// How many calls wait on a decision.
        calls: usize,
    },
    /// [`Agent::resume`](crate::Agent::resume) found no call waiting on an
    /// approval in the session's last tool turn. Nothing was stored.
    #[error("agent: no pending tool calls to resume")]
    NothingToResume,
    /// [`Agent::resume`](crate::Agent::resume) was given a decision for a
    /// call that is not waiting on one, so the decision would be lost.
    /// Nothing was stored.
    #[error("agent: no pending tool call with this ID: {id:?}")]
    UnknownApproval {
        /// The call ID the decision named.
        id: String,
    },
    /// [`Agent::continue_run`](crate::Agent::continue_run) found the
    /// session ended on a final answer, or empty: send a new message
    /// instead. Nothing was stored.
    #[error("agent: session ended cleanly; nothing to continue")]
    NothingToContinue,
    /// [`Agent::regenerate`](crate::Agent::regenerate) found no user
    /// message to answer again. Nothing was stored.
    #[error("agent: no user message to regenerate")]
    NothingToRegenerate,
    /// [`Agent::fork_at_last_user`](crate::Agent::fork_at_last_user) found
    /// no user message to fork before. Nothing was stored.
    #[error("agent: session {session:?} has no user message to fork at")]
    NothingToFork {
        /// The session key.
        session: String,
    },
    /// A [`PermissionRules`](crate::PermissionRules) pattern is malformed.
    /// Returned while building the rules, never by a run.
    #[error("agent: invalid permission rule {rule:?}: {reason}")]
    InvalidPermissionRule {
        /// The pattern.
        rule: String,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// A [`RunHook`](crate::RunHook) or [`LlmCallHook`](crate::LlmCallHook)
    /// stopped the run. A run hook stops it before anything is stored; a
    /// model-call hook before the call goes out. Go's message.
    #[error("agent: policy hook rejected request")]
    HookRejected(#[source] crate::HookError),
    /// A [`generate_json`](crate::generate_json) reply had no text: the
    /// model called tools instead, or said nothing.
    #[error("agent: structured output: the reply has no text ({tool_calls} tool call(s))")]
    EmptyReply {
        /// Tool calls the reply made instead.
        tool_calls: usize,
    },
    /// A [`generate_typed`](crate::generate_typed) reply did not decode as
    /// the requested type, after every retry.
    #[error("agent: structured output: the reply does not decode")]
    Decode {
        /// The last reply.
        raw: String,
        /// Why it does not decode.
        #[source]
        source: serde_json::Error,
    },
    /// [`generate_typed`](crate::generate_typed) cannot derive a schema
    /// for the requested type.
    #[error("agent: structured output: no schema for the type")]
    OutputSchema(#[source] suada_tools::Error),
    /// The memory store failed.
    #[error("agent: memory store failed")]
    Memory(#[source] MemoryError),
}

/// What the loop detector saw repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LoopKind {
    /// The same tool called with the same arguments, whatever it returned.
    SameArguments,
    /// The same tool called with other arguments, returning the same
    /// result each time.
    SameResult,
}

impl fmt::Display for LoopKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SameArguments => "same arguments",
            Self::SameResult => "same result",
        })
    }
}

impl LoopKind {
    /// The cause as Go words it, which conformance compares.
    fn describe(self, tool: &str) -> String {
        match self {
            Self::SameArguments => {
                format!("agent stuck in identical loop calling {tool} with same args")
            }
            Self::SameResult => format!("agent stuck in identical-result loop calling {tool}"),
        }
    }
}
