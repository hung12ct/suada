//! [`AgentError`]: why a run ended without an answer.

use suada_core::{LlmError, SessionError};

/// A run ended without a final answer.
///
/// [`Agent::answer`](crate::Agent::answer) returns it; a
/// [`RunStream`](crate::RunStream) ends with an
/// [`ErrorEvent`](suada_core::event::ErrorEvent) carrying it, which
/// in-process consumers can downcast to this type.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AgentError {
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
}
