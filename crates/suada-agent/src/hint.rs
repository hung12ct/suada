//! [`ToolErrorFormatter`]: the text a failed tool call shows the model.

use suada_tools::ToolError;

/// A failed tool call, as a [`ToolErrorFormatter`] sees it.
#[derive(Debug)]
#[non_exhaustive]
pub struct ToolErrorContext<'a> {
    /// The tool's name.
    pub tool: &'a str,
    /// The arguments the call ran with, references already substituted.
    pub arguments: &'a str,
    /// The run's iteration, from 0.
    pub iteration: u32,
    /// What the tool returned.
    pub error: &'a ToolError,
}

/// Shapes a failed tool call into the result the model reads. The model
/// re-reads it on its next turn, so the wording decides whether it
/// recovers: name the fix, or say the request cannot be done.
///
/// The default wraps the error in a short recovery hint. Any
/// `Fn(&ToolErrorContext) -> String` is a formatter:
///
/// ```
/// # use std::sync::Arc;
/// # use suada_agent::{Agent, ToolErrorContext};
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
/// let agent = Agent::builder(llm, sessions)
///     .tool_error_formatter(|cx: &ToolErrorContext<'_>| {
///         format!("{} failed: {}. Check the path and retry.", cx.tool, cx.error)
///     })
///     .build();
/// ```
pub trait ToolErrorFormatter: Send + Sync {
    /// The result text for the failed call.
    fn format(&self, cx: &ToolErrorContext<'_>) -> String;
}

impl<F> ToolErrorFormatter for F
where
    F: Fn(&ToolErrorContext<'_>) -> String + Send + Sync,
{
    fn format(&self, cx: &ToolErrorContext<'_>) -> String {
        self(cx)
    }
}
