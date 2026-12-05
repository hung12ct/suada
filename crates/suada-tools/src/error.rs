//! Errors: [`Error`] for building registries, schemas and selectors;
//! [`ToolError`] for a single tool call.

use std::error::Error as StdError;
use std::fmt;
use std::time::Duration;

use suada_core::LlmError;

/// A registry, schema or selector could not be built.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Two tools share a name. The first registration wins.
    #[error("tools: duplicate tool name {0:?}")]
    DuplicateTool(String),
    /// A tool has an empty name.
    #[error("tools: tool has an empty name")]
    EmptyName,
    /// A parameter schema is not a JSON Schema object of type `object`.
    #[error("tools: invalid parameter schema: {0}")]
    InvalidSchema(&'static str),
    /// The embedder failed.
    #[error("tools: embedding for tool selection")]
    Embed(#[source] LlmError),
    /// The embedder returned an empty query vector.
    #[error("tools: embedder returned an empty vector")]
    EmptyEmbedding,
    /// The embedder broke its contract of one vector per input.
    #[error("tools: embedder returned {got} vectors for {want} inputs")]
    EmbedCount {
        /// Vectors returned.
        got: usize,
        /// Inputs sent.
        want: usize,
    },
}

/// What kind of failure a [`ToolError`] is, so the loop and clients can
/// react without parsing text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ToolErrorKind {
    /// The caller (usually the model) supplied bad input: show it, don't
    /// retry unchanged.
    User,
    /// A downstream hiccup (rate limit, 5xx, network); a retry may succeed.
    Transient,
    /// A downstream failure that will repeat (bad config, permanent 4xx).
    Permanent,
    /// A budget the framework imposed elapsed (tool-call timeout).
    Timeout,
    /// The call was dropped before it finished: the run was cancelled, or
    /// an outer layer gave up on it. Middleware reports it; the model never
    /// sees it.
    Cancelled,
    /// Unclassified.
    Other,
}

/// A tool call failed. The message is what the model is shown; the source,
/// if any, is for logs.
///
/// ```
/// use suada_tools::{ToolError, ToolErrorKind};
///
/// let err = ToolError::transient("search backend rate-limited us")
///     .with_source(std::io::Error::other("429"));
/// assert_eq!(err.kind(), ToolErrorKind::Transient);
/// assert_eq!(err.to_string(), "search backend rate-limited us");
/// ```
#[derive(Debug)]
pub struct ToolError {
    kind: ToolErrorKind,
    message: String,
    source: Option<Box<dyn StdError + Send + Sync>>,
}

impl ToolError {
    /// An error of `kind` with a model-facing `message`.
    pub fn new(kind: ToolErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            source: None,
        }
    }

    /// Bad input from the caller.
    pub fn user(message: impl Into<String>) -> Self {
        Self::new(ToolErrorKind::User, message)
    }

    /// A failure a retry may fix.
    pub fn transient(message: impl Into<String>) -> Self {
        Self::new(ToolErrorKind::Transient, message)
    }

    /// A failure a retry will not fix.
    pub fn permanent(message: impl Into<String>) -> Self {
        Self::new(ToolErrorKind::Permanent, message)
    }

    /// An unclassified failure.
    pub fn other(message: impl Into<String>) -> Self {
        Self::new(ToolErrorKind::Other, message)
    }

    /// A framework-imposed budget elapsed. `what` names the bounded thing
    /// ("tool call", "sql query"), not the tool.
    pub fn timeout(what: &str, budget: Duration) -> Self {
        Self::new(
            ToolErrorKind::Timeout,
            format!("tools: {what} exceeded its {budget:?} budget"),
        )
    }

    /// An error of `kind` whose model-facing message is `err`'s own, kept
    /// as the source: `ToolError::from_error(ToolErrorKind::Transient, e)`
    /// in place of `ToolError::transient(e.to_string()).with_source(e)`.
    /// Only `err`'s top-level message is shown; its causes stay in logs.
    pub fn from_error(kind: ToolErrorKind, err: impl StdError + Send + Sync + 'static) -> Self {
        Self::new(kind, err.to_string()).with_source(err)
    }

    /// The call was dropped before it finished; see
    /// [`ToolErrorKind::Cancelled`].
    pub fn cancelled() -> Self {
        Self::new(ToolErrorKind::Cancelled, "tools: call cancelled")
    }

    /// Attaches the underlying cause.
    #[must_use]
    pub fn with_source(mut self, source: impl StdError + Send + Sync + 'static) -> Self {
        self.source = Some(Box::new(source));
        self
    }

    /// The classification.
    pub const fn kind(&self) -> ToolErrorKind {
        self.kind
    }

    /// The model-facing message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl StdError for ToolError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source
            .as_deref()
            .map(|e| e as &(dyn StdError + 'static))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_error_shows_the_message_and_keeps_the_source() {
        let err = ToolError::from_error(ToolErrorKind::Transient, std::io::Error::other("429"));
        assert_eq!(
            (err.kind(), err.message()),
            (ToolErrorKind::Transient, "429")
        );
        assert!(StdError::source(&err).is_some());
    }

    #[test]
    fn timeout_names_the_budget() {
        let err = ToolError::timeout("tool call", Duration::from_millis(1500));
        assert_eq!(err.kind(), ToolErrorKind::Timeout);
        assert_eq!(err.to_string(), "tools: tool call exceeded its 1.5s budget");
    }

    #[test]
    fn source_is_kept_out_of_the_message() {
        let err = ToolError::other("lookup failed").with_source(std::io::Error::other("eof"));
        assert_eq!(err.to_string(), "lookup failed");
        assert_eq!(
            StdError::source(&err).map(ToString::to_string).as_deref(),
            Some("eof")
        );
    }
}
