//! Core types shared by every suada crate: conversation [`Message`]s,
//! streamed [`event::Event`]s, and the [`LlmProvider`] contract that
//! provider crates implement.
//!
//! The JSON encodings of [`Message`], [`Session`] and [`event::Event`] match
//! the Go reference implementation (gopheragent), so stored history and SSE
//! streams are interchangeable between the two.

pub mod event;
mod llm;
mod message;
mod repair;
mod session;
mod usage;
mod wire;

pub use llm::{
    BoxFuture, BoxStream, Delta, Embedder, GenerateRequest, IncompleteKind, LlmCapabilities,
    LlmError, LlmProvider, LlmResult, StructuredOutput, ToolChoice, ToolSpec, is_transient_status,
};
pub use message::{
    Compaction, ContentPart, ImagePart, ImageSource, Message, ProviderState, Role, ToolCall,
};
pub use repair::{INTERRUPTED_TOOL_RESULT, patch_dangling_tool_calls};
pub use session::{AsyncTask, Session, SessionError, SessionManager, TaskStatus};
pub use usage::TokenUsage;

#[cfg(test)]
mod tests {
    /// Everything the loop shares across tasks must stay `Send + Sync`.
    #[test]
    fn shared_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Message>();
        check::<crate::Session>();
        check::<crate::event::Event>();
        check::<crate::LlmError>();
        check::<crate::SessionError>();
        check::<std::sync::Arc<dyn crate::SessionManager>>();
        check::<crate::GenerateRequest<'static>>();
        check::<std::sync::Arc<dyn crate::LlmProvider>>();
    }

    /// Every streamed chunk moves an `Event`; growth must be a decision.
    /// Largest kinds today: `Compacted` (88 B) and `ToolCall` (80 B).
    #[test]
    fn event_size_is_budgeted() {
        assert!(size_of::<crate::event::Event>() <= 120);
    }
}
