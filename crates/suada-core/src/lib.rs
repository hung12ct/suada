//! Core types shared by every suada crate: conversation [`Message`]s,
//! streamed [`event::Event`]s, the [`LlmProvider`] contract that
//! provider crates implement, the [`audio::Transcriber`] contract for
//! speech to text, and the [`memory::NoteStore`] contract for
//! long-term memory backends.
//!
//! [`Message`], [`Session`] and [`event::Event`] use the JSON of the Go
//! library gopheragent, so either reads the other's stored history and SSE
//! streams. Only [`Message::provider_state`] is suada's own: the reasoning
//! state in it does not carry over.

pub mod audio;
pub mod event;
mod llm;
pub mod memory;
mod message;
mod repair;
pub mod rfc3339;
mod session;
mod usage;
mod wire;

pub use llm::{
    BoxFuture, BoxStream, Delta, Embedder, GenerateRequest, IncompleteKind, LlmCapabilities,
    LlmError, LlmProvider, LlmResult, MediaAnalyzer, ModelTarget, StructuredOutput, ToolChoice,
    ToolSpec, is_transient_status,
};
pub use message::{
    Compaction, ContentPart, ImagePart, ImageSource, Message, ProviderState, Role, ToolCall,
};
pub use repair::{INTERRUPTED_TOOL_RESULT, patch_dangling_tool_calls, safe_prefix_len};
pub use session::{
    AsyncTask, BehaviorProfile, InvalidKeyReason, Session, SessionError, SessionManager, TaskStatus,
};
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
        check::<crate::audio::TranscribeError>();
        check::<std::sync::Arc<dyn crate::audio::Transcriber>>();
        check::<crate::SessionError>();
        check::<crate::memory::MemoryError>();
        check::<std::sync::Arc<dyn crate::memory::NoteStore>>();
        check::<std::sync::Arc<dyn crate::SessionManager>>();
        check::<crate::GenerateRequest<'static>>();
        check::<std::sync::Arc<dyn crate::LlmProvider>>();
    }

    /// Shared and boxed handles work wherever the trait is asked for.
    #[test]
    fn smart_pointers_forward_the_traits() {
        use std::sync::Arc;

        use crate::{Embedder, LlmProvider, SessionManager};
        fn sessions<T: SessionManager>() {}
        fn provider<T: LlmProvider>() {}
        fn embedder<T: Embedder>() {}
        sessions::<Arc<dyn SessionManager>>();
        sessions::<Box<dyn SessionManager>>();
        provider::<Arc<dyn LlmProvider>>();
        provider::<Box<dyn LlmProvider>>();
        embedder::<Arc<dyn Embedder>>();
        embedder::<Box<dyn Embedder>>();
    }

    /// Every streamed chunk moves an `Event`; growth must be a decision.
    /// Largest kinds today: `Compacted` (88 B), `ToolCall` (80 B), and
    /// `Usage` since the cache split. 120 -> 136 B was accepted for the
    /// split: 16 more bytes copied per event, against an allocation per
    /// model call (and a boxed public field) to keep it out.
    #[test]
    fn event_size_is_budgeted() {
        assert!(size_of::<crate::event::Event>() <= 136);
    }
}
