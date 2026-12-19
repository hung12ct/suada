//! Cross-session memory stores for suada agents: implementations of
//! [`NoteStore`](suada_core::memory::NoteStore).
//!
//! - [`InMemoryNotes`]: a process-local store, bounded per scope, for
//!   tests, demos and single-node agents that can rebuild memory after a
//!   restart.

mod in_memory;

pub use in_memory::{DEFAULT_MAX_NOTES_PER_SCOPE, InMemoryNotes};

#[cfg(test)]
mod tests {
    #[test]
    fn stores_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::InMemoryNotes>();
    }
}
