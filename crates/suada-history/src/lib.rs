//! Session storage for suada agents: implementations of
//! [`SessionManager`](suada_core::SessionManager).
//!
//! - [`InMemorySessions`]: a process-local store, for tests, demos and
//!   short-lived agents.

mod memory;

pub use memory::InMemorySessions;

#[cfg(test)]
mod tests {
    #[test]
    fn stores_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::InMemorySessions>();
    }
}
