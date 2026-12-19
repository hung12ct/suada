//! Session storage for suada agents: implementations of
//! [`SessionManager`](suada_core::SessionManager), each also a
//! [`SessionCatalog`] (listing, titles, soft deletion).
//!
//! - [`InMemorySessions`]: a process-local store, for tests, demos and
//!   short-lived agents.
//! - `FileSessions` (feature `file`): one JSON file per session in a
//!   directory, the format of Go's `FileSessionManager`, so either library
//!   reads what the other wrote.
//! - `MySqlSessions` (feature `mysql`): sessions in MySQL, in the tables of
//!   Go's `MySQLSessionManager`, histories in a JSON column or a row per
//!   message.
//!
//! A store with a system prompt reads it into every history; see
//! [`InMemorySessions`]. Branching a conversation is
//! [`SessionManager::fork`](suada_core::SessionManager::fork).

mod catalog;
mod clock;
#[cfg(feature = "file")]
mod file;
mod memory;
#[cfg(feature = "mysql")]
mod mysql;
mod prompt;
#[cfg(feature = "mysql")]
mod sql;

pub use catalog::{SessionCatalog, SessionMeta, SessionOrder, SessionQuery};
#[cfg(feature = "file")]
pub use file::FileSessions;
pub use memory::InMemorySessions;
#[cfg(feature = "mysql")]
pub use mysql::MySqlSessions;
#[cfg(feature = "mysql")]
pub use sql::{InvalidTableName, TableName};

#[cfg(test)]
mod tests {
    #[test]
    fn stores_are_send_sync() {
        fn check<T: Send + Sync>() {}
        fn catalog<T: crate::SessionCatalog>() {}
        check::<crate::InMemorySessions>();
        #[cfg(feature = "file")]
        check::<crate::FileSessions>();
        #[cfg(feature = "mysql")]
        check::<crate::MySqlSessions>();
        check::<std::sync::Arc<dyn crate::SessionCatalog>>();
        catalog::<std::sync::Arc<crate::InMemorySessions>>();
        catalog::<Box<dyn crate::SessionCatalog>>();
    }
}
