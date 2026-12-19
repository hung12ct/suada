//! What the SQL stores share: checked table names, the listings' texts,
//! decoding ([`codec`]) and the message rows a save writes ([`rows`]); and
//! the store of the databases with no tables of Go's (`store`).

pub(crate) mod codec;
#[cfg(any(feature = "postgres", feature = "sqlite"))]
mod dialect;
pub(crate) mod rows;
#[cfg(any(feature = "postgres", feature = "sqlite"))]
mod schema;
#[cfg(any(feature = "postgres", feature = "sqlite"))]
mod store;

use std::fmt;
use std::sync::Arc;

#[cfg(feature = "postgres")]
pub use self::store::PostgresSessions;
#[cfg(feature = "sqlite")]
pub use self::store::SqliteSessions;
#[cfg(any(feature = "postgres", feature = "sqlite"))]
pub use self::store::{SqlBackend, SqlSessions};
use crate::SessionOrder;

/// One statement's text, cheap to hand to each query.
pub(crate) type Sql = Arc<str>;

/// The orders a listing is written for, in [`Listings`] order.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Order {
    Recent,
    Oldest,
    Key,
}

/// The listing statements, each written once.
#[derive(Debug)]
pub(crate) struct Listings([Sql; 6]);

impl Listings {
    /// `listing` writes the text with or without the soft-deleted.
    pub(crate) fn new(listing: impl Fn(bool, Order) -> String) -> Self {
        let sql = |deleted, order| -> Sql { listing(deleted, order).into() };
        Self([
            sql(false, Order::Recent),
            sql(false, Order::Oldest),
            sql(false, Order::Key),
            sql(true, Order::Recent),
            sql(true, Order::Oldest),
            sql(true, Order::Key),
        ])
    }

    pub(crate) fn get(&self, include_deleted: bool, order: SessionOrder) -> &Sql {
        let [recent, oldest, key, all_recent, all_oldest, all_key] = &self.0;
        match (include_deleted, order) {
            (false, SessionOrder::Recent) => recent,
            (false, SessionOrder::Oldest) => oldest,
            (false, SessionOrder::Key) => key,
            (true, SessionOrder::Recent) => all_recent,
            (true, SessionOrder::Oldest) => all_oldest,
            (true, SessionOrder::Key) => all_key,
        }
    }
}

/// The name of a table a SQL store keeps sessions in. Statements cannot
/// bind a table name, so it is written into their text: only names of
/// ASCII letters, digits and `_`, not starting with a digit, at most 63
/// characters (Postgres cuts a longer one short; MySQL takes 64), are
/// accepted, which keeps any name from changing what a statement does.
///
/// ```
/// use suada_history::TableName;
///
/// assert!(TableName::new("chatbot_sessions").is_ok());
/// assert!(TableName::new("sessions; DROP TABLE users").is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TableName(Box<str>);

impl TableName {
    /// The longest name every backend keeps whole.
    pub const MAX_LEN: usize = 63;

    /// `name`, if it is one a store can write into its statements.
    ///
    /// # Errors
    ///
    /// [`InvalidTableName`] for an empty name, a longer one than
    /// [`MAX_LEN`](Self::MAX_LEN), one starting with a digit or holding
    /// anything but ASCII letters, digits and `_`.
    pub fn new(name: impl Into<String>) -> Result<Self, InvalidTableName> {
        let name = name.into();
        let mut bytes = name.bytes();
        let valid = bytes
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
            && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && name.len() <= Self::MAX_LEN;
        if valid {
            Ok(Self(name.into_boxed_str()))
        } else {
            Err(InvalidTableName { name })
        }
    }

    /// The name.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// A name known valid at compile time.
    pub(crate) fn from_static(name: &'static str) -> Self {
        Self(name.into())
    }
}

impl fmt::Display for TableName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for TableName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// A table name [`TableName::new`] refused. One way to fail, so a struct
/// rather than an enum; not a [`SessionError`](suada_core::SessionError),
/// since it comes from configuring a store, before any session call.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "history: invalid table name {name:?} (want 1 to 63 ASCII letters, digits or `_`, not starting with a digit)"
)]
pub struct InvalidTableName {
    name: String,
}

impl InvalidTableName {
    /// The name refused.
    pub fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_identifiers_are_table_names() {
        for good in ["agent_sessions", "_x", "A1", &"a".repeat(63)] {
            assert_eq!(TableName::new(good).unwrap().as_str(), good);
        }
        // Go's refusals, and what it lets through (longer than a database keeps).
        for bad in [
            "",
            "1sessions",
            "sessions; DROP TABLE",
            "`sessions`",
            "my sessions",
            "sessions'",
            "sessiöns",
            &"a".repeat(64),
        ] {
            let err = TableName::new(bad).unwrap_err();
            assert_eq!(err.name(), bad);
        }
    }
}
