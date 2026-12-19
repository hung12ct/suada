//! What the SQL stores share: table names checked once, where they are made.

use std::fmt;

/// The name of a table a SQL store keeps sessions in. Statements cannot
/// bind a table name, so it is written into their text: only names of
/// ASCII letters, digits and `_`, not starting with a digit, at most 64
/// characters (MySQL's limit), are accepted, which keeps any name from
/// changing what a statement does.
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
    /// The longest name MySQL accepts.
    pub const MAX_LEN: usize = 64;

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
    "history: invalid table name {name:?} (want 1 to 64 ASCII letters, digits or `_`, not starting with a digit)"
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
        for good in ["agent_sessions", "_x", "A1", &"a".repeat(64)] {
            assert_eq!(TableName::new(good).unwrap().as_str(), good);
        }
        // Go's refusals, and what it lets through (longer than MySQL takes).
        for bad in [
            "",
            "1sessions",
            "sessions; DROP TABLE",
            "`sessions`",
            "my sessions",
            "sessions'",
            "sessiöns",
            &"a".repeat(65),
        ] {
            let err = TableName::new(bad).unwrap_err();
            assert_eq!(err.name(), bad);
        }
    }
}
