//! [`Error`] and [`SinkError`].

use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;

/// An event was not audited, or the audit log could not be set up.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The event breaks the limits audit records keep, and was not queued.
    #[error("auditlog: invalid {kind} event: {}", violations.join("; "))]
    InvalidEvent {
        /// The event's kind.
        kind: &'static str,
        /// Every rule it breaks, by field. Values are not quoted.
        violations: Vec<String>,
    },
    /// The queue had no room, and the event was dropped.
    #[error("auditlog: queue full, event dropped")]
    QueueFull,
    /// The log was closed.
    #[error("auditlog: closed")]
    Closed,
    /// The sink did not take the records.
    #[error("auditlog: writing records")]
    Write(#[source] SinkError),
    /// A signing key is shorter than 16 bytes: guessable.
    #[error("auditlog: signing key has {len} bytes, want at least 16")]
    ShortKey {
        /// Its length.
        len: usize,
    },
    /// A log was built outside a tokio runtime, which its writer runs on.
    #[error("auditlog: no tokio runtime to write on")]
    NoRuntime,
    /// The operating system gave no random bytes.
    #[error("auditlog: no randomness")]
    Random(#[source] SinkError),
    /// A setting cannot be used. Its value is not quoted: it may be a
    /// secret.
    #[error("auditlog: {name}: {reason}")]
    Config {
        /// The environment variable or builder method.
        name: String,
        /// What is wrong with it.
        reason: String,
    },
}

/// A failure below the audit log, shared by every event it hit. Reach the
/// error itself with [`downcast_ref`](Self::downcast_ref).
#[derive(Debug, Clone)]
pub struct SinkError(Arc<dyn StdError + Send + Sync>);

impl SinkError {
    /// A failure caused by `source`.
    pub fn new(source: impl Into<Box<dyn StdError + Send + Sync>>) -> Self {
        Self(source.into().into())
    }

    /// The failure, if it is an `E`.
    pub fn downcast_ref<E: StdError + 'static>(&self) -> Option<&E> {
        self.0.downcast_ref()
    }
}

impl fmt::Display for SinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl StdError for SinkError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.0.source()
    }
}

/// An error and its causes on one line, for logs.
pub(crate) struct Chain<'a>(pub(crate) &'a dyn StdError);

impl fmt::Display for Chain<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)?;
        let mut next = self.0.source();
        while let Some(cause) = next {
            write!(f, ": {cause}")?;
            next = cause.source();
        }
        Ok(())
    }
}
