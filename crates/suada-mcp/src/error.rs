//! [`Error`] for a connection or a listing, [`SkippedTool`] for one tool
//! left out of it.

use std::error::Error as StdError;
use std::fmt::{self, Write as _};
use std::ops::Deref;
use std::time::Duration;

use rmcp::service::{ClientInitializeError, ServiceError};

/// A session could not be opened, listed or closed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The handshake failed. The source says whether the server asks for
    /// authorization
    /// ([`is_authorization_required`](ClientInitializeError::is_authorization_required)).
    #[error("mcp: connecting to the server")]
    Connect(#[source] SdkError<ClientInitializeError>),
    /// The server did not answer `tools/list`, or answered with an error.
    #[error("mcp: listing tools")]
    List(#[source] SdkError<ServiceError>),
    /// The server refused to announce changes of its tools, or the request
    /// for them failed.
    #[error("mcp: subscribing to tool list changes")]
    Subscribe(#[source] SdkError<ServiceError>),
    /// The server's answer to `tools/list` breaks the protocol.
    #[error("mcp: listing tools: {0}")]
    Protocol(&'static str),
    /// The server lists more tools than [`Limits::max_tools`](crate::Limits::max_tools).
    #[error("mcp: the server lists more than {limit} tools")]
    TooManyTools {
        /// The limit in force.
        limit: usize,
    },
    /// A step took longer than it may.
    #[error("mcp: {what} took longer than {limit:?}")]
    Timeout {
        /// The step: `"handshake"`, `"listing tools"` or `"closing"`.
        what: &'static str,
        /// The limit in force.
        limit: Duration,
    },
    /// The connection has ended.
    #[error("mcp: session closed")]
    Closed,
}

/// Longest text an [`SdkError`] prints, in bytes.
const MAX_SDK_TEXT: usize = 4 << 10;

/// An `rmcp` error as the source of one of this crate's. It prints at most
/// 4 KiB: the text can quote whatever the server sent. It dereferences to
/// the error itself, for its variants and methods. Its message already
/// includes its causes, so it has no [`source`](StdError::source).
pub struct SdkError<E>(Box<E>);

impl<E> SdkError<E> {
    pub(crate) fn new(err: E) -> Self {
        Self(Box::new(err))
    }
}

impl<E> Deref for SdkError<E> {
    type Target = E;

    fn deref(&self) -> &E {
        &self.0
    }
}

impl<E: fmt::Display> fmt::Display for SdkError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Bounded::write(f, format_args!("{}", self.0))
    }
}

impl<E: fmt::Debug> fmt::Debug for SdkError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Bounded::write(f, format_args!("{:?}", self.0))
    }
}

impl<E: fmt::Debug + fmt::Display> StdError for SdkError<E> {}

/// Passes the first [`MAX_SDK_TEXT`] bytes on and drops the rest, so a long
/// text is cut without being built.
struct Bounded<'a, 'b> {
    out: &'a mut fmt::Formatter<'b>,
    left: usize,
    cut: bool,
}

impl<'a, 'b> Bounded<'a, 'b> {
    fn write(out: &'a mut fmt::Formatter<'b>, text: fmt::Arguments<'_>) -> fmt::Result {
        let mut bounded = Bounded {
            out,
            left: MAX_SDK_TEXT,
            cut: false,
        };
        // An error from here is either the cut, which ends the walk early,
        // or the formatter's own.
        let result = bounded.write_fmt(text);
        if bounded.cut {
            return bounded.out.write_char('…');
        }
        result
    }
}

impl fmt::Write for Bounded<'_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if s.len() <= self.left {
            self.left -= s.len();
            return self.out.write_str(s);
        }
        let (head, _) = s.split_at(s.floor_char_boundary(self.left));
        self.out.write_str(head)?;
        self.left = 0;
        self.cut = true;
        Err(fmt::Error)
    }
}

/// A tool the server listed that is not offered to the model, and why.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("mcp: skipped tool {name:?}: {reason}")]
#[non_exhaustive]
pub struct SkippedTool {
    /// The server's name for it, cut to 128 characters; empty when it has
    /// none.
    pub name: String,
    /// Why.
    pub reason: SkipReason,
}

/// Why a listed tool was skipped.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SkipReason {
    /// The entry is not an MCP tool definition.
    #[error("not a valid tool definition")]
    Malformed,
    /// The tool has no name.
    #[error("the name is empty")]
    EmptyName,
    /// The name, prefix included, is over the 64 characters providers take.
    #[error("the name {0:?} is over 64 characters")]
    NameTooLong(String),
    /// The name is one the agent uses itself.
    #[error("the name {0:?} is reserved")]
    ReservedName(String),
    /// Another tool already has the name: one of this server's, which reads
    /// the same once characters providers refuse are replaced, or one
    /// already in the registry.
    #[error("the name {0:?} is taken")]
    NameTaken(String),
    /// The input schema is not an object schema.
    #[error("input schema: {0}")]
    InvalidSchema(&'static str),
    /// The input schema has, at its root, a keyword some provider refuses
    /// there.
    #[error("input schema: {0:?} at the root is not accepted by every provider")]
    RootKeyword(&'static str),
    /// A parameter's name, cut to 128 characters, has characters some
    /// provider refuses, or is over 64 long.
    #[error("input schema: the parameter name {0:?} is not accepted by every provider")]
    ParameterName(String),
    /// The input schema nests deeper than 32 levels.
    #[error("input schema: nested deeper than 32 levels")]
    SchemaTooDeep,
    /// Description and schema are over
    /// [`Limits::max_definition_bytes`](crate::Limits::max_definition_bytes).
    #[error("the definition is {bytes} bytes, over the limit of {limit}")]
    DefinitionTooLarge {
        /// Its size.
        bytes: usize,
        /// The limit in force.
        limit: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_errors_print_a_bounded_text() {
        let long = SdkError::new(ServiceError::Cancelled {
            reason: Some("é".repeat(MAX_SDK_TEXT)),
        });
        for text in [long.to_string(), format!("{long:?}")] {
            assert!(text.len() <= MAX_SDK_TEXT + '…'.len_utf8());
            assert!(text.ends_with("é…"));
        }
        let short = SdkError::new(ServiceError::TransportClosed);
        assert_eq!(short.to_string(), "Transport closed");
        assert!(matches!(*short, ServiceError::TransportClosed));
    }
}
