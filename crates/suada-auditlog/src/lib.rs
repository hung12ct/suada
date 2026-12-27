//! An audit trail for `suada` agents: who had which tool run, who allowed
//! it, and what was turned away, in records that show tampering.
//!
//! - An [`Event`] is one thing that happened. An [`Audit`] makes them for
//!   an agent; make your own for what your program does ([`DataAccess`],
//!   [`ConfigurationChange`], [`Custom`]).
//! - An [`AuditLog`] numbers events, signs them when given a
//!   [`SigningKey`], and writes them, in order, to a [`Sink`]: an OTLP
//!   collector (`OtlpSink`, features `http` and `grpc`), a file
//!   ([`JsonLines`]), or several ([`Fanout`]).
//! - [`verify`] checks records read back: every signature, and that none
//!   is missing between them. Records cut off the end show only against
//!   the last number you know of ([`StreamRange::last`]).
//!
//! Traces are for finding out why a run was slow, and may be sampled or
//! dropped. An audit trail may not: a record that cannot be written is an
//! error, and with [`fail_closed`](AuditBuilder::fail_closed) the action
//! it is about does not happen.
//!
//! ```
//! use suada_auditlog::{Actor, AuditLog, DataAccess, Event, JsonLines, SigningKey};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<(), suada_auditlog::Error> {
//! let key = SigningKey::new("an example, not a real secret")?;
//! let log = AuditLog::builder(JsonLines::new(std::io::stderr()))
//!     .signing_key(key)
//!     .build()?;
//! let who = Actor::tenant("acme").with_actor("alice");
//! log.record(&Event::new(who, DataAccess::new("invoice", "inv-42"))).await?;
//! log.close().await?;
//! # Ok(())
//! # }
//! ```

#[cfg(all(feature = "_otlp", not(any(feature = "http", feature = "grpc"))))]
compile_error!("`_otlp` is not for direct use: enable `http` or `grpc`");

mod agent;
mod error;
mod event;
mod log;
#[cfg(feature = "_otlp")]
mod otlp;
mod record;
mod sink;

pub use agent::{Actors, Audit, AuditBuilder, Detail};
pub use error::{Error, SinkError};
pub use event::{
    Action, Actor, Approval, ApprovalDecision, Change, ConfigurationChange, Custom, DataAccess,
    DataModification, Event, Operation, Outcome, PolicyDecision, Ruling, SecurityViolation,
    ToolInvocation,
};
pub use log::{AuditLog, AuditLogBuilder};
#[cfg(feature = "_otlp")]
pub use otlp::{OtlpError, OtlpProtocol, OtlpSink, OtlpSinkBuilder};
pub use record::{Gap, Record, Report, SigningKey, StreamRange, TraceLink, verify};
pub use sink::{Fanout, JsonLines, Sink};
