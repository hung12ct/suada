//! [`Event`]: who did what, and the limits a record of it keeps.

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::Error;

/// The version of the record format, the last part of every event name.
pub(crate) const SCHEMA_VERSION: &str = "v1";

// Room for real identifiers, but a record must not become a way to move
// payloads.
pub(crate) const MAX_ID: usize = 256;
pub(crate) const MAX_NAME: usize = 128;
pub(crate) const MAX_TEXT: usize = 4096;
const MAX_CONTEXT: usize = 32;
const MAX_LIST: usize = 64;
const MAX_BODY: usize = 256 * 1024;

/// Who acts, and for whom.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize)]
pub struct Actor {
    /// The tenant whose data is touched. Required.
    pub tenant_id: String,
    /// The user or service that acts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actor_id: Option<String>,
    /// Who acts in the actor's name, when someone does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub impersonator_id: Option<String>,
    /// The addresses the request came from.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub source_ips: Vec<String>,
    /// The application that called.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
}

impl Actor {
    /// Someone of `tenant_id`; say who with [`with_actor`](Self::with_actor).
    pub fn tenant(tenant_id: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            ..Self::default()
        }
    }

    /// Sets the [`actor_id`](Self::actor_id).
    #[must_use]
    pub fn with_actor(mut self, id: impl Into<String>) -> Self {
        self.actor_id = Some(id.into());
        self
    }
}

/// One thing that happened, ready for
/// [`AuditLog::record`](crate::AuditLog::record).
///
/// ```
/// use suada_auditlog::{Actor, DataAccess, Event};
///
/// let mut read = DataAccess::new("invoice", "inv-42");
/// read.fields = vec!["total".into()];
/// let event = Event::new(Actor::tenant("acme").with_actor("alice"), read)
///     .with_session("s1")
///     .with_context("ticket", "OPS-7");
/// event.validate()?;
/// # Ok::<(), suada_auditlog::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Event {
    /// Who did it.
    pub actor: Actor,
    /// What was done.
    pub action: Action,
    /// When; `None` is when it is handed to the log.
    pub time: Option<SystemTime>,
    /// The agent session it belongs to.
    pub session_id: Option<String>,
    /// Anything else worth searching by: at most 32 short pairs.
    pub context: BTreeMap<String, String>,
}

impl Event {
    /// `actor` did `action`, now.
    pub fn new(actor: Actor, action: impl Into<Action>) -> Self {
        Self {
            actor,
            action: action.into(),
            time: None,
            session_id: None,
            context: BTreeMap::new(),
        }
    }

    /// Sets when it happened.
    #[must_use]
    pub const fn with_time(mut self, at: SystemTime) -> Self {
        self.time = Some(at);
        self
    }

    /// Sets the agent session.
    #[must_use]
    pub fn with_session(mut self, id: impl Into<String>) -> Self {
        self.session_id = Some(id.into());
        self
    }

    /// Adds a context pair.
    #[must_use]
    pub fn with_context(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.insert(key.into(), value.into());
        self
    }

    /// Checks that a record can be made of it: required fields are set,
    /// and none is over its limit (identifiers 256 bytes, names 128, text
    /// 4096, lists 64 entries, the whole 256 KiB).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidEvent`] naming every broken rule.
    pub fn validate(&self) -> Result<(), Error> {
        self.encode(SystemTime::now()).map(drop)
    }

    /// The time and JSON body of the event's record, once it is valid.
    pub(crate) fn encode(&self, now: SystemTime) -> Result<(SystemTime, String), Error> {
        let time = self.time.unwrap_or(now);
        let mut check = Check::default();
        self.check(time, &mut check);
        let mut body = String::new();
        if check.0.is_empty() {
            match serde_json::to_string(&Body::new(self, time)) {
                Ok(text) => body = text,
                Err(_) => check.fail("payload", "is not JSON"),
            }
            if body.len() > MAX_BODY {
                check.fail("event", "is over 256 KiB");
            }
        }
        if check.0.is_empty() {
            Ok((time, body))
        } else {
            Err(Error::InvalidEvent {
                kind: self.action.kind(),
                violations: check.0,
            })
        }
    }

    fn check(&self, time: SystemTime, check: &mut Check) {
        let who = &self.actor;
        check.required("tenant_id", &who.tenant_id, MAX_ID);
        for (field, id) in [
            ("actor_id", &who.actor_id),
            ("impersonator_id", &who.impersonator_id),
            ("app_id", &who.app_id),
            ("session_id", &self.session_id),
        ] {
            check.optional(field, id.as_deref(), MAX_ID);
        }
        check.list("source_ips", &who.source_ips);
        if time < UNIX_EPOCH {
            check.fail("time", "is before 1970");
        }
        if self.context.len() > MAX_CONTEXT {
            check.fail("context", "has over 32 entries");
        }
        for (key, value) in &self.context {
            check.required("context key", key, MAX_NAME);
            check.max("context value", value, MAX_TEXT);
        }
        self.action.check(check);
    }
}

/// A record's body, as Go's `auditlog` lays it out.
#[derive(Serialize)]
struct Body<'a> {
    kind: &'static str,
    schema_version: &'static str,
    #[serde(with = "suada_core::rfc3339")]
    time: Option<SystemTime>,
    #[serde(flatten)]
    actor: &'a Actor,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    context: &'a BTreeMap<String, String>,
    #[serde(flatten)]
    action: &'a Action,
}

impl<'a> Body<'a> {
    fn new(event: &'a Event, time: SystemTime) -> Self {
        Self {
            kind: event.action.kind(),
            schema_version: SCHEMA_VERSION,
            time: Some(time),
            actor: &event.actor,
            session_id: event.session_id.as_deref(),
            context: &event.context,
            action: &event.action,
        }
    }
}

/// Collects what is wrong with an event. Values are never quoted: the
/// report ends up in logs.
#[derive(Default)]
struct Check(Vec<String>);

impl Check {
    fn fail(&mut self, field: &str, why: &str) {
        self.0.push(format!("{field} {why}"));
    }

    fn max(&mut self, field: &str, value: &str, max: usize) {
        if value.len() > max {
            self.0
                .push(format!("{field} is {} bytes, max {max}", value.len()));
        }
    }

    fn required(&mut self, field: &str, value: &str, max: usize) {
        if value.is_empty() {
            self.fail(field, "is required");
        }
        self.max(field, value, max);
    }

    fn optional(&mut self, field: &str, value: Option<&str>, max: usize) {
        self.max(field, value.unwrap_or_default(), max);
    }

    fn list(&mut self, field: &str, values: &[String]) {
        if values.len() > MAX_LIST {
            self.fail(field, "has over 64 entries");
        }
        for value in values {
            self.required(field, value, MAX_NAME);
        }
    }

    fn changes(&mut self, changes: &[Change]) {
        if changes.len() > MAX_LIST {
            self.fail("changes", "has over 64 entries");
        }
        for change in changes {
            self.required("changes.name", &change.name, MAX_NAME);
            self.optional("changes.old_value", change.old_value.as_deref(), MAX_TEXT);
            self.optional("changes.new_value", change.new_value.as_deref(), MAX_TEXT);
        }
    }
}

/// Declares [`Action`] and what follows from its variants, so a new kind
/// cannot be left out of one of them.
macro_rules! actions {
    ($($(#[$doc:meta])* $kind:ident,)+) => {
        /// What an [`Event`] says was done. Each payload converts into it.
        #[derive(Debug, Clone, PartialEq, Serialize)]
        #[serde(untagged)]
        #[non_exhaustive]
        pub enum Action {
            $($(#[$doc])* $kind($kind),)+
        }

        impl Action {
            /// The kind's name, as records spell it: `ToolInvocation`.
            pub const fn kind(&self) -> &'static str {
                match self {
                    $(Self::$kind(_) => stringify!($kind),)+
                }
            }

            /// The name of the kind's records:
            /// `suada.audit.ToolInvocation.v1`.
            pub(crate) const fn event_name(&self) -> &'static str {
                match self {
                    $(Self::$kind(_) => concat!("suada.audit.", stringify!($kind), ".v1"),)+
                }
            }

            fn check(&self, check: &mut Check) {
                match self {
                    $(Self::$kind(action) => action.check(check),)+
                }
            }
        }

        $(impl From<$kind> for Action {
            fn from(action: $kind) -> Self {
                Self::$kind(action)
            }
        })+
    };
}

actions! {
    /// An agent ran a tool.
    ToolInvocation,
    /// A human ruled on a tool call.
    ApprovalDecision,
    /// The permission policy ruled on a tool call.
    PolicyDecision,
    /// A request was turned away.
    SecurityViolation,
    /// Tenant data was read.
    DataAccess,
    /// Tenant data was written.
    DataModification,
    /// Configuration changed.
    ConfigurationChange,
    /// An event of the application's own.
    Custom,
}

/// How an action ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Outcome {
    /// About to run: what a fail-closed audit writes first.
    Started,
    /// It worked.
    Success,
    /// It did not.
    Failure,
    /// It was dropped before it finished, so it may have half happened.
    Cancelled,
}

/// One tool call of an agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ToolInvocation {
    /// The tool's name.
    pub tool: String,
    /// The call's ID, as the model gave it: the one on the approval and
    /// the policy ruling of the same call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// The call's correlation ID, as on the run's events and in the stored
    /// history.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<String>,
    /// How it ended.
    pub outcome: Outcome,
    /// What kind of failure it was: `transient`, `user`, `timeout`,
    /// `panic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
    /// The failure's message, which may quote data.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// How long it took, in nanoseconds on the record.
    #[serde(
        rename = "duration_ns",
        skip_serializing_if = "Option::is_none",
        serialize_with = "nanoseconds"
    )]
    pub duration: Option<Duration>,
    /// The arguments' keyed fingerprint
    /// ([`SigningKey::fingerprint`](crate::SigningKey::fingerprint)):
    /// matches the record to a known request without storing it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args_hmac: Option<String>,
    /// The arguments, as JSON text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<String>,
    /// What the tool returned. A result hook may have changed what the
    /// model read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
}

impl ToolInvocation {
    /// A call of `tool` that ended with `outcome`.
    pub fn new(tool: impl Into<String>, outcome: Outcome) -> Self {
        Self {
            tool: tool.into(),
            call_id: None,
            correlation_id: None,
            outcome,
            error_kind: None,
            error: None,
            duration: None,
            args_hmac: None,
            args: None,
            result: None,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("tool", &self.tool, MAX_NAME);
        check.optional("call_id", self.call_id.as_deref(), MAX_ID);
        check.optional("correlation_id", self.correlation_id.as_deref(), MAX_ID);
        check.optional("error_kind", self.error_kind.as_deref(), MAX_NAME);
        check.optional("error", self.error.as_deref(), MAX_TEXT);
        check.optional("args_hmac", self.args_hmac.as_deref(), MAX_NAME);
        check.optional("args", self.args.as_deref(), MAX_TEXT);
        check.optional("result", self.result.as_deref(), MAX_TEXT);
    }
}

// `&Option<T>`: serde passes the field by reference.
#[expect(clippy::ref_option)]
fn nanoseconds<S: serde::Serializer>(d: &Option<Duration>, ser: S) -> Result<S::Ok, S::Error> {
    let nanos = d.unwrap_or_default().as_nanos();
    ser.serialize_u64(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// How a human ruled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Approval {
    /// Approved.
    Approved,
    /// Refused.
    Denied,
    /// Given its result by the person asked; the tool did not run.
    Answered,
    /// Nobody answered in time.
    TimedOut,
    /// The run ended first.
    Cancelled,
    /// Refused unasked: there was nobody to ask.
    NoApprover,
}

/// A human's ruling on a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ApprovalDecision {
    /// The tool's name.
    pub tool: String,
    /// The call's ID, as the model gave it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// The ruling.
    pub decision: Approval,
    /// The fingerprint of the arguments that were shown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args_hmac: Option<String>,
}

impl ApprovalDecision {
    /// `decision` on a call of `tool`.
    pub fn new(tool: impl Into<String>, decision: Approval) -> Self {
        Self {
            tool: tool.into(),
            call_id: None,
            decision,
            args_hmac: None,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("tool", &self.tool, MAX_NAME);
        check.optional("call_id", self.call_id.as_deref(), MAX_ID);
        check.optional("args_hmac", self.args_hmac.as_deref(), MAX_NAME);
    }
}

/// How a policy ruled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Ruling {
    /// It may run.
    Allow,
    /// It may not.
    Deny,
    /// A human must approve it.
    Confirm,
}

/// The permission policy's ruling on a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct PolicyDecision {
    /// The tool's name.
    pub tool: String,
    /// The call's ID, as the model gave it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// The ruling.
    pub decision: Ruling,
    /// The policy that ruled, when it has a name: `plan_mode`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy: Option<String>,
    /// The fingerprint of the arguments that were judged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args_hmac: Option<String>,
}

impl PolicyDecision {
    /// `decision` on a call of `tool`.
    pub fn new(tool: impl Into<String>, decision: Ruling) -> Self {
        Self {
            tool: tool.into(),
            call_id: None,
            decision,
            policy: None,
            args_hmac: None,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("tool", &self.tool, MAX_NAME);
        check.optional("call_id", self.call_id.as_deref(), MAX_ID);
        check.optional("policy", self.policy.as_deref(), MAX_NAME);
        check.optional("args_hmac", self.args_hmac.as_deref(), MAX_NAME);
    }
}

/// A request that was turned away: a rejected prompt, a caller without
/// the right.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct SecurityViolation {
    /// What kind: `hook_rejected`, `unauthorized`.
    pub category: String,
    /// What happened.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl SecurityViolation {
    /// A violation of kind `category`.
    pub fn new(category: impl Into<String>) -> Self {
        Self {
            category: category.into(),
            detail: None,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("category", &self.category, MAX_NAME);
        check.optional("detail", self.detail.as_deref(), MAX_TEXT);
    }
}

/// A read of tenant data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct DataAccess {
    /// What was read: `invoice`.
    pub object_type: String,
    /// Which one.
    pub object_id: String,
    /// The fields read.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<String>,
    /// Through what: `api`, `tool:sql`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
}

impl DataAccess {
    /// A read of `object_id`, a `object_type`.
    pub fn new(object_type: impl Into<String>, object_id: impl Into<String>) -> Self {
        Self {
            object_type: object_type.into(),
            object_id: object_id.into(),
            fields: Vec::new(),
            channel: None,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("object_type", &self.object_type, MAX_NAME);
        check.required("object_id", &self.object_id, MAX_ID);
        check.list("fields", &self.fields);
        check.optional("channel", self.channel.as_deref(), MAX_NAME);
    }
}

/// What was done to data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Operation {
    /// Created.
    Create,
    /// Updated.
    Update,
    /// Deleted.
    Delete,
}

/// One attribute's value before and after.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Change {
    /// The attribute.
    pub name: String,
    /// Its value before; `None` when it had none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_value: Option<String>,
    /// Its value after; `None` when it was removed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_value: Option<String>,
}

/// A write of tenant data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct DataModification {
    /// What was written: `invoice`.
    pub object_type: String,
    /// Which one.
    pub object_id: String,
    /// What was done to it.
    pub operation: Operation,
    /// What changed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<Change>,
    /// How it ended.
    pub outcome: Outcome,
}

impl DataModification {
    /// `operation` on `object_id`, a `object_type`, that ended with
    /// `outcome`.
    pub fn new(
        object_type: impl Into<String>,
        object_id: impl Into<String>,
        operation: Operation,
        outcome: Outcome,
    ) -> Self {
        Self {
            object_type: object_type.into(),
            object_id: object_id.into(),
            operation,
            changes: Vec::new(),
            outcome,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("object_type", &self.object_type, MAX_NAME);
        check.required("object_id", &self.object_id, MAX_ID);
        check.changes(&self.changes);
    }
}

/// A change to a tenant's or the system's configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ConfigurationChange {
    /// What was configured: `quota`.
    pub object_type: String,
    /// Which one.
    pub object_id: String,
    /// What changed. At least one.
    pub changes: Vec<Change>,
    /// How it ended.
    pub outcome: Outcome,
}

impl ConfigurationChange {
    /// `changes` to `object_id`, a `object_type`, that ended with
    /// `outcome`.
    pub fn new(
        object_type: impl Into<String>,
        object_id: impl Into<String>,
        changes: Vec<Change>,
        outcome: Outcome,
    ) -> Self {
        Self {
            object_type: object_type.into(),
            object_id: object_id.into(),
            changes,
            outcome,
        }
    }

    fn check(&self, check: &mut Check) {
        check.required("object_type", &self.object_type, MAX_NAME);
        check.required("object_id", &self.object_id, MAX_ID);
        if self.changes.is_empty() {
            check.fail("changes", "is required");
        }
        check.changes(&self.changes);
    }
}

/// An event this crate has no type for.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Custom {
    /// What happened: a lowercase name of letters, digits, `_` and `.`, at
    /// most 64 long, such as `export.requested`.
    pub name: String,
    /// Its details.
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub payload: Map<String, Value>,
}

impl Custom {
    /// The event `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            payload: Map::new(),
        }
    }

    fn check(&self, check: &mut Check) {
        let rest = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.';
        let first = self.name.bytes().next();
        if self.name.len() > 64
            || !first.is_some_and(|b| b.is_ascii_lowercase())
            || !self.name.bytes().all(rest)
        {
            check.fail("name", "is not a lowercase dotted name of at most 64 bytes");
        }
    }
}

/// `text`, cut to fit `max` bytes with a note of what is missing.
pub(crate) fn clip(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let marker = |cut: usize| format!("…[truncated {} bytes]", text.len() - cut);
    let mut cut = max.saturating_sub(marker(0).len());
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut out = text.get(..cut).unwrap_or_default().to_owned();
    out.push_str(&marker(cut));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn violations(event: &Event) -> Vec<String> {
        match event.validate() {
            Err(Error::InvalidEvent { violations, .. }) => violations,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_broken_event_names_every_rule_and_quotes_nothing() {
        let mut call = ToolInvocation::new("", Outcome::Success);
        call.args = Some("x".repeat(5000));
        let event = Event::new(Actor::default(), call).with_context("", "secret");
        assert_eq!(
            violations(&event),
            [
                "tenant_id is required",
                "context key is required",
                "tool is required",
                "args is 5000 bytes, max 4096",
            ]
        );
    }

    #[test]
    fn a_payload_of_any_size_is_refused_over_the_limit() {
        let mut custom = Custom::new("export.done");
        custom
            .payload
            .insert("blob".into(), "x".repeat(MAX_BODY).into());
        let event = Event::new(Actor::tenant("t"), custom);
        assert_eq!(violations(&event), ["event is over 256 KiB"]);
        for name in ["", "Export", "1st", "a b", &"a".repeat(65)] {
            assert!(
                Event::new(Actor::tenant("t"), Custom::new(name))
                    .validate()
                    .is_err()
            );
        }
    }

    #[test]
    fn clipped_text_fits_and_says_so() {
        assert_eq!(clip("short", 5), "short");
        let clipped = clip(&"é".repeat(100), 64);
        assert!(clipped.len() <= 64, "{}", clipped.len());
        assert!(clipped.ends_with(" bytes]"), "{clipped}");
    }
}
