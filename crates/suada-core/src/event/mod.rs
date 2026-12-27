//! Events streamed by an agent run.
//!
//! An [`Event`] is a typed [`EventKind`] plus sub-agent provenance. On the
//! wire it is a tagged envelope, the one gopheragent sends:
//!
//! ```json
//! {"type":"content","source":"subagent:a","parent_id":"s-1","payload":{"text":"hi"}}
//! ```
//!
//! Consumers `match` on [`Event::kind`]; the enum is `#[non_exhaustive]`, so
//! keep a wildcard arm for kinds added later.
//!
//! Payload structs have public fields and `Default`; build them with
//! struct-update syntax (`..Default::default()`) so fields added later do
//! not break the call site.
//!
//! ```
//! use suada_core::event::{ContentEvent, Event, EventKind};
//!
//! let ev: Event = serde_json::from_str(r#"{"type":"content","payload":{"text":"hi"}}"#)?;
//! if let EventKind::Content(c) = &ev.kind {
//!     println!("{}", c.text);
//! }
//! # Ok::<(), serde_json::Error>(())
//! ```

mod payload;

use std::sync::Arc;

use serde::ser::SerializeMap as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

pub use payload::*;

/// One streamed event.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Event {
    /// What happened.
    pub kind: EventKind,
    /// Emitter chain for an event forwarded from a sub-agent, outermost hop
    /// first: `subagent:a>subagent:b`. `None` when the receiving agent
    /// produced it.
    pub source: Option<Arc<str>>,
    /// Session key at the top of the forwarding chain.
    pub parent_id: Option<Arc<str>>,
}

impl Event {
    /// An event produced by the receiving agent itself.
    pub fn new(kind: impl Into<EventKind>) -> Self {
        Self {
            kind: kind.into(),
            source: None,
            parent_id: None,
        }
    }

    /// The wire `type` tag.
    pub fn wire_type(&self) -> &str {
        self.kind.wire_type()
    }

    /// Stamps provenance on an event being forwarded from a sub-agent to its
    /// parent's stream. An existing source gets `source` prepended with `>`,
    /// so the outermost hop reads first; `parent_id` is always replaced.
    ///
    /// Takes `&Arc<str>` so the common single-hop case shares the forwarder's
    /// strings instead of allocating per event.
    #[must_use]
    pub fn forwarded(mut self, source: &Arc<str>, parent_id: &Arc<str>) -> Self {
        self.source = Some(match self.source.take() {
            None => Arc::clone(source),
            Some(inner) if inner.is_empty() => Arc::clone(source),
            Some(inner) => format!("{source}>{inner}").into(),
        });
        self.parent_id = Some(Arc::clone(parent_id));
        self
    }
}

impl From<EventKind> for Event {
    fn from(kind: EventKind) -> Self {
        Self::new(kind)
    }
}

/// Declares [`EventKind`] together with everything keyed on the wire tag,
/// so adding a kind is one line and the tag table cannot drift.
macro_rules! event_kinds {
    ($( $(#[$doc:meta])* $variant:ident($payload:ty) = $wire:literal, )*) => {
        /// What an [`Event`] reports.
        #[derive(Debug, Clone, PartialEq)]
        #[non_exhaustive]
        pub enum EventKind {
            $( $(#[$doc])* $variant($payload), )*
            /// A type this version does not know, or a payload that did not
            /// match its type. Re-encodes byte for byte.
            Unknown(UnknownEvent),
        }

        impl EventKind {
            /// Every wire `type` tag this version decodes.
            pub const WIRE_TYPES: &'static [&'static str] = &[$($wire),*];

            /// The wire `type` tag.
            pub fn wire_type(&self) -> &str {
                match self {
                    $( Self::$variant(_) => $wire, )*
                    Self::Unknown(u) => &u.event_type,
                }
            }

            fn serialize_payload<M: serde::ser::SerializeMap>(&self, map: &mut M) -> Result<(), M::Error> {
                match self {
                    $( Self::$variant(p) => map.serialize_entry("payload", p), )*
                    Self::Unknown(u) => match &u.payload {
                        Some(raw) => map.serialize_entry("payload", raw),
                        None => Ok(()),
                    },
                }
            }

            /// Decodes a payload for `event_type`. Falls back to
            /// [`EventKind::Unknown`] rather than failing, so one odd event
            /// cannot end a consumer's stream; nothing is lost because the
            /// raw payload is kept.
            fn decode(event_type: String, payload: Option<Box<RawValue>>) -> Self {
                // A missing or null payload is an empty one to a known kind.
                let raw = payload
                    .as_deref()
                    .map(RawValue::get)
                    .filter(|raw| *raw != "null")
                    .unwrap_or("{}");
                let decoded = match event_type.as_str() {
                    $( $wire => serde_json::from_str::<$payload>(raw).map(Self::$variant), )*
                    _ => return Self::Unknown(UnknownEvent { event_type, payload }),
                };
                decoded.unwrap_or_else(|_| Self::Unknown(UnknownEvent { event_type, payload }))
            }
        }

        $(
            impl From<$payload> for EventKind {
                fn from(p: $payload) -> Self {
                    Self::$variant(p)
                }
            }

            impl From<$payload> for Event {
                fn from(p: $payload) -> Self {
                    Self::new(p)
                }
            }
        )*
    };
}

event_kinds! {
    /// Assistant text.
    Content(ContentEvent) = "content",
    /// Reasoning or narration.
    Thought(ThoughtEvent) = "thought",
    /// A tool is about to run.
    ToolCall(ToolCallEvent) = "tool_call",
    /// A running tool's status.
    ToolProgress(ToolProgressEvent) = "tool_progress",
    /// A tool call awaits approval.
    ActionRequired(ActionRequiredEvent) = "action_required",
    /// Token usage of an LLM call.
    Usage(UsageEvent) = "usage",
    /// Terminal failure.
    Error(ErrorEvent) = "error",
    /// Stream finished after a final answer.
    Done(DoneEvent) = "done",
    /// A self-critique round's answer.
    Reflected(ReflectedEvent) = "reflected",
    /// A tool call parsed mid-stream.
    ToolCallReady(ToolCallReadyEvent) = "tool_call_ready",
    /// The session's task list.
    TaskList(TaskListEvent) = "task_list",
    /// Iteration cap reached.
    MaxItersReached(MaxItersReachedEvent) = "max_iters_reached",
    /// A new session started.
    SessionCreated(SessionCreatedEvent) = "session_created",
    /// A configured cap fired.
    LimitExhausted(LimitExhaustedEvent) = "limit_exhausted",
    /// A human denied a tool call.
    HitlDenied(HitlDeniedEvent) = "hitl_denied",
    /// An approval prompt expired.
    HitlTimedOut(HitlTimedOutEvent) = "hitl_timed_out",
    /// A regenerate replay started.
    Regenerated(RegeneratedEvent) = "regenerated",
    /// A continue resume started.
    Continued(ContinuedEvent) = "continued",
    /// Memory notes were loaded.
    MemoryLoaded(MemoryLoadedEvent) = "memory_loaded",
    /// A memory consolidation finished.
    MemoryConsolidated(MemoryConsolidatedEvent) = "memory_consolidated",
    /// Older turns were condensed.
    Compacted(CompactedEvent) = "compacted",
    /// Run usage and cost.
    RunCost(RunCostEvent) = "run_cost",
    /// Context pruning rewrote the request.
    ContextTrace(ContextTraceEvent) = "context_trace",
    /// The turn left some derived state inconsistent.
    Degraded(DegradedEvent) = "degraded",
}

impl EventKind {
    /// Whether this kind is in [`EventKind::WIRE_TYPES`], i.e. not
    /// [`EventKind::Unknown`].
    pub const fn is_known(&self) -> bool {
        !matches!(self, Self::Unknown(_))
    }
}

impl From<UnknownEvent> for EventKind {
    fn from(u: UnknownEvent) -> Self {
        Self::Unknown(u)
    }
}

impl Serialize for Event {
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        let mut map = ser.serialize_map(None)?;
        map.serialize_entry("type", self.kind.wire_type())?;
        if let Some(source) = &self.source {
            map.serialize_entry("source", source)?;
        }
        if let Some(parent_id) = &self.parent_id {
            map.serialize_entry("parent_id", parent_id)?;
        }
        self.kind.serialize_payload(&mut map)?;
        map.end()
    }
}

/// Requires a JSON deserializer: the payload is buffered as a
/// [`RawValue`] until the `type` tag, which may come after it, is known.
impl<'de> Deserialize<'de> for Event {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Envelope {
            #[serde(rename = "type", default)]
            event_type: String,
            #[serde(default)]
            source: Option<Arc<str>>,
            #[serde(default)]
            parent_id: Option<Arc<str>>,
            // `Some` whenever the key is present, `null` included, so an
            // unknown event re-encodes as it came.
            #[serde(default, deserialize_with = "present")]
            payload: Option<Box<RawValue>>,
        }

        fn present<'de, D: Deserializer<'de>>(de: D) -> Result<Option<Box<RawValue>>, D::Error> {
            Box::<RawValue>::deserialize(de).map(Some)
        }

        let env = Envelope::deserialize(de)?;
        Ok(Self {
            kind: EventKind::decode(env.event_type, env.payload),
            // Go writes "" as absent; normalize so `None` is the only empty.
            source: env.source.filter(|s| !s.is_empty()),
            parent_id: env.parent_id.filter(|s| !s.is_empty()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(json: &str) -> Event {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn a_missing_regenerated_index_is_minus_one_on_the_wire() {
        for (index, json) in [
            (
                None,
                r#"{"type":"regenerated","payload":{"previous_assistant_index":-1,"truncated_at":1}}"#,
            ),
            (
                Some(4),
                r#"{"type":"regenerated","payload":{"previous_assistant_index":4,"truncated_at":1}}"#,
            ),
        ] {
            let ev = decode(json);
            let EventKind::Regenerated(payload) = &ev.kind else {
                panic!("decoded as {:?}", ev.kind);
            };
            assert_eq!(payload.previous_assistant_index, index);
            assert_eq!(serde_json::to_string(&ev).unwrap(), json);
        }
    }

    #[test]
    fn unknown_type_reencodes_verbatim() {
        let json = r#"{"type":"future_kind","payload":{"x":[1,2]}}"#;
        let ev = decode(json);
        assert!(!ev.kind.is_known());
        assert_eq!(ev.wire_type(), "future_kind");
        assert_eq!(serde_json::to_string(&ev).unwrap(), json);
    }

    #[test]
    fn a_null_payload_survives_a_round_trip_and_reads_as_empty() {
        let json = r#"{"type":"future_kind","payload":null}"#;
        assert_eq!(serde_json::to_string(&decode(json)).unwrap(), json);
        let done = decode(r#"{"type":"done","payload":null}"#);
        assert!(done.kind.is_known());
    }

    #[test]
    fn malformed_known_payload_is_kept_as_unknown() {
        let json = r#"{"type":"tool_call","payload":{"id":5,"name":"x"}}"#;
        let ev = decode(json);
        assert!(matches!(&ev.kind, EventKind::Unknown(u) if u.event_type == "tool_call"));
        assert_eq!(serde_json::to_string(&ev).unwrap(), json);
    }

    #[test]
    fn missing_payload_decodes_payloadless_kinds() {
        assert_eq!(
            decode(r#"{"type":"done"}"#).kind,
            EventKind::Done(DoneEvent {})
        );
        assert!(!decode(r#"{"type":"content"}"#).kind.is_known());
    }

    #[test]
    fn empty_provenance_is_none() {
        let ev = decode(r#"{"type":"done","source":"","parent_id":"","payload":{}}"#);
        assert_eq!(ev.source, None);
        assert_eq!(ev.parent_id, None);
    }

    #[test]
    fn null_arrays_decode_as_empty() {
        let ev = decode(r#"{"type":"degraded","payload":{"units":null}}"#);
        assert_eq!(ev.kind, EventKind::Degraded(DegradedEvent::default()));
    }

    #[test]
    fn forwarding_shares_the_forwarders_strings() {
        let source: Arc<str> = "subagent:a".into();
        let parent: Arc<str> = "s-1".into();
        let ev = Event::new(DoneEvent {}).forwarded(&source, &parent);
        assert!(Arc::ptr_eq(ev.source.as_ref().unwrap(), &source));

        let outer: Arc<str> = "subagent:outer".into();
        let ev = ev.forwarded(&outer, &parent);
        assert_eq!(ev.source.as_deref(), Some("subagent:outer>subagent:a"));
    }

    #[test]
    fn error_event_keeps_typed_error_in_process() {
        let io = std::io::Error::other("disk full");
        let ev = ErrorEvent::new(io);
        assert_eq!(ev.message, "disk full");
        let err = ev.error.as_deref().unwrap();
        assert!(err.downcast_ref::<std::io::Error>().is_some());
    }

    #[test]
    fn error_event_message_carries_the_chain() {
        #[derive(Debug, thiserror::Error)]
        #[error("agent: save history")]
        struct Outer(#[source] std::io::Error);
        #[derive(Debug, thiserror::Error)]
        #[error("write failed: {0}")]
        struct Prints(#[source] std::io::Error);

        let ev = ErrorEvent::new(Outer(std::io::Error::other("disk full")));
        assert_eq!(ev.message, "agent: save history: disk full");
        let ev = ErrorEvent::new(Prints(std::io::Error::other("disk full")));
        assert_eq!(ev.message, "write failed: disk full");
    }

    #[test]
    fn degraded_error_lists_tools() {
        let ev = DegradedEvent {
            units: vec![
                ToolDegradation {
                    tool: "a".into(),
                    ..ToolDegradation::default()
                },
                ToolDegradation {
                    tool: "b".into(),
                    ..ToolDegradation::default()
                },
            ],
        };
        assert_eq!(
            ev.to_error().to_string(),
            "core: turn completed with degraded state from a, b"
        );
    }
}
