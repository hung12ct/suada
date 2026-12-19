//! Typed event payloads. Field names and omission rules match the Go
//! reference's `encoding/json` output.

use std::error::Error as StdError;
use std::fmt::{self, Write as _};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::usage::TokenUsage;
use crate::wire;

/// Assistant text shown to the user.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentEvent {
    /// Text delta.
    pub text: String,
}

/// Internal reasoning or loop narration; hidden unless the consumer asks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThoughtEvent {
    /// Narration text.
    pub message: String,
}

/// The agent is about to run a tool.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallEvent {
    /// Agent-generated correlation ID, unique per dispatch. Tool results,
    /// progress events and the persisted tool message carry the same ID.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Arguments JSON as the model produced it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub args: String,
    /// A speculative execution's result was reused instead of running the
    /// tool again.
    #[serde(default, skip_serializing_if = "wire::is_false")]
    pub reused: bool,
}

/// A running tool's status update. Lossy: consumers may drop these.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolProgressEvent {
    /// Tool name.
    pub name: String,
    /// Correlation ID of the dispatch, as in [`ToolCallEvent::id`].
    pub tool_call_id: String,
    /// Status text.
    pub message: String,
}

/// A tool call needs human approval before it runs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionRequiredEvent {
    /// The tool call's ID; the key to answer a deferred approval with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Tool name.
    pub tool: String,
    /// Arguments JSON.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub args: String,
}

/// Token usage of the most recent LLM call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageEvent {
    /// The call's usage.
    pub usage: TokenUsage,
}

/// A terminal failure of the current turn.
///
/// Only `message` crosses the wire, so it carries the whole error chain.
/// `error` keeps the typed error for in-process consumers (downcast it to
/// classify); it is `None` on an event decoded from JSON.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ErrorEvent {
    /// Display text of the error.
    pub message: String,
    /// The error itself, when the event was produced in this process.
    #[serde(skip)]
    pub error: Option<Arc<dyn StdError + Send + Sync>>,
}

impl ErrorEvent {
    /// An event carrying `error`. The message is the error's display text
    /// followed by each source's, joined by `": "`, the way Go's wrapped
    /// errors read: a consumer across the wire cannot walk the chain. A
    /// cause whose text the message already ends with is not repeated, for
    /// errors that print their source themselves.
    pub fn new(error: impl StdError + Send + Sync + 'static) -> Self {
        Self {
            message: Self::message_for(&error),
            error: Some(Arc::new(error)),
        }
    }

    /// The message an event for `error` carries (see [`new`](Self::new)),
    /// for text that quotes an error the same way without emitting one.
    pub fn message_for(error: &(dyn StdError + 'static)) -> String {
        let mut message = error.to_string();
        let mut cause_text = String::new();
        let mut source = error.source();
        while let Some(cause) = source {
            cause_text.clear();
            // Writing to a `String` cannot fail.
            let _ = write!(cause_text, "{cause}");
            if !message.ends_with(cause_text.as_str()) {
                message.push_str(": ");
                message.push_str(&cause_text);
            }
            source = cause.source();
        }
        message
    }

    /// An event with display text only.
    pub fn from_message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            error: None,
        }
    }
}

/// Compares `message` only: the typed error has no equality.
impl PartialEq for ErrorEvent {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
    }
}

/// End of the stream after a final answer.
///
/// A braced empty struct, so it encodes as `{}` like Go's `DoneEvent{}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoneEvent {}

/// A self-critique round's adopted answer. The last one seen is canonical.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReflectedEvent {
    /// The answer text.
    pub text: String,
    /// Which round produced it, from 1.
    pub round: u32,
    /// The round's score when a scorer is configured. Zero is a real score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// The model finished streaming a tool call. Emitted once per call as soon
/// as the provider yields it (mid-response for providers that stream calls),
/// before the call runs; an agent with speculative tools may start it now.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallReadyEvent {
    /// Provider call ID.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Arguments JSON.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub args: String,
}

/// The session's whole task list; consumers re-render it on every event.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskListEvent {
    /// Every task, in display order.
    #[serde(default, deserialize_with = "wire::null_as_default")]
    pub tasks: Vec<TaskListItem>,
}

/// One entry of a [`TaskListEvent`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskListItem {
    /// Task ID.
    pub id: String,
    /// Short title.
    pub title: String,
    /// Progress state.
    pub status: TaskListStatus,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// Progress state of a [`TaskListItem`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TaskListStatus {
    /// Not started.
    #[default]
    Pending,
    /// Being worked on.
    InProgress,
    /// Done.
    Completed,
}

/// The loop hit its iteration cap without a final answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaxItersReachedEvent {
    /// The configured cap.
    pub limit: u32,
}

/// First event of a stream that started a never-seen session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCreatedEvent {
    /// The new session's key.
    pub session_key: String,
}

/// A configured cap fired.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LimitExhaustedEvent {
    /// Which cap.
    pub kind: LimitKind,
    /// The configured ceiling.
    pub limit: u64,
    /// The count when it tripped; zero when the source does not report it.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub used: u64,
    /// Optional sub-classification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<LimitReason>,
}

impl LimitExhaustedEvent {
    /// A cap of `kind` with ceiling `limit` tripped at `used`.
    pub const fn new(kind: LimitKind, limit: u64, used: u64) -> Self {
        Self {
            kind,
            limit,
            used,
            reason: None,
        }
    }

    /// Adds a sub-classification.
    #[must_use]
    pub fn with_reason(mut self, reason: LimitReason) -> Self {
        self.reason = Some(reason);
        self
    }
}

/// Which cap a [`LimitExhaustedEvent`] reports. Open-ended: custom
/// providers may report their own kinds, which decode as [`Self::Other`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LimitKind {
    /// The loop's iteration cap.
    MaxIters,
    /// The cumulative tool-call cap of one run.
    MaxToolCallsPerSession,
    /// The provider cut the response at its output-token cap.
    ProviderMaxTokens,
    /// A kind this version does not know.
    #[serde(untagged)]
    Other(String),
}

/// Sub-classification of a [`LimitExhaustedEvent`]. Open-ended like
/// [`LimitKind`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LimitReason {
    /// The cut landed inside a tool call's arguments. Retry with a larger
    /// output cap rather than treating the response as complete.
    IncompleteToolUse,
    /// A reason this version does not know.
    #[serde(untagged)]
    Other(String),
}

/// A human denied a tool call.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitlDeniedEvent {
    /// Tool name.
    pub tool: String,
    /// Arguments JSON.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub args: String,
}

/// An approval prompt expired before the human answered.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitlTimedOutEvent {
    /// Tool name.
    pub tool: String,
    /// Arguments JSON.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub args: String,
    /// The configured timeout; integer nanoseconds on the wire.
    #[serde(with = "wire::duration_nanos")]
    pub timeout: Duration,
}

/// A regenerate replay started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegeneratedEvent {
    /// Index of the superseded assistant message: the last one after the
    /// replayed user message, if the turn had one. `-1` on the wire when
    /// absent.
    #[serde(with = "wire::index_or_minus_one")]
    pub previous_assistant_index: Option<usize>,
    /// Length of the history prefix that survived the rewind.
    pub truncated_at: usize,
}

/// A continue resume started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuedEvent {
    /// Index of the last persisted message when the resume began.
    pub continued_from_index: usize,
}

/// Memory notes were loaded for a run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryLoadedEvent {
    /// Resolved memory scope; empty when memory was skipped fail-closed.
    pub scope: String,
    /// Notes injected.
    pub note_count: usize,
    /// Estimated token cost of the injected block.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub estimated_tokens: u64,
}

/// A memory consolidation finished, successfully or not.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryConsolidatedEvent {
    /// Memory scope.
    pub scope: String,
    /// Notes before.
    pub before: usize,
    /// Notes after.
    pub after: usize,
    /// Failure text, if it failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Older turns were condensed into a summary, or the attempt failed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CompactedEvent {
    /// Stored index of the new compaction record; zero on failure.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub index: usize,
    /// Messages the summarizer read.
    pub summarized: usize,
    /// Older messages left out to bound the summarizer's input.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub omitted: usize,
    /// Summary length in Unicode scalar values.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub summary_runes: usize,
    /// The summarizer call's own usage.
    pub usage: TokenUsage,
    /// Failure text; no record was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Rolled-up usage and cost of a run's model calls, emitted just before
/// its last event (`done` or the error), whatever ended it, when a price
/// was set or a provider billed something.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunCostEvent {
    /// Model the calls were priced as, when a price was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Summed usage; `usage.cost_usd` is the provider-billed share.
    pub usage: TokenUsage,
    /// Total cost: provider-billed calls plus table estimates for the rest.
    pub usd: f64,
}

/// What context pruning rewrote on the way into one LLM call. Emitted only
/// when something changed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextTraceEvent {
    /// Which pruning path ran.
    pub policy: ContextPolicy,
    /// Loop iteration the prune fed, from 0.
    pub iteration: u32,
    /// Rewritten messages, grouped by pass.
    #[serde(default, deserialize_with = "wire::null_as_default")]
    pub changes: Vec<ContextRef>,
    /// Whole-conversation estimate before pruning (4 chars per token).
    pub est_tokens_before: u64,
    /// Whole-conversation estimate after pruning.
    pub est_tokens_after: u64,
    /// History-window cut: the request left out stored messages
    /// `[window_start - window_dropped, window_start)`.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub window_start: usize,
    /// Messages the history window dropped.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub window_dropped: usize,
    /// Stored index of the compaction record the request carried; zero for
    /// none.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub summary_index: usize,
}

/// Which pruning path produced a [`ContextTraceEvent`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum ContextPolicy {
    /// No token budget configured; depth pruning only.
    #[default]
    Default,
    /// The estimate crossed the warn ratio; tool arguments were truncated.
    BudgetWarn,
    /// The estimate exceeded the budget; aggressive pruning ran.
    BudgetEmergency,
}

/// One message the pruner rewrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ContextRef {
    /// Position in stored history.
    pub index: usize,
    /// The message's role, as its wire name.
    pub role: String,
    /// Provider tool-call ID, for tool messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Agent correlation ID, for tool messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<String>,
    /// Why it was rewritten.
    pub reason: ContextChangeReason,
    /// Content estimate before.
    pub est_tokens_before: u64,
    /// Content estimate after.
    pub est_tokens_after: u64,
}

impl ContextRef {
    /// A rewrite of the message at stored `index`. Tool messages also set
    /// `tool_call_id` and `correlation_id`.
    pub fn new(
        index: usize,
        role: impl Into<String>,
        reason: ContextChangeReason,
        est_tokens_before: u64,
        est_tokens_after: u64,
    ) -> Self {
        Self {
            index,
            role: role.into(),
            tool_call_id: None,
            correlation_id: None,
            reason,
            est_tokens_before,
            est_tokens_after,
        }
    }
}

/// Why the pruner rewrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum ContextChangeReason {
    /// The middle of a long message was cut; head and tail survive.
    SoftTrim,
    /// The whole payload was replaced by a notice. The only lossy reason.
    OutlierDiscarded,
    /// A tool result was clipped under budget pressure.
    ArgsTruncated,
}

/// The turn finished with some tool's derived bookkeeping left
/// inconsistent. Precedes the terminal event; never replaces it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DegradedEvent {
    /// Every degradation of the run, in the order raised.
    #[serde(default, deserialize_with = "wire::null_as_default")]
    pub units: Vec<ToolDegradation>,
}

impl DegradedEvent {
    /// The same information as an error, for consumers that classify turns
    /// by error type.
    pub fn to_error(&self) -> DegradedError {
        DegradedError {
            units: self.units.clone(),
        }
    }
}

/// One tool call that half-succeeded.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDegradation {
    /// Tool that raised it.
    pub tool: String,
    /// What went wrong.
    pub reason: String,
    /// Artifacts that did land.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<String>,
    /// Derived state that is now unreliable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreliable: Vec<String>,
}

/// Error form of a [`DegradedEvent`]. Never returned from a run: the
/// answer is real, and an error would invite a retry that duplicates it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("core: turn completed with degraded state from {}", ToolNames(.units))]
#[non_exhaustive]
pub struct DegradedError {
    /// The degradations.
    pub units: Vec<ToolDegradation>,
}

/// Displays the tool names of `units`, comma-separated.
struct ToolNames<'a>(&'a [ToolDegradation]);

impl fmt::Display for ToolNames<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, u) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            f.write_str(&u.tool)?;
        }
        Ok(())
    }
}

/// An event whose type this version does not know, or whose payload did not
/// decode as its type's shape. Kept verbatim, so it re-encodes unchanged.
#[derive(Debug, Clone, Default)]
pub struct UnknownEvent {
    /// The wire `type` tag.
    pub event_type: String,
    /// The raw `payload`, if there was one.
    pub payload: Option<Box<RawValue>>,
}

impl PartialEq for UnknownEvent {
    fn eq(&self, other: &Self) -> bool {
        self.event_type == other.event_type
            && self.payload.as_ref().map(|r| r.get()) == other.payload.as_ref().map(|r| r.get())
    }
}
