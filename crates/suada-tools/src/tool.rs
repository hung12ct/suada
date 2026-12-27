//! The [`Tool`] trait and the values that flow through a call.

use std::any::Any;
use std::fmt;
use std::future::poll_fn;
use std::sync::Arc;
use std::task::{Context, Poll};

use serde_json::value::RawValue;
use suada_core::event::{Event, ToolProgressEvent};
use suada_core::{BoxFuture, ContentPart, ToolSpec};

use crate::error::ToolError;
use crate::schema::ToolSchema;

/// Something the model can call.
///
/// Every capability flag lives on the [`ToolDescriptor`] value, so a
/// middleware wrapper keeps them all by forwarding one method. The
/// arguments arrive as already-validated JSON; [`FnTool`](crate::FnTool)
/// decodes them into a typed struct for you.
///
/// Dropping the returned future cancels the call.
pub trait Tool: Send + Sync {
    /// Static metadata: name, description, schema, flags.
    fn descriptor(&self) -> &ToolDescriptor;

    /// Runs the tool. `args` is the model's JSON arguments object.
    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>>;
}

impl<T: Tool + ?Sized> Tool for Arc<T> {
    fn descriptor(&self) -> &ToolDescriptor {
        (**self).descriptor()
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        (**self).call(args, cx)
    }
}

impl<T: Tool + ?Sized> Tool for Box<T> {
    fn descriptor(&self) -> &ToolDescriptor {
        (**self).descriptor()
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        (**self).call(args, cx)
    }
}

/// A tool's static metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent capability flags, each set on its own with a with_ setter"
)]
pub struct ToolDescriptor {
    /// Name the model calls it by. Unique within a registry.
    pub name: String,
    /// Model-facing description: what it does and when to use it.
    pub description: String,
    /// JSON Schema of the arguments object.
    pub parameters: ToolSchema,
    /// A human must approve each call before it runs, unless the agent's
    /// permission policy allows the call outright.
    pub requires_confirmation: bool,
    /// Results depend only on the arguments (not on the session or the
    /// user), so a [`ToolCache`](crate::ToolCache) may keep them.
    pub cacheable: bool,
    /// A call changes nothing outside the tool (a lookup, a search, a
    /// read), so it is safe to start before the model has finished its
    /// response, and to run again if that response is retried.
    pub read_only: bool,
    /// The text output is also streamed to the user as content (image and
    /// video tools whose result is markdown to render).
    pub inline: bool,
    /// UI-facing labels.
    pub display: ToolDisplay,
}

impl ToolDescriptor {
    /// A descriptor with every flag off and a display derived from `name`
    /// and `description`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: ToolSchema,
    ) -> Self {
        let name = name.into();
        let description = description.into();
        Self {
            display: ToolDisplay::new(name.clone(), description.clone()),
            name,
            description,
            parameters,
            requires_confirmation: false,
            cacheable: false,
            read_only: false,
            inline: false,
        }
    }

    /// Requires human approval per call.
    #[must_use]
    pub const fn with_confirmation(mut self, yes: bool) -> Self {
        self.requires_confirmation = yes;
        self
    }

    /// Marks results cacheable by arguments.
    #[must_use]
    pub const fn with_cacheable(mut self, yes: bool) -> Self {
        self.cacheable = yes;
        self
    }

    /// Marks calls free of side effects; see
    /// [`read_only`](Self::read_only).
    #[must_use]
    pub const fn with_read_only(mut self, yes: bool) -> Self {
        self.read_only = yes;
        self
    }

    /// Streams the text output inline.
    #[must_use]
    pub const fn with_inline(mut self, yes: bool) -> Self {
        self.inline = yes;
        self
    }

    /// Replaces the UI labels.
    #[must_use]
    pub fn with_display(mut self, display: ToolDisplay) -> Self {
        self.display = display;
        self
    }

    /// The provider-facing view.
    pub fn to_spec(&self) -> ToolSpec {
        ToolSpec::new(
            self.name.clone(),
            self.description.clone(),
            self.parameters.to_raw_box(),
        )
    }
}

/// UI-facing metadata for rendering tool calls. Empty fields mean "fall
/// back to whatever the client prefers". [`ToolDescriptor::new`] fills the
/// label and description from the tool's name and model-facing description;
/// set [`display`](ToolDescriptor::display) to `ToolDisplay::default()` to
/// leave them to the client.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolDisplay {
    /// Short label, e.g. "Looking up game".
    pub label: String,
    /// User-facing description; may differ from the model-facing one.
    pub description: String,
    /// Grouping key: "search", "io", "memory", …
    pub category: String,
    /// Key into the client's icon set, e.g. "magnifier".
    pub icon_hint: String,
}

impl ToolDisplay {
    /// A display with a label and description.
    pub fn new(label: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            description: description.into(),
            ..Self::default()
        }
    }
}

/// What a tool returns.
///
/// `text` is the only part the model sees. The rest goes to the loop and
/// its hooks. Build it with [`text`](Self::text) and the `with_*` setters,
/// or a struct literal ending in `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct ToolOutput {
    /// Model-facing result.
    pub text: String,
    /// Typed payload for result hooks, so they can read fields instead of
    /// parsing `text`. Read it with [`structured`](Self::structured).
    pub structured: Option<Arc<dyn Any + Send + Sync>>,
    /// Multimodal output for providers that accept it in tool results.
    pub parts: Vec<ContentPart>,
    /// Set when the call half-succeeded; see [`Degradation`].
    pub degraded: Option<Degradation>,
    /// The work asked about is still under way, and the same call is
    /// expected again: the loop does not count it as the model repeating
    /// itself. The run's other limits still apply.
    pub pending: bool,
}

impl ToolOutput {
    /// A text-only result.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// Attaches a typed payload.
    #[must_use]
    pub fn with_structured<T: Any + Send + Sync>(mut self, value: T) -> Self {
        self.structured = Some(Arc::new(value));
        self
    }

    /// Attaches multimodal parts.
    #[must_use]
    pub fn with_parts(mut self, parts: Vec<ContentPart>) -> Self {
        self.parts = parts;
        self
    }

    /// Marks the call as half-succeeded.
    #[must_use]
    pub fn with_degradation(mut self, degradation: Degradation) -> Self {
        self.degraded = Some(degradation);
        self
    }

    /// Marks the answer as not there yet; see [`pending`](Self::pending).
    #[must_use]
    pub const fn with_pending(mut self, yes: bool) -> Self {
        self.pending = yes;
        self
    }

    /// The typed payload, if one of type `T` is attached.
    pub fn structured<T: Any>(&self) -> Option<&T> {
        self.structured.as_deref()?.downcast_ref()
    }
}

impl From<String> for ToolOutput {
    fn from(text: String) -> Self {
        Self::text(text)
    }
}

impl From<&str> for ToolOutput {
    fn from(text: &str) -> Self {
        Self::text(text)
    }
}

/// A call whose durable work landed but whose derived bookkeeping did not
/// (the file was written, the index update failed). An error would invite
/// a retry that duplicates the work; a clean result would hide the gap.
/// The loop tells the model and reports it on a `DegradedEvent`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Degradation {
    /// One-line summary.
    pub reason: String,
    /// What landed and must not be redone.
    pub artifacts: Vec<String>,
    /// State a later run should treat as suspect and repair.
    pub unreliable: Vec<String>,
}

impl Degradation {
    /// A degradation with a reason and nothing listed yet.
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            ..Self::default()
        }
    }
}

/// Per-call context the loop hands a tool.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct ToolCx {
    /// Agent-generated correlation ID of this dispatch: unique even when a
    /// provider reuses call IDs. Live events and the persisted tool message
    /// carry the same ID.
    pub call_id: Arc<str>,
    /// The ID the model gave the call, by which verdicts and traces know it
    /// (a deferred approval has an ID of its own). A provider may give one
    /// twice; empty outside a loop.
    pub model_call_id: Arc<str>,
    /// The name the tool was called by.
    pub tool: Arc<str>,
    /// The session the user is on; empty outside a loop. In a sub-agent it
    /// is the session at the top of the chain, not the worker's own, so a
    /// tool that looks its user up by session works there too.
    pub session_key: Arc<str>,
    events: Option<Arc<dyn EventSink>>,
    host: Option<Arc<dyn Any + Send + Sync>>,
}

impl ToolCx {
    /// Context for the dispatch `call_id`, with nothing else set.
    pub fn new(call_id: impl Into<Arc<str>>) -> Self {
        Self {
            call_id: call_id.into(),
            ..Self::default()
        }
    }

    /// Sets the [`model_call_id`](Self::model_call_id).
    #[must_use]
    pub fn with_model_call_id(mut self, id: impl Into<Arc<str>>) -> Self {
        self.model_call_id = id.into();
        self
    }

    /// Names the tool being called, for its progress events.
    #[must_use]
    pub fn with_tool(mut self, tool: impl Into<Arc<str>>) -> Self {
        self.tool = tool.into();
        self
    }

    /// Sets the [`session_key`](Self::session_key).
    #[must_use]
    pub fn with_session(mut self, key: impl Into<Arc<str>>) -> Self {
        self.session_key = key.into();
        self
    }

    /// Routes [`report_progress`](Self::report_progress) and
    /// [`emit`](Self::emit) to `sink`.
    #[must_use]
    pub fn with_events(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.events = Some(sink);
        self
    }

    /// Attaches what the calling loop shares with tools that run agents
    /// themselves. Opaque here: each loop knows its own type.
    #[must_use]
    pub fn with_host(mut self, host: Arc<dyn Any + Send + Sync>) -> Self {
        self.host = Some(host);
        self
    }

    /// What the calling loop attached, if it is a `T`.
    pub fn host<T: Any>(&self) -> Option<&T> {
        self.host.as_deref()?.downcast_ref()
    }

    /// Where the call's events go, if anyone listens.
    pub fn events(&self) -> Option<&Arc<dyn EventSink>> {
        self.events.as_ref()
    }

    /// Emits a status line for a long-running call. Lossy, and a no-op
    /// outside a loop.
    pub fn report_progress(&self, message: &str) {
        if let Some(sink) = &self.events {
            let progress = ToolProgressEvent {
                name: (*self.tool).to_owned(),
                tool_call_id: (*self.call_id).to_owned(),
                message: message.to_owned(),
            };
            sink.offer(Event::new(progress));
        }
    }

    /// Puts `ev` on the run's stream: a UI update, or an event of work the
    /// tool runs itself. Waits until the consumer has taken it, so a slow
    /// one slows the tool down and no event is lost. A no-op outside a
    /// loop, or once the run has ended. Dropped before its first poll, it emits
    /// nothing; dropped later, the event is already on the stream (a tool
    /// that keeps dropping it gives up the waiting, and events pile up).
    ///
    /// The events of a [read-only](ToolDescriptor::read_only) call the loop
    /// started early are held, without waiting, until the call is announced.
    pub async fn emit(&self, ev: impl Into<Event>) {
        if let Some(ticket) = self.push(ev.into()) {
            self.taken(ticket).await;
        }
    }

    /// The first half of [`emit`](Self::emit): puts `ev` on the stream.
    pub(crate) fn push(&self, ev: Event) -> Option<u64> {
        self.events.as_ref()?.push(ev)
    }

    /// The second half: waits until the event under `ticket` is taken.
    pub(crate) async fn taken(&self, ticket: u64) {
        if let Some(sink) = &self.events {
            poll_fn(|cx| sink.poll_taken(ticket, cx)).await;
        }
    }
}

impl fmt::Debug for ToolCx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCx")
            .field("call_id", &self.call_id)
            .field("model_call_id", &self.model_call_id)
            .field("tool", &self.tool)
            .field("session_key", &self.session_key)
            .field("events", &self.events.is_some())
            .field("host", &self.host.is_some())
            .finish()
    }
}

/// Receives the events of running tools. No method may block.
pub trait EventSink: Send + Sync {
    /// Takes an event that may be dropped when the consumer lags: a
    /// progress line.
    fn offer(&self, ev: Event);

    /// Takes an event that must arrive. Returns the ticket to wait with
    /// ([`poll_taken`](Self::poll_taken)) before pushing another, or `None`
    /// when there is nothing to wait for.
    fn push(&self, ev: Event) -> Option<u64>;

    /// Ready once the consumer has taken the event pushed under `ticket`,
    /// or is gone.
    fn poll_taken(&self, ticket: u64, cx: &mut Context<'_>) -> Poll<()>;
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use suada_core::event::TaskListEvent;

    use super::*;

    #[test]
    fn structured_payload_downcasts_by_type() {
        #[derive(Debug, PartialEq)]
        struct Hit {
            url: &'static str,
        }
        let out = ToolOutput::text("1 hit").with_structured(Hit { url: "u" });
        assert_eq!(out.structured::<Hit>(), Some(&Hit { url: "u" }));
        assert!(out.structured::<String>().is_none());
    }

    /// Keeps every event, and counts as delivered at once.
    #[derive(Default)]
    struct Collect(Mutex<Vec<Event>>);

    impl EventSink for Collect {
        fn offer(&self, ev: Event) {
            self.push(ev);
        }

        fn push(&self, ev: Event) -> Option<u64> {
            self.0.lock().unwrap().push(ev);
            None
        }

        fn poll_taken(&self, _: u64, _: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }

    #[test]
    fn progress_names_the_tool_and_the_call() {
        let sink = Arc::new(Collect::default());
        let cx = ToolCx::new("c1").with_tool("t").with_events(sink.clone());
        cx.report_progress("50%");
        ToolCx::new("c2").report_progress("dropped");
        let want = ToolProgressEvent {
            name: "t".into(),
            tool_call_id: "c1".into(),
            message: "50%".into(),
        };
        assert_eq!(*sink.0.lock().unwrap(), [Event::new(want)]);
    }

    #[tokio::test]
    async fn emit_reaches_the_sink_and_is_a_no_op_without_one() {
        let sink = Arc::new(Collect::default());
        let cx = ToolCx::new("c1").with_events(sink.clone());
        cx.emit(TaskListEvent::default()).await;
        ToolCx::default().emit(TaskListEvent::default()).await;
        assert_eq!(sink.0.lock().unwrap().len(), 1);
    }

    #[test]
    fn the_host_value_is_read_by_type() {
        let cx = ToolCx::default().with_host(Arc::new(7_u32));
        assert_eq!(cx.host::<u32>(), Some(&7));
        assert!(cx.host::<String>().is_none());
    }
}
