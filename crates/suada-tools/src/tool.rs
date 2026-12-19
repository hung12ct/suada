//! The [`Tool`] trait and the values that flow through a call.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use serde_json::value::RawValue;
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
    /// Results depend only on the arguments, so the loop may cache them.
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
/// label and description from the tool's name and model-facing
/// description, as Go's `DefaultDisplay` does; set
/// [`display`](ToolDescriptor::display) to `ToolDisplay::default()` to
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
    progress: Option<Arc<dyn ProgressSink>>,
}

impl ToolCx {
    /// Context for the dispatch `call_id`, with no progress sink.
    pub fn new(call_id: impl Into<Arc<str>>) -> Self {
        Self {
            call_id: call_id.into(),
            progress: None,
        }
    }

    /// Routes [`report_progress`](Self::report_progress) to `sink`.
    #[must_use]
    pub fn with_progress(mut self, sink: Arc<dyn ProgressSink>) -> Self {
        self.progress = Some(sink);
        self
    }

    /// Emits a status line for a long-running call. Lossy, and a no-op
    /// outside a loop.
    pub fn report_progress(&self, message: &str) {
        if let Some(sink) = &self.progress {
            sink.report(&self.call_id, message);
        }
    }
}

impl fmt::Debug for ToolCx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCx")
            .field("call_id", &self.call_id)
            .field("progress", &self.progress.is_some())
            .finish()
    }
}

/// Receives progress lines from running tools. Implementations must not
/// block: drop the message rather than wait.
pub trait ProgressSink: Send + Sync {
    /// One status line from the dispatch `call_id`.
    fn report(&self, call_id: &str, message: &str);
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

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

    #[test]
    fn progress_reaches_the_sink_with_the_call_id() {
        struct Collect(Mutex<Vec<String>>);
        impl ProgressSink for Collect {
            fn report(&self, call_id: &str, message: &str) {
                self.0.lock().unwrap().push(format!("{call_id}:{message}"));
            }
        }
        let sink = Arc::new(Collect(Mutex::new(Vec::new())));
        let cx = ToolCx::new("c1").with_progress(sink.clone());
        cx.report_progress("50%");
        ToolCx::new("c2").report_progress("dropped");
        assert_eq!(*sink.0.lock().unwrap(), ["c1:50%"]);
    }
}
