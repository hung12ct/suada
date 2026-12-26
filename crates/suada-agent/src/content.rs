//! What a run says, for its traces: [`ContentCapture`] turns requests,
//! replies and tool calls into the OpenTelemetry `GenAI` message JSON.

use std::borrow::Cow;
use std::num::NonZeroUsize;

use serde::Serialize;
use serde_json::value::RawValue;
use suada_core::{ContentPart, ImageSource, Message, Role, ToolCall};
use suada_tools::{ToolError, ToolOutput};
use tracing::Span;

/// How many fields of the largest size one request's messages may take up
/// together; the oldest are left out beyond it.
const FIELDS_PER_REQUEST: usize = 16;

const DEFAULT_MAX_BYTES: NonZeroUsize = NonZeroUsize::new(8 * 1024).unwrap();

/// Records what is said on a run's spans: system instructions, messages,
/// replies, tool arguments and results. Off unless set with
/// [`AgentBuilder::capture_content`](crate::AgentBuilder::capture_content),
/// since all of it can be personal data.
///
/// Each text is cut at [`max_bytes`](Self::with_max_bytes), and a
/// conversation at 16 times that, its newest messages kept. Media is
/// recorded by its type only. Nothing is built for a span that is not
/// recorded.
///
/// ```
/// use suada_agent::ContentCapture;
///
/// let capture = ContentCapture::new().with_max_bytes(2048.try_into()?);
/// assert_eq!(capture.max_bytes().get(), 2048);
/// # Ok::<(), std::num::TryFromIntError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentCapture {
    max_bytes: NonZeroUsize,
}

impl Default for ContentCapture {
    fn default() -> Self {
        Self::new()
    }
}

impl ContentCapture {
    /// The variable [`from_env`](Self::from_env) reads.
    pub const ENV: &str = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT";

    /// Records content, each text cut at 8 KiB.
    pub const fn new() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }

    /// Records content if `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`
    /// asks for it on spans: `true`, `span_only` or `span_and_event`, in any
    /// case.
    pub fn from_env() -> Option<Self> {
        Self::parse(&std::env::var(Self::ENV).ok()?)
    }

    fn parse(value: &str) -> Option<Self> {
        ["true", "span_only", "span_and_event"]
            .iter()
            .any(|on| value.trim().eq_ignore_ascii_case(on))
            .then(Self::new)
    }

    /// Cuts each recorded text at `max` bytes, at a character boundary. A
    /// note of how much was cut follows the text.
    #[must_use]
    pub const fn with_max_bytes(mut self, max: NonZeroUsize) -> Self {
        self.max_bytes = max;
        self
    }

    /// Where each recorded text is cut.
    pub const fn max_bytes(&self) -> NonZeroUsize {
        self.max_bytes
    }

    /// Records the conversation a request sends.
    pub(crate) fn request(self, span: &Span, messages: &[Message]) {
        let leading = messages
            .iter()
            .take_while(|m| m.role == Role::System)
            .count();
        let (system, rest) = messages.split_at(leading);
        if !system.is_empty() {
            let parts: Vec<Part<'_>> = system.iter().map(|m| self.text(&m.content)).collect();
            record_json(span, "gen_ai.system_instructions", &parts);
        }
        record_json(span, "gen_ai.input.messages", &self.newest(rest));
    }

    /// The newest of `messages` that fit the request's limit, in order; at
    /// least one.
    fn newest(self, messages: &[Message]) -> Vec<Said<'_>> {
        let mut left = self.max_bytes.get().saturating_mul(FIELDS_PER_REQUEST);
        let mut kept = Vec::new();
        for message in messages.iter().rev() {
            let said = self.message(message);
            let size: usize = said.parts.iter().map(Part::size).sum();
            if size > left && !kept.is_empty() {
                break;
            }
            left = left.saturating_sub(size);
            kept.push(said);
        }
        kept.reverse();
        kept
    }

    /// Records a reply, whole or cut short by an error.
    pub(crate) fn reply(self, span: &Span, content: &str, calls: &[ToolCall], failed: bool) {
        if content.is_empty() && calls.is_empty() {
            return;
        }
        let mut parts = Vec::with_capacity(calls.len() + 1);
        if !content.is_empty() {
            parts.push(self.text(content));
        }
        parts.extend(calls.iter().map(|c| self.call(c)));
        let finish_reason = match (failed, calls.is_empty()) {
            (true, _) => "error",
            (false, true) => "stop",
            (false, false) => "tool_call",
        };
        let reply = Said {
            role: Role::Assistant.as_str(),
            parts,
            finish_reason: Some(finish_reason),
        };
        record_json(span, "gen_ai.output.messages", &[reply]);
    }

    /// Records the arguments a tool is called with.
    pub(crate) fn arguments(self, span: &Span, args: &RawValue) {
        let args = truncate(args.get(), self.max_bytes.get());
        span.record("gen_ai.tool.call.arguments", &*args);
    }

    /// Records what a tool answered, its error included.
    pub(crate) fn result(self, span: &Span, outcome: &Result<ToolOutput, ToolError>) {
        let text = match outcome {
            Ok(output) => &output.text,
            Err(err) => err.message(),
        };
        let text = truncate(text, self.max_bytes.get());
        span.record("gen_ai.tool.call.result", &*text);
    }

    fn message(self, message: &Message) -> Said<'_> {
        let mut parts = Vec::new();
        if message.role == Role::Tool {
            parts.push(Part::ToolCallResponse {
                id: message.tool_call_id.as_deref(),
                response: truncate(&message.content, self.max_bytes.get()),
            });
        } else if !message.content.is_empty() {
            parts.push(self.text(&message.content));
        }
        parts.extend(message.parts.iter().map(|part| self.part(part)));
        parts.extend(message.tool_calls.iter().map(|c| self.call(c)));
        Said {
            role: message.role.as_str(),
            parts,
            finish_reason: None,
        }
    }

    fn part(self, part: &ContentPart) -> Part<'_> {
        match part {
            ContentPart::Text { text } => self.text(text),
            ContentPart::Image(image) => {
                let mime_type = image.media_type();
                match image.source {
                    ImageSource::Url(_) => Part::Uri {
                        modality: "image",
                        mime_type,
                    },
                    _ => Part::Blob {
                        modality: "image",
                        mime_type,
                    },
                }
            }
            _ => Part::Other,
        }
    }

    fn text(self, text: &str) -> Part<'_> {
        Part::Text {
            content: truncate(text, self.max_bytes.get()),
        }
    }

    fn call(self, call: &ToolCall) -> Part<'_> {
        let whole = (call.arguments.len() <= self.max_bytes.get())
            .then(|| serde_json::from_str(&call.arguments).ok())
            .flatten();
        Part::ToolCall {
            id: &call.id,
            name: &call.name,
            arguments: match whole {
                Some(json) => Arguments::Json(json),
                None => Arguments::Text(truncate(&call.arguments, self.max_bytes.get())),
            },
        }
    }
}

/// A message in the convention's shape.
#[derive(Serialize)]
struct Said<'a> {
    role: &'static str,
    parts: Vec<Part<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part<'a> {
    Text {
        content: Cow<'a, str>,
    },
    ToolCall {
        id: &'a str,
        name: &'a str,
        arguments: Arguments<'a>,
    },
    ToolCallResponse {
        id: Option<&'a str>,
        response: Cow<'a, str>,
    },
    Uri {
        modality: &'static str,
        mime_type: &'a str,
    },
    Blob {
        modality: &'static str,
        mime_type: &'a str,
    },
    Other,
}

impl Part<'_> {
    /// Bytes of content, without the JSON around it.
    fn size(&self) -> usize {
        match self {
            Self::Text { content } => content.len(),
            Self::ToolCallResponse { response, .. } => response.len(),
            Self::ToolCall { arguments, .. } => match arguments {
                Arguments::Json(json) => json.get().len(),
                Arguments::Text(text) => text.len(),
            },
            Self::Uri { .. } | Self::Blob { .. } | Self::Other => 0,
        }
    }
}

/// A call's arguments: the JSON itself, or as text when it was cut or is
/// not JSON.
#[derive(Serialize)]
#[serde(untagged)]
enum Arguments<'a> {
    Json(&'a RawValue),
    Text(Cow<'a, str>),
}

fn record_json(span: &Span, field: &'static str, value: &(impl Serialize + ?Sized)) {
    // Borrowed strings and checked JSON: this cannot fail, and a trace is
    // no reason to fail a run if it did.
    if let Ok(json) = serde_json::to_string(value) {
        span.record(field, json.as_str());
    }
}

/// The first `max` bytes of `text`, cut at a character boundary and
/// followed by how much is missing.
fn truncate(text: &str, max: usize) -> Cow<'_, str> {
    if text.len() <= max {
        return Cow::Borrowed(text);
    }
    let kept = text.get(..text.floor_char_boundary(max)).unwrap_or("");
    let cut = text.len() - kept.len();
    Cow::Owned(format!("{kept}…[truncated {cut} bytes]"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(value: &impl Serialize) -> String {
        serde_json::to_string(value).unwrap()
    }

    #[test]
    fn only_the_documented_values_turn_capture_on() {
        for on in ["true", "TRUE", " span_only ", "Span_And_Event"] {
            assert_eq!(ContentCapture::parse(on), Some(ContentCapture::new()));
        }
        for off in ["", "false", "event_only", "no_content", "1"] {
            assert_eq!(ContentCapture::parse(off), None, "{off:?}");
        }
    }

    #[test]
    fn messages_take_the_convention_s_shape() {
        let capture = ContentCapture::new();
        let messages = [
            Message::user_parts([
                ContentPart::text("look"),
                ContentPart::image_url("image/png", "https://host/x.png?sig=secret"),
                ContentPart::image_bytes("image/jpeg", vec![1, 2]),
            ]),
            Message::assistant_tool_calls(
                "",
                vec![
                    ToolCall::new("c1", "zoom", r#"{"x": 1}"#),
                    ToolCall::new("c2", "zoom", "{bad"),
                ],
            ),
            Message::tool_result("c1", "a cat"),
        ];
        assert_eq!(
            json(&capture.newest(&messages)),
            concat!(
                r#"[{"role":"user","parts":[{"type":"text","content":"look"},"#,
                r#"{"type":"uri","modality":"image","mime_type":"image/png"},"#,
                r#"{"type":"blob","modality":"image","mime_type":"image/jpeg"}]},"#,
                r#"{"role":"assistant","parts":["#,
                r#"{"type":"tool_call","id":"c1","name":"zoom","arguments":{"x": 1}},"#,
                r#"{"type":"tool_call","id":"c2","name":"zoom","arguments":"{bad"}]},"#,
                r#"{"role":"tool","parts":[{"type":"tool_call_response","id":"c1","response":"a cat"}]}]"#,
            )
        );
    }

    #[test]
    fn a_long_conversation_keeps_its_newest_messages() {
        let capture = ContentCapture::new().with_max_bytes(NonZeroUsize::new(4).unwrap());
        // 4 bytes each, 16 x 4 bytes in all: 16 messages fit.
        let messages: Vec<Message> = (0..20).map(|i| Message::user(format!("m{i:03}"))).collect();
        let kept = capture.newest(&messages);
        assert_eq!(kept.len(), 16);
        assert!(json(&kept[0]).contains("m004"));
    }

    #[test]
    fn text_is_cut_at_a_character_boundary() {
        assert_eq!(truncate("héllo", 2), "h…[truncated 5 bytes]");
        assert_eq!(truncate("héllo", 6), "héllo");
    }
}
