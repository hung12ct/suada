//! Conversation messages, the unit of session history.
//!
//! The JSON form matches the Go reference's `history.Message`, so history
//! written by either implementation is readable by the other.

use std::fmt;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::wire;

/// Who authored a [`Message`].
///
/// Exhaustive on purpose: the four roles are the protocol every provider
/// speaks, so a `match` on them should not need a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Instructions, and compaction records (see [`Message::compaction`]).
    System,
    /// The human, or the program driving the agent.
    User,
    /// The model.
    Assistant,
    /// A tool result answering one assistant tool call.
    Tool,
}

impl Role {
    /// The wire name: `system`, `user`, `assistant` or `tool`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One message of a conversation.
///
/// Multimodal input goes in [`parts`](Self::parts). When `parts` is empty,
/// providers send [`content`](Self::content) as plain text. When it is not
/// empty, a provider that cannot render every part must fail the request
/// rather than fall back to `content`: a model that never saw the image
/// still produces a fluent answer, and nothing downstream can tell.
///
/// Build one with a role constructor, then set optional fields:
///
/// ```
/// use suada_core::Message;
///
/// let mut msg = Message::system("You are terse.");
/// msg.cache_hint = true;
/// assert_eq!(msg.role, suada_core::Role::System);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent flags of the stored JSON"
)]
pub struct Message {
    /// Author of the message.
    pub role: Role,
    /// Plain-text body. Always present on the wire, possibly empty.
    #[serde(default)]
    pub content: String,
    /// Multimodal parts; see the type-level docs for precedence.
    #[serde(
        default,
        deserialize_with = "wire::null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub parts: Vec<ContentPart>,
    /// For [`Role::Tool`]: the provider's ID of the call this answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// For [`Role::Assistant`]: the tools the model asked to run.
    #[serde(
        default,
        deserialize_with = "wire::null_as_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tool_calls: Vec<ToolCall>,
    /// For [`Role::Tool`]: the tool failed and `content` is its error.
    #[serde(default, skip_serializing_if = "wire::is_false")]
    pub is_error: bool,
    /// For [`Role::Tool`]: the result was already rendered inline in the
    /// live stream (generated images, video). Render layers that hide tool
    /// rows on reload should fold it into the preceding assistant message.
    #[serde(default, skip_serializing_if = "wire::is_false")]
    pub is_inline_result: bool,
    /// For [`Role::Tool`]: the agent-generated per-dispatch ID that live
    /// tool events carried, so a reloaded session can be joined back to
    /// them. Unlike `tool_call_id`, it is unique even when a provider reuses
    /// IDs across parallel calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<String>,
    /// For [`Role::Tool`]: a person gave this result in the tool's place.
    #[serde(default, skip_serializing_if = "wire::is_false")]
    pub answered: bool,
    /// Ask providers with a prompt-cache API to place a cache breakpoint
    /// after this message. Providers without one ignore it.
    #[serde(default, skip_serializing_if = "wire::is_false")]
    pub cache_hint: bool,
    /// Set on a compaction record: a system message whose `content`
    /// summarizes every message before it. Those messages stay in history;
    /// the loop leaves them out of the requests it builds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<Compaction>,
    /// For [`Role::Assistant`]: what the provider that wrote this reply
    /// needs back to continue from it, such as Anthropic's signed thinking
    /// blocks. Keep it with the message and send the message back
    /// unchanged; other providers ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_state: Option<ProviderState>,
}

impl Message {
    /// A message with `role` and `content` and every other field empty.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            parts: Vec::new(),
            tool_call_id: None,
            tool_calls: Vec::new(),
            is_error: false,
            is_inline_result: false,
            correlation_id: None,
            answered: false,
            cache_hint: false,
            compaction: None,
            provider_state: None,
        }
    }

    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// A user message carrying multimodal parts.
    pub fn user_parts(parts: impl Into<Vec<ContentPart>>) -> Self {
        let mut msg = Self::new(Role::User, String::new());
        msg.parts = parts.into();
        msg
    }

    /// A plain-text assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    /// An assistant message requesting tool calls, with optional text.
    pub fn assistant_tool_calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        let mut msg = Self::new(Role::Assistant, content);
        msg.tool_calls = calls;
        msg
    }

    /// Attaches the provider state a reply came with
    /// ([`LlmResult::provider_state`](crate::LlmResult::provider_state)).
    #[must_use]
    pub fn with_provider_state(mut self, state: Option<ProviderState>) -> Self {
        self.provider_state = state;
        self
    }

    /// A tool result answering the call with ID `tool_call_id`.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        let mut msg = Self::new(Role::Tool, content);
        msg.tool_call_id = Some(tool_call_id.into());
        msg
    }

    /// A failed tool result: `content` is the error shown to the model.
    pub fn tool_error(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        let mut msg = Self::tool_result(tool_call_id, content);
        msg.is_error = true;
        msg
    }

    /// Whether this is a compaction record.
    pub const fn is_compaction(&self) -> bool {
        self.compaction.is_some()
    }
}

/// Payload of a compaction record (see [`Message::compaction`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Compaction {
    /// How many messages this record folded into the summary on top of the
    /// previous record's. Informational.
    pub summarized: usize,
}

impl Compaction {
    /// A record that folded `summarized` messages.
    pub const fn new(summarized: usize) -> Self {
        Self { summarized }
    }
}

/// A typed chunk of a multimodal message.
///
/// Audio and video are deliberately absent: most providers reject them in a
/// message, and history is re-sent every turn, so long media would be billed
/// again on each one. Transcribe audio, analyze video with a tool.
///
/// A part of a type this version does not know (written by a newer one)
/// decodes as [`ContentPart::Unknown`] and encodes back unchanged, so one
/// new part type never makes a whole session unreadable. Providers refuse
/// to send it rather than drop it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentPart {
    /// A text fragment, useful interleaved with images.
    Text {
        /// The text.
        text: String,
    },
    /// An image.
    Image(ImagePart),
    /// A part of a type this version does not know, kept as stored.
    Unknown {
        /// Its `type` tag.
        part_type: String,
        /// The whole part, tag included.
        raw: serde_json::Value,
    },
}

/// The parts this version knows, as they sit on the wire.
#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum KnownPart<T: AsRef<str>, I> {
    Text {
        #[serde(default, skip_serializing_if = "is_empty_text")]
        text: T,
    },
    Image(I),
}

fn is_empty_text<T: AsRef<str>>(text: &T) -> bool {
    text.as_ref().is_empty()
}

impl Serialize for ContentPart {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text { text } => KnownPart::<&String, &ImagePart>::Text { text }.serialize(ser),
            Self::Image(image) => KnownPart::<&String, &ImagePart>::Image(image).serialize(ser),
            Self::Unknown { raw, .. } => raw.serialize(ser),
        }
    }
}

impl<'de> Deserialize<'de> for ContentPart {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let raw = serde_json::Value::deserialize(de)?;
        let part_type = match raw.get("type").and_then(serde_json::Value::as_str) {
            Some("text" | "image") => None,
            Some(other) => Some(other.to_owned()),
            None => return Err(D::Error::missing_field("type")),
        };
        if let Some(part_type) = part_type {
            return Ok(Self::Unknown { part_type, raw });
        }
        match KnownPart::<String, ImagePart>::deserialize(raw).map_err(D::Error::custom)? {
            KnownPart::Text { text } => Ok(Self::Text { text }),
            KnownPart::Image(image) => Ok(Self::Image(image)),
        }
    }
}

impl ContentPart {
    /// A text part.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// An image referenced by an `https://` URL or a `data:` URI. `mime` is
    /// a hint; providers that derive it from the URL ignore it.
    pub fn image_url(mime: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Image(ImagePart::new(mime, ImageSource::Url(url.into())))
    }

    /// An image from raw bytes. Providers base64-encode it or build a
    /// `data:` URI, whichever their API expects.
    pub fn image_bytes(mime: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::Image(ImagePart::new(mime, ImageSource::Data(data.into())))
    }
}

/// An image part: a MIME type and exactly one source.
///
/// Decoding accepts history that carries both `url` and `data`, as
/// gopheragent can write: the bytes win, and an empty field counts as
/// absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "ImageWire")]
#[non_exhaustive]
pub struct ImagePart {
    /// MIME type, e.g. `image/png`.
    #[serde(default)]
    pub mime: String,
    /// Where the image bytes come from.
    #[serde(flatten)]
    pub source: ImageSource,
}

impl ImagePart {
    /// An image part.
    pub fn new(mime: impl Into<String>, source: ImageSource) -> Self {
        Self {
            mime: mime.into(),
            source,
        }
    }

    /// The MIME type to send: [`mime`](Self::mime) when set, else the one
    /// the bytes start with (APIs reject an image whose declared type does
    /// not match its bytes), else `image/png`.
    pub fn media_type(&self) -> &str {
        match &self.source {
            _ if !self.mime.is_empty() => &self.mime,
            ImageSource::Data(bytes) => sniff_image(bytes),
            ImageSource::Url(_) => "image/png",
        }
    }
}

/// The image type `bytes` start with; PNG when unrecognized.
fn sniff_image(bytes: &[u8]) -> &'static str {
    match bytes {
        [0xFF, 0xD8, 0xFF, ..] => "image/jpeg",
        [b'G', b'I', b'F', b'8', ..] => "image/gif",
        [b'R', b'I', b'F', b'F', rest @ ..] if rest.get(4..8) == Some(b"WEBP") => "image/webp",
        _ => "image/png",
    }
}

/// An image part as stored: either source may be missing or empty.
#[derive(Deserialize)]
struct ImageWire {
    #[serde(default)]
    mime: String,
    #[serde(default)]
    url: String,
    #[serde(default, with = "wire::base64_bytes::option")]
    data: Option<Bytes>,
}

impl TryFrom<ImageWire> for ImagePart {
    type Error = &'static str;

    fn try_from(wire: ImageWire) -> Result<Self, Self::Error> {
        let source = match (wire.data, wire.url) {
            (Some(data), _) if !data.is_empty() => ImageSource::Data(data),
            (_, url) if !url.is_empty() => ImageSource::Url(url),
            _ => return Err("image part has neither url nor data"),
        };
        Ok(Self::new(wire.mime, source))
    }
}

/// Where an [`ImagePart`]'s bytes come from.
///
/// An enum rather than two optional fields, so a part holds exactly one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ImageSource {
    /// An `https://`, `http://` or `data:` URI.
    Url(String),
    /// Raw bytes, base64 on the wire. [`Bytes`] keeps clones of history
    /// cheap.
    Data(#[serde(with = "wire::base64_bytes")] Bytes),
}

/// Opaque state a provider attaches to its reply and needs back, byte for
/// byte, when the conversation continues: Anthropic's signed thinking
/// blocks, for one. Only the provider named in it reads it.
///
/// Base64 on the wire, like [`ToolCall::provider_meta`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProviderState {
    /// The adapter that wrote it (`"anthropic"`).
    pub provider: String,
    /// The adapter's own encoding.
    #[serde(with = "wire::base64_bytes")]
    pub data: Bytes,
}

impl ProviderState {
    /// State written by `provider`.
    pub fn new(provider: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self {
            provider: provider.into(),
            data: data.into(),
        }
    }
}

impl fmt::Debug for ProviderState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the data runs to kilobytes of signatures.
        f.debug_struct("ProviderState")
            .field("provider", &self.provider)
            .field("len", &self.data.len())
            .finish()
    }
}

/// A tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCall {
    /// Provider-assigned call ID; the matching tool result echoes it.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Arguments as the model produced them: a JSON document in a string.
    ///
    /// Kept as text rather than parsed JSON because the model can emit
    /// invalid JSON, and that text has to survive to be shown back to it.
    pub arguments: String,
    /// Opaque provider state that must be sent back byte for byte when this
    /// call is replayed (Gemini's thought signature, for one).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "wire::base64_bytes::option"
    )]
    pub provider_meta: Option<Bytes>,
    /// What a deferred approval of this call is answered with, set by an
    /// agent that defers them. Never reused, unlike [`id`](Self::id), which
    /// some providers repeat in later turns; never sent to the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_id: Option<String>,
}

impl ToolCall {
    /// A call with no provider metadata.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
            provider_meta: None,
            approval_id: None,
        }
    }

    /// Attaches opaque provider metadata.
    #[must_use]
    pub fn with_provider_meta(mut self, meta: impl Into<Bytes>) -> Self {
        self.provider_meta = Some(meta.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_part_with_neither_source_is_rejected() {
        let err = serde_json::from_str::<ContentPart>(r#"{"type":"image","mime":"image/png"}"#);
        assert!(err.is_err());
    }

    #[test]
    fn an_unknown_part_type_is_kept_and_encodes_back_unchanged() {
        let json = r#"{"type":"audio","mime":"audio/wav","data":"AAAA"}"#;
        let part: ContentPart = serde_json::from_str(json).unwrap();
        assert!(matches!(&part, ContentPart::Unknown { part_type, .. } if part_type == "audio"));
        let back: serde_json::Value = serde_json::to_value(&part).unwrap();
        assert_eq!(
            back,
            serde_json::from_str::<serde_json::Value>(json).unwrap()
        );
        assert!(serde_json::from_str::<ContentPart>(r#"{"mime":"x"}"#).is_err());
    }

    #[test]
    fn an_image_with_both_sources_keeps_the_bytes() {
        let both = r#"{"type":"image","mime":"image/png","url":"https://x","data":"AAAA"}"#;
        let part: ContentPart = serde_json::from_str(both).unwrap();
        assert_eq!(part, ContentPart::image_bytes("image/png", vec![0u8, 0, 0]));
        let empty_url = r#"{"type":"image","mime":"image/png","url":"","data":"AAAA"}"#;
        let part: ContentPart = serde_json::from_str(empty_url).unwrap();
        assert_eq!(part, ContentPart::image_bytes("image/png", vec![0u8, 0, 0]));
        let url_only = r#"{"type":"image","url":"https://x"}"#;
        let part: ContentPart = serde_json::from_str(url_only).unwrap();
        assert_eq!(part, ContentPart::image_url("", "https://x"));
    }

    #[test]
    fn constructors_set_role_specific_fields() {
        let msg = Message::tool_error("call_1", "timeout");
        assert_eq!(msg.role, Role::Tool);
        assert_eq!(msg.tool_call_id.as_deref(), Some("call_1"));
        assert!(msg.is_error);

        let json = serde_json::to_string(&Message::user("hi")).unwrap();
        assert_eq!(json, r#"{"role":"user","content":"hi"}"#);
    }

    #[test]
    fn provider_state_round_trips_as_base64() {
        let msg = Message::assistant("hi")
            .with_provider_state(Some(ProviderState::new("anthropic", &b"[1]"[..])));
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(
            json["provider_state"],
            serde_json::json!({"provider": "anthropic", "data": "WzFd"})
        );
        assert_eq!(serde_json::from_value::<Message>(json).unwrap(), msg);
        let plain = serde_json::to_value(Message::assistant("hi")).unwrap();
        assert!(plain.get("provider_state").is_none());
        assert_eq!(
            format!("{:?}", msg.provider_state.unwrap()),
            r#"ProviderState { provider: "anthropic", len: 3 }"#
        );
    }

    #[test]
    fn image_bytes_encode_as_go_base64() {
        let part = ContentPart::image_bytes("image/png", &b"\x89PNG"[..]);
        let json = serde_json::to_string(&part).unwrap();
        assert_eq!(
            json,
            r#"{"type":"image","mime":"image/png","data":"iVBORw=="}"#
        );
        assert_eq!(serde_json::from_str::<ContentPart>(&json).unwrap(), part);
    }

    #[test]
    fn an_image_without_a_type_gets_the_one_its_bytes_start_with() {
        let sent = |mime: &str, bytes: &[u8]| {
            let data = ImageSource::Data(Bytes::copy_from_slice(bytes));
            ImagePart::new(mime, data).media_type().to_owned()
        };
        assert_eq!(sent("", &[0xFF, 0xD8, 0xFF, 0xE0]), "image/jpeg");
        assert_eq!(sent("", b"GIF89a"), "image/gif");
        assert_eq!(sent("", b"RIFF\0\0\0\0WEBPVP8 "), "image/webp");
        assert_eq!(sent("", b"\x89PNG"), "image/png");
        assert_eq!(sent("", b""), "image/png");
        assert_eq!(sent("image/avif", b"GIF89a"), "image/avif");
    }
}
