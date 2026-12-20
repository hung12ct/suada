//! Builds a `generateContent` request body from a [`GenerateRequest`].

use std::borrow::Cow;
use std::fmt;

use base64::display::Base64Display;
use base64::engine::general_purpose::STANDARD;
use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use suada_core::{
    ContentPart, GenerateRequest, INTERRUPTED_TOOL_RESULT, ImagePart, ImageSource, LlmError,
    Message, Role, ToolCall, ToolChoice,
};

use crate::config::{Settings, ThinkingConfig};
use crate::schema::{self, Json};
use crate::{PROVIDER, ids};

/// The signature Gemini takes in place of a lost one: it switches off the
/// check for that call. Sent on the first call of a turn stored without
/// one (another provider's turn, or one recorded before signatures were
/// kept); Gemini signs only the first call of a turn.
const SKIP_SIGNATURE: &[u8] = b"skip_thought_signature_validator";

/// The request body.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Body<'a> {
    contents: Vec<Content<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<Content<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Tools<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_config: Option<ToolConfig<'a>>,
    #[serde(skip_serializing_if = "GenerationConfig::is_empty")]
    generation_config: GenerationConfig<'a>,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

/// One turn.
#[derive(Serialize)]
pub(crate) struct Content<'a> {
    role: &'static str,
    parts: Vec<Part<'a>>,
}

/// One part of a turn.
pub(crate) enum Part<'a> {
    Text {
        text: Cow<'a, str>,
        signature: Option<&'a [u8]>,
    },
    Inline {
        mime: &'a str,
        data: Data<'a>,
    },
    File {
        uri: &'a str,
        mime: &'a str,
    },
    Call {
        id: Option<&'a str>,
        name: &'a str,
        args: Option<&'a RawValue>,
        signature: Option<&'a [u8]>,
    },
    Response {
        id: Option<&'a str>,
        name: &'a str,
        response: Response<'a>,
    },
}

/// Inline bytes, base64 on the wire.
pub(crate) enum Data<'a> {
    /// Encoded while writing the body, without a copy.
    Bytes(&'a [u8]),
    /// Already base64 (a `data:` URI's payload).
    Encoded(&'a str),
}

/// What a function returned: its JSON object as written, or its text
/// under `result`, or under `error` when it failed, which is the key Google
/// documents for a failure.
pub(crate) enum Response<'a> {
    Object(&'a RawValue),
    Text { key: &'static str, text: &'a str },
}

impl Serialize for Part<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(None)?;
        let signature = match self {
            Self::Text { text, signature } => {
                map.serialize_entry("text", text)?;
                *signature
            }
            Self::Inline { mime, data } => {
                map.serialize_entry("inlineData", &Blob { mime, data })?;
                None
            }
            Self::File { uri, mime } => {
                map.serialize_entry(
                    "fileData",
                    &FileData {
                        file_uri: uri,
                        mime_type: mime,
                    },
                )?;
                None
            }
            Self::Call {
                id,
                name,
                args,
                signature,
            } => {
                map.serialize_entry(
                    "functionCall",
                    &FunctionCall {
                        id: *id,
                        name,
                        args: *args,
                    },
                )?;
                *signature
            }
            Self::Response { id, name, response } => {
                let response = FunctionResponse {
                    id: *id,
                    name,
                    response,
                };
                map.serialize_entry("functionResponse", &response)?;
                None
            }
        };
        if let Some(signature) = signature {
            map.serialize_entry("thoughtSignature", &Base64(signature))?;
        }
        map.end()
    }
}

struct Base64<'a>(&'a [u8]);

impl Serialize for Base64<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        // Written into the JSON buffer as it is encoded: no copy of the
        // bytes.
        s.collect_str(&Base64Display::new(self.0, &STANDARD))
    }
}

impl Serialize for Data<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Bytes(bytes) => Base64(bytes).serialize(s),
            Self::Encoded(text) => s.serialize_str(text),
        }
    }
}

struct Blob<'a, 'b> {
    mime: &'b &'a str,
    data: &'b Data<'a>,
}

impl Serialize for Blob<'_, '_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(2))?;
        map.serialize_entry("mimeType", self.mime)?;
        map.serialize_entry("data", self.data)?;
        map.end()
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FileData<'a, 'b> {
    file_uri: &'b &'a str,
    mime_type: &'b &'a str,
}

#[derive(Serialize)]
struct FunctionCall<'a, 'b> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'b &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    args: Option<&'a RawValue>,
}

#[derive(Serialize)]
struct FunctionResponse<'a, 'b> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'b &'a str,
    response: &'b Response<'a>,
}

impl Serialize for Response<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Object(raw) => raw.serialize(s),
            Self::Text { key, text } => {
                let mut map = s.serialize_map(Some(1))?;
                map.serialize_entry(key, text)?;
                map.end()
            }
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Tools<'a> {
    function_declarations: Vec<Declaration<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Declaration<'a> {
    name: &'a str,
    description: &'a str,
    parameters_json_schema: Json,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolConfig<'a> {
    function_calling_config: FunctionCallingConfig<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FunctionCallingConfig<'a> {
    mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    allowed_function_names: Option<[&'a str; 1]>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_mime_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_json_schema: Option<Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<ThinkingConfig>,
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

impl GenerationConfig<'_> {
    fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.seed.is_none()
            && self.max_output_tokens.is_none()
            && self.response_mime_type.is_none()
            && self.thinking_config.is_none()
            && self.extra.is_empty()
    }
}

/// The body of a chat request.
///
/// # Errors
///
/// [`LlmError::UnrenderablePart`] or [`LlmError::InvalidRequest`] for a
/// conversation this API cannot take as given.
pub(crate) fn build<'a>(
    settings: &'a Settings,
    req: &'a GenerateRequest<'a>,
) -> Result<Body<'a>, LlmError> {
    let mut conv = Converter::new(req.messages.len());
    for msg in req.messages {
        conv.message(msg)?;
    }
    conv.flush_notes_if_answered();
    let structured = req.structured_output;
    let generation_config = GenerationConfig {
        temperature: settings.temperature,
        top_p: settings.top_p,
        seed: settings.seed,
        max_output_tokens: settings.max_output_tokens_for(req),
        response_mime_type: structured.map(|_| "application/json"),
        response_json_schema: structured.map(|so| schema::sanitize(&so.schema)),
        thinking_config: settings.thinking(req.thinking_budget),
        extra: &settings.extra_generation,
    };
    let (tools, tool_config) = tools(req);
    Ok(Body {
        contents: conv.contents,
        system_instruction: (!conv.system.is_empty()).then_some(Content {
            role: "user",
            parts: conv.system,
        }),
        tools,
        tool_config,
        generation_config,
        extra: &settings.extra_body,
    })
}

/// The declarations, and how the model may call them. With
/// [`ToolChoice::None`] the tools stay declared, so the cached prefix of
/// the conversation holds.
fn tools<'a>(req: &'a GenerateRequest<'a>) -> (Vec<Tools<'a>>, Option<ToolConfig<'a>>) {
    if req.tools.is_empty() {
        return (Vec::new(), None);
    }
    let declarations = req
        .tools
        .iter()
        .map(|t| Declaration {
            name: &t.name,
            description: &t.description,
            parameters_json_schema: schema::sanitize(&t.parameters),
        })
        .collect();
    let (mode, allowed) = match req.tool_choice {
        ToolChoice::None => ("NONE", None),
        ToolChoice::Required => ("ANY", None),
        ToolChoice::Tool(name) => ("ANY", Some([name])),
        _ => {
            return (
                vec![Tools {
                    function_declarations: declarations,
                }],
                None,
            );
        }
    };
    let config = ToolConfig {
        function_calling_config: FunctionCallingConfig {
            mode,
            allowed_function_names: allowed,
        },
    };
    (
        vec![Tools {
            function_declarations: declarations,
        }],
        Some(config),
    )
}

/// Folds messages into turns.
struct Converter<'a> {
    system: Vec<Part<'a>>,
    contents: Vec<Content<'a>>,
    /// Calls of the last model turn still waiting for their results.
    pending: Vec<&'a ToolCall>,
    /// Text waiting for the open calls' results (system messages inside
    /// the conversation, results of no open call): function responses
    /// must follow their call turn directly.
    notes: Vec<String>,
}

impl<'a> Converter<'a> {
    fn new(len: usize) -> Self {
        Self {
            system: Vec::new(),
            contents: Vec::with_capacity(len),
            pending: Vec::new(),
            notes: Vec::new(),
        }
    }

    fn message(&mut self, msg: &'a Message) -> Result<(), LlmError> {
        if !msg.parts.is_empty() && msg.role != Role::User {
            return Err(unrenderable(format!(
                "{} message carries {} media parts, which this API accepts only on user messages",
                msg.role,
                msg.parts.len()
            )));
        }
        match msg.role {
            // Once the conversation has started, a system message (a hint
            // the loop added) stays where it stands, as a note in a user
            // turn: moving it into the system instruction would change the
            // cached prefix of every request, and put it before the turns
            // it follows.
            Role::System if !self.contents.is_empty() => {
                if !msg.content.is_empty() {
                    self.notes
                        .push(format!("<system>\n{}\n</system>", msg.content));
                    self.flush_notes_if_answered();
                }
            }
            Role::System => {
                if !msg.content.is_empty() {
                    self.system.push(text(&msg.content));
                }
            }
            Role::User => {
                self.flush_dangling();
                let parts = if msg.parts.is_empty() {
                    non_empty(&msg.content).into_iter().collect()
                } else {
                    user_parts(&msg.content, &msg.parts)?
                };
                self.push("user", parts);
            }
            Role::Assistant => {
                self.flush_dangling();
                let parts = model_parts(msg)?;
                self.pending.extend(&msg.tool_calls);
                self.push("model", parts);
            }
            Role::Tool => self.tool_result(msg),
        }
        Ok(())
    }

    fn tool_result(&mut self, msg: &'a Message) {
        let id = msg.tool_call_id.as_deref().unwrap_or_default();
        let Some(i) = self.pending.iter().position(|c| c.id == id) else {
            // No open call has this ID (a second result for one call, or a
            // call no longer in the request): a response without its call
            // would fail the request, so the text reaches the model as a
            // note, after the round's responses.
            let note = Orphan {
                id,
                is_error: msg.is_error,
                content: &msg.content,
            };
            self.notes.push(note.to_string());
            self.flush_notes_if_answered();
            return;
        };
        let call = self.pending.remove(i);
        let part = response(call, &msg.content, msg.is_error);
        self.push_response(part);
        self.flush_notes_if_answered();
    }

    /// Answers every call of the last model turn that got no result before
    /// the conversation moved on: a call turn must be followed by its
    /// responses.
    fn flush_dangling(&mut self) {
        for call in std::mem::take(&mut self.pending) {
            self.push_response(response(call, INTERRUPTED_TOOL_RESULT, true));
        }
        self.flush_notes_if_answered();
    }

    fn flush_notes_if_answered(&mut self) {
        if !self.pending.is_empty() {
            return;
        }
        for note in std::mem::take(&mut self.notes) {
            self.push(
                "user",
                vec![Part::Text {
                    text: note.into(),
                    signature: None,
                }],
            );
        }
    }

    /// Appends a turn; parts of no content are dropped.
    fn push(&mut self, role: &'static str, parts: Vec<Part<'a>>) {
        if !parts.is_empty() {
            self.contents.push(Content { role, parts });
        }
    }

    /// Adds a function response to the turn of responses answering the
    /// last call turn, so a round of parallel calls is answered in one turn,
    /// as many parts as there were calls.
    fn push_response(&mut self, part: Part<'a>) {
        if let Some(last) = self.contents.last_mut()
            && last.role == "user"
            && last
                .parts
                .iter()
                .all(|p| matches!(p, Part::Response { .. }))
        {
            last.parts.push(part);
            return;
        }
        self.contents.push(Content {
            role: "user",
            parts: vec![part],
        });
    }
}

/// The text a tool result whose call is gone is sent as.
struct Orphan<'a> {
    id: &'a str,
    is_error: bool,
    content: &'a str,
}

impl fmt::Display for Orphan<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = if self.is_error { "error" } else { "result" };
        write!(
            f,
            "[Tool {what} for call {}, whose call is no longer in this conversation]\n{}",
            self.id, self.content
        )
    }
}

fn text(text: &str) -> Part<'_> {
    Part::Text {
        text: Cow::Borrowed(text),
        signature: None,
    }
}

fn non_empty(content: &str) -> Option<Part<'_>> {
    (!content.is_empty()).then(|| text(content))
}

/// A function's result. The ID goes back only when the model gave it:
/// Gemini pairs results with calls by name, and by ID when it set one.
fn response<'a>(call: &'a ToolCall, content: &'a str, is_error: bool) -> Part<'a> {
    let response = match serde_json::from_str::<&RawValue>(content) {
        Ok(raw) if !is_error && raw.get().starts_with('{') => Response::Object(raw),
        _ => Response::Text {
            key: if is_error { "error" } else { "result" },
            text: content,
        },
    };
    Part::Response {
        id: ids::model_given(&call.id, &call.name),
        name: &call.name,
        response,
    }
}

/// The parts of a reply: its text, then its calls with their signatures.
fn model_parts(msg: &Message) -> Result<Vec<Part<'_>>, LlmError> {
    let mut parts = Vec::with_capacity(msg.tool_calls.len() + 1);
    if !msg.content.is_empty() {
        // A reply without calls is signed on its text.
        let signature = msg
            .provider_state
            .as_ref()
            .filter(|s| s.provider == PROVIDER && msg.tool_calls.is_empty())
            .map(|s| &*s.data);
        parts.push(Part::Text {
            text: Cow::Borrowed(&msg.content),
            signature,
        });
    }
    for (i, call) in msg.tool_calls.iter().enumerate() {
        let signature = match call.provider_meta.as_deref() {
            Some(meta) if !meta.is_empty() => Some(meta),
            _ => (i == 0).then_some(SKIP_SIGNATURE),
        };
        parts.push(Part::Call {
            id: ids::model_given(&call.id, &call.name),
            name: &call.name,
            args: args(call)?,
            signature,
        });
    }
    Ok(parts)
}

/// A stored call's arguments: none for an empty string or object, else the
/// JSON object.
fn args(call: &ToolCall) -> Result<Option<&RawValue>, LlmError> {
    if call.arguments.trim().is_empty() {
        return Ok(None);
    }
    match serde_json::from_str::<&RawValue>(&call.arguments) {
        Ok(raw) if is_empty_object(raw.get()) => Ok(None),
        Ok(raw) if raw.get().starts_with('{') => Ok(Some(raw)),
        _ => Err(LlmError::InvalidRequest {
            provider: PROVIDER.into(),
            detail: format!(
                "arguments of stored call {} ({}) are not a JSON object",
                call.id, call.name
            ),
        }),
    }
}

fn is_empty_object(json: &str) -> bool {
    let mut inner = json.bytes().filter(|b| !b.is_ascii_whitespace());
    inner.next() == Some(b'{') && inner.next() == Some(b'}') && inner.next().is_none()
}

/// A user message's parts: its text first, then each part.
fn user_parts<'a>(caption: &'a str, parts: &'a [ContentPart]) -> Result<Vec<Part<'a>>, LlmError> {
    let mut out = Vec::with_capacity(parts.len() + 1);
    out.extend(non_empty(caption));
    for (i, part) in parts.iter().enumerate() {
        match part {
            ContentPart::Text { text: t } => out.extend(non_empty(t)),
            ContentPart::Image(image) => {
                out.push(image_part(image).ok_or_else(|| {
                    unrenderable(format!("part {i} is an image of no known source"))
                })?);
            }
            ContentPart::Unknown { part_type, .. } => {
                return Err(unrenderable(format!(
                    "part {i} has unsupported type {part_type:?}"
                )));
            }
            _ => {
                return Err(unrenderable(format!(
                    "part {i} has a type this adapter does not know"
                )));
            }
        }
    }
    if out.is_empty() {
        return Err(unrenderable(format!(
            "{} parts produced no content",
            parts.len()
        )));
    }
    Ok(out)
}

/// Bytes go inline; a URL goes by reference (Google Cloud Storage, a file
/// uploaded to the Files API, or plain HTTPS); a `data:` URI goes inline as
/// it is encoded, since no one can fetch it.
fn image_part(image: &ImagePart) -> Option<Part<'_>> {
    let mime = image.media_type();
    Some(match &image.source {
        ImageSource::Data(bytes) => Part::Inline {
            mime,
            data: Data::Bytes(bytes),
        },
        ImageSource::Url(url) => match parse_data_uri(url) {
            Some((uri_mime, data)) => Part::Inline {
                mime: if uri_mime.is_empty() { mime } else { uri_mime },
                data: Data::Encoded(data),
            },
            None => Part::File { uri: url, mime },
        },
        _ => return None,
    })
}

/// Splits a base64 `data:` URI into its MIME type and payload.
fn parse_data_uri(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime, data))
}

/// `err` naming `provider` (Vertex AI) instead of the Gemini API.
pub(crate) fn renamed(err: LlmError, provider: &'static str) -> LlmError {
    match err {
        LlmError::UnrenderablePart { detail, .. } => LlmError::UnrenderablePart {
            provider: provider.into(),
            detail,
        },
        LlmError::InvalidRequest { detail, .. } => LlmError::InvalidRequest {
            provider: provider.into(),
            detail,
        },
        other => other,
    }
}

fn unrenderable(detail: String) -> LlmError {
    LlmError::UnrenderablePart {
        provider: PROVIDER.into(),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use suada_core::{ProviderState, ToolSpec};

    use super::*;

    fn settings() -> Settings {
        Settings {
            model: "gemini-test".into(),
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            seed: None,
            thinking_level: None,
            thinking_style: crate::config::ThinkingStyle::Levels,
            extra_body: Map::new(),
            extra_generation: Map::new(),
        }
    }

    fn body(msgs: &[Message]) -> Value {
        let s = settings();
        let req = GenerateRequest::new(msgs);
        serde_json::to_value(build(&s, &req).unwrap()).unwrap()
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall::new(id, name, "{}")
    }

    fn tool(id: &str, content: &str) -> Message {
        let mut m = Message::new(Role::Tool, content);
        m.tool_call_id = Some(id.into());
        m
    }

    #[test]
    fn a_round_of_results_is_one_turn_and_notes_wait_for_it() {
        let mut asst = Message::assistant("");
        asst.tool_calls = vec![call("search", "search"), call("search#2", "search")];
        let msgs = [
            Message::user("q"),
            asst,
            tool("search", "a"),
            Message::system("hint"),
            tool("search#2", r#"{"n":1}"#),
        ];
        let got = body(&msgs);
        assert_eq!(
            got["contents"][2],
            json!({"role": "user", "parts": [
                {"functionResponse": {"name": "search", "response": {"result": "a"}}},
                {"functionResponse": {"name": "search", "response": {"n": 1}}},
            ]})
        );
        assert_eq!(
            got["contents"][3]["parts"][0]["text"],
            "<system>\nhint\n</system>"
        );
        assert!(got.get("systemInstruction").is_none());
    }

    #[test]
    fn a_result_of_no_open_call_waits_for_the_round() {
        let mut asst = Message::assistant("");
        asst.tool_calls = vec![call("a", "a"), call("b", "b")];
        let msgs = [
            Message::user("q"),
            asst,
            tool("a", "1"),
            tool("zzz", "stray"),
            tool("b", "2"),
        ];
        let got = body(&msgs);
        let responses = got["contents"][2]["parts"].as_array().unwrap();
        assert_eq!(responses.len(), 2, "{got}");
        let stray = got["contents"][3]["parts"][0]["text"].as_str().unwrap();
        assert!(stray.starts_with("[Tool result for call zzz,"), "{stray}");
        assert_eq!(got["contents"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn errors_name_the_backend_they_came_from() {
        let err = unrenderable("x".into());
        assert!(matches!(
            renamed(err, "vertex"),
            LlmError::UnrenderablePart { provider, .. } if provider == "vertex"
        ));
    }

    #[test]
    fn model_given_ids_go_back_and_failures_say_error() {
        let mut asst = Message::assistant("");
        asst.tool_calls = vec![call("fc-1", "clock").with_provider_meta(&b"sig"[..])];
        let mut failed = tool("fc-1", r#"{"code": 5}"#);
        failed.is_error = true;
        let got = body(&[Message::user("q"), asst, failed]);
        assert_eq!(
            got["contents"][1]["parts"][0],
            json!({"functionCall": {"id": "fc-1", "name": "clock"}, "thoughtSignature": "c2ln"})
        );
        assert_eq!(
            got["contents"][2]["parts"][0]["functionResponse"],
            json!({"id": "fc-1", "name": "clock", "response": {"error": r#"{"code": 5}"#}})
        );
    }

    #[test]
    fn unanswered_calls_are_closed_and_orphans_become_text() {
        let mut asst = Message::assistant("Looking.");
        asst.tool_calls = vec![call("a", "a"), call("b", "b")];
        let msgs = [
            Message::user("q"),
            asst,
            Message::user("never mind"),
            tool("zzz", "late"),
        ];
        let got = body(&msgs);
        let closed = &got["contents"][2]["parts"];
        assert_eq!(closed.as_array().unwrap().len(), 2);
        assert_eq!(
            closed[0]["functionResponse"]["response"]["error"],
            INTERRUPTED_TOOL_RESULT
        );
        // The first call of a turn stored without a signature gets the
        // placeholder; the second goes unsigned, as Gemini signs it.
        let calls = &got["contents"][1]["parts"];
        assert_eq!(
            calls[1]["thoughtSignature"],
            "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="
        );
        assert!(calls[2].get("thoughtSignature").is_none());
        assert_eq!(got["contents"][3]["parts"][0]["text"], "never mind");
        let orphan = got["contents"][4]["parts"][0]["text"].as_str().unwrap();
        assert!(orphan.starts_with("[Tool result for call zzz,"), "{orphan}");
    }

    #[test]
    fn a_signed_text_reply_is_replayed_with_its_signature() {
        let mut asst = Message::assistant("Hi.");
        asst.provider_state = Some(ProviderState::new(PROVIDER, &b"sig"[..]));
        let mut other = Message::assistant("Yo.");
        other.provider_state = Some(ProviderState::new("anthropic", &b"x"[..]));
        let got = body(&[Message::user("a"), asst, Message::user("b"), other]);
        assert_eq!(
            got["contents"][1]["parts"][0],
            json!({"text": "Hi.", "thoughtSignature": "c2ln"})
        );
        assert_eq!(got["contents"][3]["parts"][0], json!({"text": "Yo."}));
    }

    #[test]
    fn stored_arguments_must_be_an_object() {
        let mut asst = Message::assistant("");
        asst.tool_calls = vec![ToolCall::new("a", "a", "[1]")];
        let s = settings();
        let msgs = [Message::user("q"), asst];
        let err = build(&s, &GenerateRequest::new(&msgs)).err().unwrap();
        assert!(matches!(err, LlmError::InvalidRequest { .. }));
    }

    #[test]
    fn tool_choice_maps_to_a_calling_mode() {
        let s = settings();
        let msgs = [Message::user("q")];
        let tools = [ToolSpec::new(
            "lookup",
            "finds",
            RawValue::from_string(r#"{"type":"object"}"#.into()).unwrap(),
        )];
        let config = |choice| {
            let req = GenerateRequest::new(&msgs)
                .with_tools(&tools)
                .with_tool_choice(choice);
            serde_json::to_value(build(&s, &req).unwrap()).unwrap()["toolConfig"].clone()
        };
        assert_eq!(config(ToolChoice::Auto), Value::Null);
        assert_eq!(
            config(ToolChoice::None),
            json!({"functionCallingConfig": {"mode": "NONE"}})
        );
        assert_eq!(
            config(ToolChoice::Required),
            json!({"functionCallingConfig": {"mode": "ANY"}})
        );
        assert_eq!(
            config(ToolChoice::Tool("lookup")),
            json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["lookup"]}})
        );
    }

    #[test]
    fn data_uris_go_inline_and_unknown_parts_fail() {
        let image = ImagePart::new("", ImageSource::Url("data:image/gif;base64,R0lG".into()));
        let mut msg = Message::user("look");
        msg.parts = vec![ContentPart::Image(image)];
        let got = body(&[msg]);
        assert_eq!(
            got["contents"][0]["parts"][1],
            json!({"inlineData": {"mimeType": "image/gif", "data": "R0lG"}})
        );
        let mut odd = Message::user("");
        odd.parts = vec![ContentPart::Unknown {
            part_type: "audio".into(),
            raw: json!({"type": "audio"}),
        }];
        let s = settings();
        let msgs = [odd];
        assert!(matches!(
            build(&s, &GenerateRequest::new(&msgs)),
            Err(LlmError::UnrenderablePart { .. })
        ));
    }
}
