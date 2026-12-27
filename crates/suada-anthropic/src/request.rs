//! The Messages API request body, built by borrowing from the
//! [`GenerateRequest`] so the only copies are the ones the wire forces
//! (image bytes are base64-encoded straight into the output buffer).

use std::borrow::Cow;
use std::fmt;

use base64::display::Base64Display;
use base64::engine::general_purpose::STANDARD;
use serde::ser::SerializeMap as _;
use serde::{Serialize, Serializer};
use serde_json::Value;
use serde_json::value::RawValue;
use suada_core::{
    ContentPart, GenerateRequest, INTERRUPTED_TOOL_RESULT, ImagePart, ImageSource, LlmError,
    Message, Role, ToolCall, ToolChoice,
};

use crate::PROVIDER;
use crate::binding::{Fingerprint, PrefixHasher};
use crate::config::{Effort, Settings, ThinkingDisplay};
use crate::schema::structured_schema;
use crate::state;

#[derive(Debug, Serialize)]
pub(crate) struct Body<'a> {
    model: &'a str,
    max_tokens: u32,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<Block<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<WireToolChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Thinking>,
    #[serde(skip_serializing_if = "OutputConfig::is_empty")]
    output_config: OutputConfig<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    stream: bool,
    /// The builder's extra fields, none of them one of the above.
    #[serde(flatten)]
    extra: &'a serde_json::Map<String, serde_json::Value>,
}

/// `tool_choice`; only a non-default choice is ever sent.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireToolChoice<'a> {
    None,
    Any,
    Tool { name: &'a str },
}

#[derive(Debug, Serialize)]
struct WireMessage<'a> {
    role: WireRole,
    content: Vec<Block<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum WireRole {
    User,
    Assistant,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block<'a> {
    Text {
        text: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    Image {
        source: ImageData<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: ToolInput<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    ToolResult {
        tool_use_id: &'a str,
        is_error: bool,
        #[serde(skip_serializing_if = "ResultText::is_empty")]
        content: ResultText<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    /// A system message after the conversation started, sent as text.
    #[serde(rename = "text")]
    Note {
        #[serde(serialize_with = "serialize_display")]
        text: SystemNote<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    /// A tool result with no open call to answer, sent as text.
    #[serde(rename = "text")]
    OrphanResult {
        #[serde(serialize_with = "serialize_display")]
        text: OrphanText<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    /// Replayed from [`ProviderState`](suada_core::ProviderState), byte for
    /// byte. The thinking text is empty when the model omitted it.
    Thinking {
        thinking: Cow<'a, str>,
        signature: Cow<'a, str>,
    },
    RedactedThinking {
        data: Cow<'a, str>,
    },
}

impl Block<'_> {
    /// The block's breakpoint slot; `None` for thinking blocks, which the
    /// API does not let a request mark.
    const fn cache_control(&mut self) -> Option<&mut Option<CacheControl>> {
        match self {
            Self::Text { cache_control, .. }
            | Self::Image { cache_control, .. }
            | Self::ToolUse { cache_control, .. }
            | Self::ToolResult { cache_control, .. }
            | Self::OrphanResult { cache_control, .. }
            | Self::Note { cache_control, .. } => Some(cache_control),
            Self::Thinking { .. } | Self::RedactedThinking { .. } => None,
        }
    }

    /// Whether the block carries a breakpoint.
    const fn is_marked(&self) -> bool {
        matches!(
            self,
            Self::Text {
                cache_control: Some(_),
                ..
            } | Self::Image {
                cache_control: Some(_),
                ..
            } | Self::ToolUse {
                cache_control: Some(_),
                ..
            } | Self::ToolResult {
                cache_control: Some(_),
                ..
            } | Self::OrphanResult {
                cache_control: Some(_),
                ..
            } | Self::Note {
                cache_control: Some(_),
                ..
            }
        )
    }

    /// Marks a cache breakpoint; `false` for thinking blocks, which the
    /// API does not let a request mark.
    fn set_cache_control(&mut self) -> bool {
        let Some(cache_control) = self.cache_control() else {
            return false;
        };
        *cache_control = Some(CacheControl::Ephemeral);
        true
    }
}

/// A tool call's arguments: the stored JSON object, or `{}` for calls
/// stored with empty arguments.
#[derive(Debug)]
enum ToolInput<'a> {
    Raw(&'a RawValue),
    Empty,
}

impl Serialize for ToolInput<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Raw(raw) => raw.serialize(s),
            Self::Empty => s.serialize_map(Some(0))?.end(),
        }
    }
}

/// A tool result's text, sent as the one-element text array the API
/// takes, or left out when empty (the API rejects empty text blocks).
#[derive(Debug, Clone, Copy)]
struct ResultText<'a>(&'a str);

impl ResultText<'_> {
    const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for ResultText<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(tag = "type", rename = "text")]
        struct Text<'a> {
            text: &'a str,
        }
        [Text { text: self.0 }].serialize(s)
    }
}

/// The text a system message inside the conversation is sent as.
#[derive(Debug)]
struct SystemNote<'a>(&'a str);

impl fmt::Display for SystemNote<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<system>\n{}\n</system>", self.0)
    }
}

/// The text an orphan tool result is sent as.
#[derive(Debug)]
struct OrphanText<'a> {
    id: &'a str,
    is_error: bool,
    content: &'a str,
}

impl fmt::Display for OrphanText<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = if self.is_error { "error" } else { "result" };
        write!(
            f,
            "[Tool {what} for call {}, whose call is no longer in this conversation]\n{}",
            self.id, self.content
        )
    }
}

fn serialize_display<S: Serializer>(value: &impl fmt::Display, s: S) -> Result<S::Ok, S::Error> {
    s.collect_str(value)
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum CacheControl {
    Ephemeral,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum ImageData<'a> {
    Base64 {
        media_type: &'a str,
        data: Base64Data<'a>,
    },
    Url {
        url: &'a str,
    },
}

#[derive(Debug)]
enum Base64Data<'a> {
    /// Already encoded, from a `data:` URI.
    Encoded(&'a str),
    /// Raw bytes, encoded while serializing.
    Bytes(&'a [u8]),
}

impl Serialize for Base64Data<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Encoded(data) => s.serialize_str(data),
            // `collect_str` writes the Display output into the JSON buffer
            // directly: no intermediate String of the whole image.
            Self::Bytes(bytes) => s.collect_str(&Base64Display::new(bytes, &STANDARD)),
        }
    }
}

#[derive(Debug, Serialize)]
struct WireTool<'a> {
    name: &'a str,
    description: &'a str,
    input_schema: &'a RawValue,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(crate) enum Thinking {
    Enabled {
        budget_tokens: u32,
    },
    Adaptive {
        #[serde(skip_serializing_if = "Option::is_none")]
        display: Option<ThinkingDisplay>,
    },
}

#[derive(Debug, Default, Serialize)]
struct OutputConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<&'a Effort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<Format>,
}

impl OutputConfig<'_> {
    const fn is_empty(&self) -> bool {
        self.effort.is_none() && self.format.is_none()
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Format {
    JsonSchema { schema: Value },
}

/// Which stored thinking a request sends back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Replay {
    /// All of it. Models that do not bind thinking keep what they can use,
    /// and those with a thinking budget refuse a tool loop whose last
    /// assistant turn lost its own.
    Always,
    /// What is still behind the conversation it was written in.
    Bound,
    /// None: the API refused the rest.
    Never,
}

impl Replay {
    /// How a first attempt replays under `settings`.
    pub(crate) const fn first(settings: &Settings) -> Self {
        if settings.binds_thinking {
            Self::Bound
        } else {
            Self::Always
        }
    }
}

/// Builds the request body.
///
/// Departures from the Go reference, each a fix logged in its backlog:
/// consecutive same-role messages merge, so parallel tool results travel
/// in one user message as the API asks; empty text blocks, which the API
/// rejects, are left out; `data:` image URIs are sent as base64 sources;
/// and empty tool-call arguments are sent as `{}`. Assistant turns that
/// carry this adapter's provider state replay their thinking blocks, while
/// what precedes them is what it was when they were written.
///
/// Also returns the request's fingerprint, to keep with the thinking it
/// gets back.
pub(crate) fn build<'a>(
    settings: &'a Settings,
    req: &'a GenerateRequest<'a>,
    replay: Replay,
) -> Result<(Body<'a>, Fingerprint), LlmError> {
    let tools: Vec<_> = req
        .tools
        .iter()
        .map(|t| WireTool {
            name: &t.name,
            description: &t.description,
            input_schema: &t.parameters,
        })
        .collect();
    let mut convert = Converter::new(req.messages.len(), PrefixHasher::new(&tools), replay);
    // Thinking the API refused once stays out, or every request would be
    // refused again. Dropped up to a point, never from the middle.
    let restart = req.messages.iter().rposition(state::restarts).unwrap_or(0);
    for (at, msg) in req.messages.iter().enumerate() {
        convert.replay = if at < restart { Replay::Never } else { replay };
        convert.message(msg)?;
    }
    convert.flush_dangling();
    let prefix = convert.prefix.fingerprint();
    cap_breakpoints(&mut convert.system, &mut convert.messages);

    let max_tokens = settings.max_tokens_for(req);
    // A choice means nothing without tools, where `none` is the default.
    let tool_choice = match req.tool_choice {
        _ if req.tools.is_empty() => None,
        ToolChoice::None => Some(WireToolChoice::None),
        ToolChoice::Required => Some(WireToolChoice::Any),
        ToolChoice::Tool(name) => Some(WireToolChoice::Tool { name }),
        _ => None,
    };
    let mut thinking = settings.thinking(req.thinking_budget, max_tokens);
    // A forced call skips thinking on adaptive models, and the API rejects
    // a thinking budget beside one.
    if matches!(
        tool_choice,
        Some(WireToolChoice::Any | WireToolChoice::Tool { .. })
    ) && matches!(thinking.config, Some(Thinking::Enabled { .. }))
    {
        thinking.config = None;
        thinking.enabled = false;
    }
    let mut body = Body {
        model: &settings.model,
        max_tokens,
        messages: convert.messages,
        system: convert.system,
        tools,
        tool_choice,
        thinking: thinking.config,
        output_config: OutputConfig {
            effort: thinking.effort,
            format: None,
        },
        temperature: None,
        top_p: None,
        stream: true,
        extra: &settings.extra_body,
    };
    if let Some(so) = req.structured_output {
        body.output_config.format = structured_format(&so.schema)?;
    }
    // The API rejects sampling overrides alongside thinking.
    if !thinking.enabled {
        body.temperature = settings.temperature;
        body.top_p = settings.top_p;
    }
    Ok((body, prefix))
}

/// Breakpoints the API accepts in one request.
const MAX_BREAKPOINTS: usize = 4;

/// Clears breakpoints past [`MAX_BREAKPOINTS`], which the API rejects with
/// a 400. The system prompt's are kept first (the prefix every request
/// shares), then the newest in the conversation: a cache read looks back
/// from a breakpoint, so the newest ones cover the most.
fn cap_breakpoints<'a>(system: &mut [Block<'a>], messages: &mut [WireMessage<'a>]) {
    let in_system = system.iter().filter(|b| b.is_marked()).count();
    let in_messages: usize = messages
        .iter()
        .map(|m| m.content.iter().filter(|b| b.is_marked()).count())
        .sum();
    let mut excess = (in_system + in_messages).saturating_sub(MAX_BREAKPOINTS);
    let blocks = messages
        .iter_mut()
        .flat_map(|m| m.content.iter_mut())
        .chain(system.iter_mut().rev());
    for block in blocks {
        if excess == 0 {
            return;
        }
        if let Some(slot) = block.cache_control()
            && slot.take().is_some()
        {
            excess -= 1;
        }
    }
}

fn structured_format(schema: &RawValue) -> Result<Option<Format>, LlmError> {
    let schema: Value =
        serde_json::from_str(schema.get()).map_err(|e| LlmError::InvalidRequest {
            provider: PROVIDER.into(),
            detail: format!("structured output schema is not JSON: {e}"),
        })?;
    // An empty schema is no request at all, as in the Go reference.
    Ok(match &schema {
        Value::Object(map) if map.is_empty() => None,
        _ => Some(Format::JsonSchema {
            schema: structured_schema(&schema),
        }),
    })
}

/// Thinking and effort settings resolved for one request.
pub(crate) struct ThinkingPlan<'a> {
    pub(crate) config: Option<Thinking>,
    pub(crate) effort: Option<&'a Effort>,
    pub(crate) enabled: bool,
}

impl Thinking {
    pub(crate) const fn enabled(budget_tokens: u32) -> Self {
        Self::Enabled { budget_tokens }
    }

    pub(crate) const fn adaptive(display: Option<ThinkingDisplay>) -> Self {
        Self::Adaptive { display }
    }
}

/// Folds messages into the wire shape: system text to the top level,
/// tool results into user turns, same-role neighbors merged.
struct Converter<'a> {
    system: Vec<Block<'a>>,
    messages: Vec<WireMessage<'a>>,
    /// Calls of the last assistant turn still waiting for a result.
    pending: Vec<&'a ToolCall>,
    /// System messages inside the conversation waiting for the open
    /// calls' results.
    notes: Vec<&'a Message>,
    /// The last tool message answered the last open call.
    answered_last: bool,
    /// Everything pushed so far.
    prefix: PrefixHasher,
    replay: Replay,
}

impl<'a> Converter<'a> {
    fn new(len: usize, prefix: PrefixHasher, replay: Replay) -> Self {
        Self {
            system: Vec::new(),
            messages: Vec::with_capacity(len),
            pending: Vec::new(),
            notes: Vec::new(),
            answered_last: false,
            prefix,
            replay,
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
            // the loop added, an instruction mid-conversation) goes where
            // it stands, as a note in the user turn: hoisting it into the
            // system prompt would change the cached prefix of every
            // message, and move it before the turns it follows.
            Role::System if !self.messages.is_empty() => {
                if !msg.content.is_empty() {
                    // Tool results must open their user turn: a note that
                    // arrives while calls await results waits for them.
                    self.notes.push(msg);
                    if self.pending.is_empty() {
                        self.flush_notes();
                    }
                }
            }
            Role::System => {
                if !msg.content.is_empty() {
                    let mut block = text(&msg.content);
                    self.prefix.add("system", &block);
                    if msg.cache_hint {
                        block.set_cache_control();
                    }
                    self.system.push(block);
                }
            }
            Role::User => {
                self.flush_dangling();
                let blocks = if msg.parts.is_empty() {
                    non_empty_text(&msg.content).into_iter().collect()
                } else {
                    user_parts(&msg.content, &msg.parts)?
                };
                self.push(WireRole::User, blocks, msg.cache_hint);
            }
            Role::Assistant => {
                self.flush_dangling();
                let blocks = match replay(msg, &self.prefix, self.replay) {
                    Some(blocks) => blocks?,
                    None => assistant_blocks(msg)?,
                };
                self.pending.extend(&msg.tool_calls);
                self.push(WireRole::Assistant, blocks, msg.cache_hint);
            }
            Role::Tool => {
                let id = msg.tool_call_id.as_deref().unwrap_or_default();
                let block = match self.pending.iter().position(|c| c.id == id) {
                    Some(i) => {
                        self.pending.remove(i);
                        self.answered_last = self.pending.is_empty();
                        Block::ToolResult {
                            tool_use_id: id,
                            is_error: msg.is_error,
                            content: ResultText(&msg.content),
                            cache_control: None,
                        }
                    }
                    // No open call of the previous assistant turn has this
                    // ID (a second result for one call, or a call that is
                    // not in the request): the API refuses a `tool_result`
                    // without its `tool_use`, which would fail every later
                    // request of the session. The text still reaches the
                    // model, as an orphan note.
                    None => Block::OrphanResult {
                        text: OrphanText {
                            id,
                            is_error: msg.is_error,
                            content: &msg.content,
                        },
                        cache_control: None,
                    },
                };
                self.push(WireRole::User, vec![block], msg.cache_hint);
                if std::mem::take(&mut self.answered_last) {
                    self.flush_notes();
                }
            }
        }
        Ok(())
    }

    /// Sends the system notes waiting for the round's results.
    fn flush_notes(&mut self) {
        for msg in std::mem::take(&mut self.notes) {
            let block = Block::Note {
                text: SystemNote(&msg.content),
                cache_control: None,
            };
            self.push(WireRole::User, vec![block], msg.cache_hint);
        }
    }

    /// Answers every call of the last assistant turn that got no result
    /// before the conversation moved on: the Messages API rejects a
    /// `tool_use` without a matching `tool_result`.
    fn flush_dangling(&mut self) {
        if self.pending.is_empty() {
            self.flush_notes();
            return;
        }
        let blocks = self
            .pending
            .drain(..)
            .map(|call| Block::ToolResult {
                tool_use_id: &call.id,
                is_error: true,
                content: ResultText(INTERRUPTED_TOOL_RESULT),
                cache_control: None,
            })
            .collect();
        self.push(WireRole::User, blocks, false);
        self.flush_notes();
    }

    /// Appends `blocks` as a turn of `role`, merging into the previous turn
    /// when it has the same role. A cache hint marks the last block.
    fn push(&mut self, role: WireRole, mut blocks: Vec<Block<'a>>, cache_hint: bool) {
        // Before any breakpoint: moving one is not an edit.
        for block in &blocks {
            self.prefix.add(role, block);
        }
        if cache_hint {
            // The last block that takes a breakpoint: a reply may end in
            // thinking.
            let _ = blocks.iter_mut().rev().any(Block::set_cache_control);
        }
        if blocks.is_empty() {
            return;
        }
        match self.messages.last_mut() {
            Some(prev) if prev.role == role => prev.content.append(&mut blocks),
            _ => self.messages.push(WireMessage {
                role,
                content: blocks,
            }),
        }
    }
}

const fn text(text: &str) -> Block<'_> {
    Block::Text {
        text,
        cache_control: None,
    }
}

fn non_empty_text(s: &str) -> Option<Block<'_>> {
    (!s.is_empty()).then(|| text(s))
}

/// An assistant turn from its text and tool calls.
fn assistant_blocks(msg: &Message) -> Result<Vec<Block<'_>>, LlmError> {
    let mut blocks = Vec::with_capacity(msg.tool_calls.len() + 1);
    blocks.extend(non_empty_text(&msg.content));
    for call in &msg.tool_calls {
        blocks.push(tool_use(call)?);
    }
    Ok(blocks)
}

/// An assistant turn rebuilt from its recorded blocks, thinking included.
///
/// `None` when the message has no state of ours, or when its text or tool
/// calls no longer match the record (the host edited the message), or when
/// `prefix`, what the request sends before this turn, is not what the
/// reply answered (checked as `mode` says): the thinking was signed for the
/// original conversation, so the turn goes out without it rather than with
/// blocks the API would reject.
fn replay<'a>(
    msg: &'a Message,
    prefix: &PrefixHasher,
    mode: Replay,
) -> Option<Result<Vec<Block<'a>>, LlmError>> {
    if mode == Replay::Never {
        return None;
    }
    let mut stored = state::decode(msg)?;
    stored.retain(|b| b.kind != "restart");
    if stored.is_empty() {
        return None;
    }
    let written = stored.pop_if(|b| b.kind == "prefix").and_then(|b| b.data);
    if mode == Replay::Bound && written? != prefix.fingerprint().to_string() {
        return None;
    }
    let mut blocks = Vec::with_capacity(stored.len());
    let mut text = msg.content.as_str();
    let mut calls = msg.tool_calls.iter();
    for block in stored {
        match block.kind.as_ref() {
            "thinking" => blocks.push(Block::Thinking {
                thinking: block.thinking.unwrap_or_default(),
                signature: block.signature.filter(|s| !s.is_empty())?,
            }),
            "redacted_thinking" => blocks.push(Block::RedactedThinking { data: block.data? }),
            "text" => {
                // Borrow the piece from the message, which the record must
                // match.
                let want = block.text?;
                let rest = text.strip_prefix(want.as_ref())?;
                blocks.extend(non_empty_text(text.get(..want.len())?));
                text = rest;
            }
            "tool_use" => {
                let call = calls
                    .next()
                    .filter(|c| Some(c.id.as_str()) == block.id.as_deref())?;
                match tool_use(call) {
                    Ok(b) => blocks.push(b),
                    Err(err) => return Some(Err(err)),
                }
            }
            _ => return None,
        }
    }
    (text.is_empty() && calls.next().is_none()).then_some(Ok(blocks))
}

fn tool_use(call: &ToolCall) -> Result<Block<'_>, LlmError> {
    let args = call.arguments.trim();
    let input = if args.is_empty() {
        ToolInput::Empty
    } else {
        serde_json::from_str(args)
            .ok()
            .filter(|raw: &&RawValue| raw.get().starts_with('{'))
            .map(ToolInput::Raw)
            .ok_or_else(|| LlmError::InvalidRequest {
                provider: PROVIDER.into(),
                detail: format!(
                    "arguments of tool call {:?} ({}) are not a JSON object",
                    call.id, call.name
                ),
            })?
    };
    Ok(Block::ToolUse {
        id: &call.id,
        name: &call.name,
        input,
        cache_control: None,
    })
}

fn user_parts<'a>(caption: &'a str, parts: &'a [ContentPart]) -> Result<Vec<Block<'a>>, LlmError> {
    let mut blocks = Vec::with_capacity(parts.len() + 1);
    blocks.extend(non_empty_text(caption));
    for (i, part) in parts.iter().enumerate() {
        match part {
            ContentPart::Text { text: t } => blocks.extend(non_empty_text(t)),
            ContentPart::Image(image) => blocks.push(Block::Image {
                source: image_data(image).ok_or_else(|| {
                    unrenderable(format!("part {i} has an unsupported image source"))
                })?,
                cache_control: None,
            }),
            _ => return Err(unrenderable(format!("part {i} has an unsupported type"))),
        }
    }
    if blocks.is_empty() {
        return Err(unrenderable(format!(
            "{} parts produced no renderable content",
            parts.len()
        )));
    }
    Ok(blocks)
}

fn image_data(image: &ImagePart) -> Option<ImageData<'_>> {
    let mime = image.media_type();
    Some(match &image.source {
        ImageSource::Data(bytes) => ImageData::Base64 {
            media_type: mime,
            data: Base64Data::Bytes(bytes),
        },
        ImageSource::Url(url) => match parse_data_uri(url) {
            Some((uri_mime, data)) => ImageData::Base64 {
                media_type: if uri_mime.is_empty() { mime } else { uri_mime },
                data: Base64Data::Encoded(data),
            },
            None => ImageData::Url { url },
        },
        _ => return None,
    })
}

/// Splits a base64 `data:` URI into its MIME type and payload. URL image
/// sources must be fetchable, and a `data:` URI is not.
fn parse_data_uri(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime, data))
}

fn unrenderable(detail: String) -> LlmError {
    LlmError::UnrenderablePart {
        provider: PROVIDER.into(),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use suada_core::ProviderState;

    use super::*;

    #[test]
    fn tool_choice_none_keeps_the_tools_and_forbids_calling_them() {
        let settings = settings(true);
        let msgs = [Message::user("hi")];
        let tools = [suada_core::ToolSpec::new(
            "lookup",
            "finds things",
            RawValue::from_string(r#"{"type":"object"}"#.into()).unwrap(),
        )];
        let body = |req: GenerateRequest<'_>| {
            serde_json::to_value(build(&settings, &req, Replay::Bound).unwrap().0).unwrap()
        };

        let auto = body(GenerateRequest::new(&msgs).with_tools(&tools));
        assert!(auto.get("tool_choice").is_none());
        let none = GenerateRequest::new(&msgs)
            .with_tools(&tools)
            .with_tool_choice(ToolChoice::None);
        let none = body(none);
        assert_eq!(none["tool_choice"], serde_json::json!({"type": "none"}));
        assert_eq!(none["tools"][0]["name"], "lookup");
        let forced = |choice| {
            body(
                GenerateRequest::new(&msgs)
                    .with_tools(&tools)
                    .with_tool_choice(choice),
            )
        };
        assert_eq!(
            forced(ToolChoice::Required)["tool_choice"],
            serde_json::json!({"type": "any"})
        );
        assert_eq!(
            forced(ToolChoice::Tool("lookup"))["tool_choice"],
            serde_json::json!({"type": "tool", "name": "lookup"})
        );
        let bare = body(GenerateRequest::new(&msgs).with_tool_choice(ToolChoice::None));
        assert!(bare.get("tool_choice").is_none());
    }

    #[test]
    fn system_messages_inside_the_conversation_stay_in_place_after_results() {
        let settings = settings(true);
        let msgs = [
            Message::system("s"),
            Message::user("u"),
            Message::system("late"),
            Message::assistant_tool_calls("", vec![ToolCall::new("a", "t", "{}")]),
            Message::system("mid"),
            Message::tool_result("a", "r"),
            Message::system("landing"),
        ];
        let body = serde_json::to_value(
            build(&settings, &GenerateRequest::new(&msgs), Replay::Bound)
                .unwrap()
                .0,
        )
        .unwrap();
        let note = |t: &str| serde_json::json!({"type": "text", "text": format!("<system>\n{t}\n</system>")});
        assert_eq!(
            body["system"],
            serde_json::json!([{"type": "text", "text": "s"}])
        );
        assert_eq!(
            body["messages"][0]["content"],
            serde_json::json!([{"type": "text", "text": "u"}, note("late")])
        );
        let results = &body["messages"][2]["content"];
        assert_eq!(results[0]["type"], "tool_result");
        assert_eq!(results[1], note("mid"));
        assert_eq!(results[2], note("landing"));
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn breakpoints_past_four_drop_the_oldest_in_the_conversation() {
        let settings = settings(true);
        let hinted = |mut m: Message| {
            m.cache_hint = true;
            m
        };
        let msgs = [
            hinted(Message::system("s")),
            hinted(Message::user("u1")),
            hinted(Message::assistant("a1")),
            hinted(Message::user("u2")),
            hinted(Message::assistant("a2")),
            hinted(Message::user("u3")),
        ];
        let body = serde_json::to_value(
            build(&settings, &GenerateRequest::new(&msgs), Replay::Bound)
                .unwrap()
                .0,
        )
        .unwrap();
        let marked = |v: &serde_json::Value| v.get("cache_control").is_some();
        assert!(marked(&body["system"][0]));
        let in_messages: Vec<bool> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| marked(&m["content"][0]))
            .collect();
        assert_eq!(in_messages, [false, false, true, true, true]);
    }

    #[test]
    fn a_tool_result_with_no_open_call_is_sent_as_text() {
        let settings = settings(true);
        let msgs = [
            Message::user("go"),
            Message::assistant_tool_calls("", vec![ToolCall::new("a", "t", "{}")]),
            Message::tool_result("a", "first"),
            Message::tool_result("a", "again"),
            Message::tool_error("stray", "boom"),
            Message::user("next"),
        ];
        let body = serde_json::to_value(
            build(&settings, &GenerateRequest::new(&msgs), Replay::Bound)
                .unwrap()
                .0,
        )
        .unwrap();
        let turn = &body["messages"][2]["content"];
        assert_eq!(turn[0]["type"], "tool_result");
        assert_eq!(turn[0]["tool_use_id"], "a");
        assert_eq!(
            turn[1],
            serde_json::json!({"type": "text", "text": "[Tool result for call a, whose call is no longer in this conversation]\nagain"})
        );
        assert_eq!(
            turn[2]["text"],
            "[Tool error for call stray, whose call is no longer in this conversation]\nboom"
        );
        assert_eq!(turn[3], serde_json::json!({"type": "text", "text": "next"}));
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn data_uris_split_into_mime_and_payload() {
        assert_eq!(
            parse_data_uri("data:image/png;base64,iVBORw=="),
            Some(("image/png", "iVBORw=="))
        );
        assert_eq!(parse_data_uri("data:;base64,AA"), Some(("", "AA")));
        assert_eq!(parse_data_uri("data:image/svg+xml,<svg/>"), None);
        assert_eq!(parse_data_uri("https://example.com/a.png"), None);
    }

    fn hasher() -> PrefixHasher {
        PrefixHasher::new::<()>(&[])
    }

    fn replayed(msg: &Message) -> Option<String> {
        let blocks = replay(msg, &hasher(), Replay::Always)?.unwrap();
        Some(serde_json::to_string(&blocks).unwrap())
    }

    fn with_state(msg: Message, data: &str) -> Message {
        msg.with_provider_state(Some(ProviderState::new(PROVIDER, data.to_owned())))
    }

    #[test]
    fn replay_needs_the_recorded_text_and_calls() {
        let rec = r#"[{"type":"thinking","thinking":"","signature":"s"},{"type":"text","text":"a\nb"},{"type":"tool_use","id":"t1"}]"#;
        let calls = vec![ToolCall::new("t1", "f", "{}")];
        let msg = with_state(Message::assistant_tool_calls("a\nb", calls.clone()), rec);
        assert_eq!(
            replayed(&msg).as_deref(),
            Some(
                r#"[{"type":"thinking","thinking":"","signature":"s"},{"type":"text","text":"a\nb"},{"type":"tool_use","id":"t1","name":"f","input":{}}]"#
            )
        );
        let other_id = vec![ToolCall::new("t2", "f", "{}")];
        assert!(
            replayed(&with_state(
                Message::assistant_tool_calls("a\nb", other_id),
                rec
            ))
            .is_none()
        );
        let extra = vec![calls[0].clone(), ToolCall::new("t2", "f", "{}")];
        assert!(
            replayed(&with_state(
                Message::assistant_tool_calls("a\nb", extra),
                rec
            ))
            .is_none()
        );
        assert!(
            replayed(&with_state(
                Message::assistant_tool_calls("a\nbc", calls.clone()),
                rec
            ))
            .is_none()
        );
        let foreign = Message::assistant("x")
            .with_provider_state(Some(ProviderState::new("gemini", "[]".to_owned())));
        assert!(replayed(&foreign).is_none());
        assert!(replayed(&with_state(Message::assistant("x"), "not json")).is_none());
    }

    fn settings(binds_thinking: bool) -> Settings {
        Settings {
            model: "claude-test".into(),
            max_tokens: 1024,
            effort: None,
            temperature: None,
            top_p: None,
            display: None,
            budget_thinking: false,
            binds_thinking,
            extra_body: serde_json::Map::new(),
        }
    }

    /// Asks for a reply to `history` and appends one that thought, signed
    /// `sig` for what was asked.
    fn think(settings: &Settings, history: &mut Vec<Message>, sig: &str) {
        let (_, prefix) = build(
            settings,
            &GenerateRequest::new(history),
            Replay::first(settings),
        )
        .unwrap();
        let mut blocks = vec![state::Recorded::Thinking {
            thinking: "",
            signature: sig,
        }];
        blocks.push(state::Recorded::Text { text: sig });
        blocks.push(state::Recorded::Prefix { data: prefix });
        history.push(Message::assistant(sig).with_provider_state(state::encode(&blocks)));
    }

    /// The signatures a request for `history` sends back.
    fn signatures(settings: &Settings, history: &[Message]) -> Vec<String> {
        let req = GenerateRequest::new(history);
        let (body, _) = build(settings, &req, Replay::first(settings)).unwrap();
        let blocks = body.messages.into_iter().flat_map(|m| m.content);
        blocks
            .filter_map(|b| match b {
                Block::Thinking { signature, .. } => Some(signature.into_owned()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn thinking_goes_back_only_behind_the_conversation_it_was_written_in() {
        let model = settings(true);
        let mut history = vec![Message::system("sys"), Message::user("q0")];
        think(&model, &mut history, "s0");
        history.push(Message::user("q1"));
        think(&model, &mut history, "s1");
        history.push(Message::user("q2"));
        assert_eq!(signatures(&model, &history), ["s0", "s1"]);

        // Breakpoints move from request to request; that is no edit.
        for message in &mut history {
            message.cache_hint = true;
        }
        assert_eq!(signatures(&model, &history), ["s0", "s1"]);

        let edited = |at: usize| {
            let mut history = history.clone();
            history[at].content.push('!');
            signatures(&model, &history)
        };
        assert_eq!(edited(0), Vec::<String>::new(), "system prompt");
        assert_eq!(edited(1), Vec::<String>::new());
        assert_eq!(edited(3), ["s0"], "what came before the edit stays");
        assert_eq!(edited(5), ["s0", "s1"]);

        let tool = suada_core::ToolSpec::new(
            "t",
            "new",
            RawValue::from_string(r#"{"type":"object"}"#.into()).unwrap(),
        );
        let tools = [tool];
        let req = GenerateRequest::new(&history).with_tools(&tools);
        let body = serde_json::to_string(&build(&model, &req, Replay::Bound).unwrap().0).unwrap();
        assert!(!body.contains("signature"), "{body}");
    }

    #[test]
    fn thinking_written_after_a_drop_does_not_mix_with_what_was_dropped() {
        let model = settings(true);
        let mut history = vec![Message::system("sys"), Message::user("q0")];
        think(&model, &mut history, "s0");
        history.push(Message::user("q1"));
        // Asked under another prompt, so without s0; then the prompt is
        // back. s1 follows no block, s0 does not belong before it.
        history[0].content = "other".into();
        think(&model, &mut history, "s1");
        history.push(Message::user("q2"));
        assert_eq!(signatures(&model, &history), ["s1"]);
        history[0].content = "sys".into();
        assert_eq!(signatures(&model, &history), ["s0"]);
    }

    #[test]
    fn models_that_do_not_bind_thinking_get_it_back_whatever_changed() {
        let model = settings(false);
        let mut history = vec![Message::system("sys"), Message::user("q0")];
        think(&model, &mut history, "s0");
        history[0].content = "other".into();
        assert_eq!(signatures(&model, &history), ["s0"]);
        // The same session on a model that does.
        assert_eq!(signatures(&settings(true), &history), Vec::<String>::new());
        history[0].content = "sys".into();
        assert_eq!(signatures(&settings(true), &history), ["s0"]);
    }

    #[test]
    fn thinking_that_cannot_be_vouched_for_stays_home() {
        let model = settings(true);
        for rec in [
            // Stored before fingerprints were.
            r#"[{"type":"thinking","thinking":"","signature":"s"},{"type":"text","text":"a"}]"#,
            // Stored from a reply cut inside its thinking.
            r#"[{"type":"thinking","thinking":"","signature":""}]"#,
        ] {
            let reply = with_state(Message::assistant("a"), rec);
            let history = [Message::user("q"), reply, Message::user("q1")];
            assert_eq!(signatures(&model, &history), Vec::<String>::new());
        }
        // Stored from a reply cut inside its thinking: no model takes it.
        let rec =
            r#"[{"type":"thinking","thinking":"","signature":""},{"type":"text","text":"a"}]"#;
        let reply = with_state(Message::assistant("a"), rec);
        let history = [Message::user("q"), reply, Message::user("q1")];
        assert_eq!(signatures(&settings(false), &history), Vec::<String>::new());
    }

    /// The fingerprint is stored with every session. A change here (a field
    /// of `Block` renamed or moved, a note worded otherwise) drops the
    /// thinking of all of them once, so make it on purpose only.
    #[test]
    fn the_fingerprint_of_a_conversation_does_not_change() {
        let tools = [suada_core::ToolSpec::new(
            "t",
            "does",
            RawValue::from_string(r#"{"type":"object"}"#.into()).unwrap(),
        )];
        let mut look = Message::user("look");
        look.parts = vec![ContentPart::Image(ImagePart::new(
            "image/png",
            ImageSource::Data(vec![1, 2, 3].into()),
        ))];
        let call = ToolCall::new("t1", "t", r#"{"x":1}"#);
        let history = [
            Message::system("sys"),
            look,
            Message::assistant_tool_calls("text", vec![call]),
            Message::tool_result("t1", "done"),
            Message::system("note"),
        ];
        let req = GenerateRequest::new(&history).with_tools(&tools);
        let model = settings(true);
        let (_, prefix) = build(&model, &req, Replay::Bound).unwrap();
        assert_eq!(prefix.to_string(), "7987d2657306bd34f64a828b33135dbd");
    }

    #[test]
    fn cache_hint_skips_a_trailing_thinking_block() {
        let rec =
            r#"[{"type":"text","text":"hi"},{"type":"thinking","thinking":"","signature":"s"}]"#;
        let mut msg = with_state(Message::assistant("hi"), rec);
        msg.cache_hint = true;
        let mut convert = Converter::new(1, hasher(), Replay::Always);
        convert.message(&msg).unwrap();
        assert_eq!(
            serde_json::to_string(&convert.messages).unwrap(),
            r#"[{"role":"assistant","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}},{"type":"thinking","thinking":"","signature":"s"}]}]"#
        );
    }

    #[test]
    fn empty_arguments_send_an_empty_object() {
        let call = ToolCall::new("c", "t", "  ");
        let block = tool_use(&call).unwrap();
        assert_eq!(
            serde_json::to_string(&block).unwrap(),
            r#"{"type":"tool_use","id":"c","name":"t","input":{}}"#
        );
        for bad in ["[1]", "\"s\"", "{\"a\":", "null"] {
            let err = tool_use(&ToolCall::new("c", "t", bad)).unwrap_err();
            assert!(matches!(err, LlmError::InvalidRequest { .. }), "{bad}");
        }
    }
}
