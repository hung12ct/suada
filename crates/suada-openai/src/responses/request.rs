//! The Responses request body, built by borrowing from the
//! [`GenerateRequest`].

use std::borrow::Cow;

use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use suada_core::{GenerateRequest, LlmError, Message, Role, ToolCall, ToolChoice};

use super::{ITEM_BREAK, STATE};
use crate::config::{ReasoningEffort, ReasoningSummary, Settings};
use crate::convert::{self, ImageUrl, Part, Step, Text};
use crate::schema::{self, OutputFormat};
use crate::state::{self, StoredItem};

#[derive(Debug, Serialize)]
pub(crate) struct Body<'a> {
    model: &'a str,
    input: Vec<Item<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<WireToolChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<TextOptions<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Reasoning<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    stream: bool,
    /// `false`, so nothing is kept on the server and the model's reasoning
    /// comes back encrypted; absent when the extra fields decide.
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<bool>,
    /// The builder's extra fields, none of them one of the above.
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

/// One input item.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Item<'a> {
    Message {
        role: &'static str,
        content: Content<'a>,
    },
    Typed(TypedItem<'a>),
    /// A reasoning item, as the model sent it.
    Raw(&'a RawValue),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TypedItem<'a> {
    /// A reply's text, as the output item it was.
    Message {
        id: Text<'a>,
        role: &'static str,
        status: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        phase: Option<Text<'a>>,
        content: [OutputText<'a>; 1],
    },
    FunctionCall {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<Text<'a>>,
        call_id: &'a str,
        name: &'a str,
        arguments: &'a str,
    },
    FunctionCallOutput {
        call_id: &'a str,
        output: &'a str,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "output_text")]
struct OutputText<'a> {
    text: &'a str,
    /// Required by the item's shape.
    annotations: [(); 0],
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Content<'a> {
    Text(Text<'a>),
    Parts(Vec<WirePart<'a>>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WirePart<'a> {
    InputText { text: &'a str },
    InputImage { image_url: ImageUrl<'a> },
}

/// A function tool.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "function")]
struct WireTool<'a> {
    name: &'a str,
    description: &'a str,
    parameters: Cow<'a, RawValue>,
    /// Always false, as Chat Completions has it. Left out, this API rewrites
    /// the schema into strict mode, where an optional argument is required
    /// and nullable, and the tool is called with nulls its schema forbids.
    strict: bool,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum WireToolChoice<'a> {
    Mode(&'static str),
    Tool(ToolName<'a>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "function")]
struct ToolName<'a> {
    name: &'a str,
}

#[derive(Debug, Serialize)]
struct TextOptions<'a> {
    format: Format<'a>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Format<'a> {
    JsonSchema(OutputFormat<'a>),
    JsonObject,
}

#[derive(Debug, Serialize)]
struct Reasoning<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<&'a ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<ReasoningSummary>,
}

/// Builds the request body.
pub(crate) fn build<'a>(
    settings: &'a Settings,
    req: &'a GenerateRequest<'a>,
) -> Result<Body<'a>, LlmError> {
    let mut input = Vec::with_capacity(req.messages.len());
    for step in convert::steps(settings, req.messages)? {
        push_step(settings, step, &mut input)?;
    }
    let format = match req.structured_output {
        None => None,
        Some(output) => Some(match OutputFormat::new(settings, output)? {
            Some(schema) => Format::JsonSchema(schema),
            None => Format::JsonObject,
        }),
    };
    if let Some(text) = convert::object_instruction(settings, req.structured_output) {
        input.push(text_item("system", text.into()));
    }
    let tool_choice = match req.tool_choice {
        // Without tools `none` is the default, and any choice is an error.
        _ if req.tools.is_empty() => None,
        ToolChoice::None => Some(WireToolChoice::Mode("none")),
        ToolChoice::Required => Some(WireToolChoice::Mode("required")),
        ToolChoice::Tool(name) => Some(WireToolChoice::Tool(ToolName { name })),
        _ => None,
    };
    let tools = req.tools.iter().map(|tool| WireTool {
        name: &tool.name,
        description: &tool.description,
        parameters: schema::parameters(&tool.parameters),
        strict: false,
    });
    let effort = settings.effort_for(req);
    let (temperature, top_p) = settings.sampling(effort);
    let extra = &settings.extra_body;
    Ok(Body {
        model: &settings.model,
        input,
        tools: tools.collect(),
        tool_choice,
        text: format.map(|format| TextOptions { format }),
        reasoning: (effort.is_some() || settings.summary.is_some()).then_some(Reasoning {
            effort,
            summary: settings.summary,
        }),
        max_output_tokens: settings.max_tokens_for(req),
        temperature,
        top_p,
        stream: true,
        store: (!extra.contains_key("store")).then_some(false),
        extra,
    })
}

fn push_step<'a>(
    settings: &Settings,
    step: Step<'a>,
    input: &mut Vec<Item<'a>>,
) -> Result<(), LlmError> {
    let item = match step {
        Step::Message(msg) if msg.role == Role::Assistant => {
            match replay(settings, msg) {
                Some(items) => input.extend(items),
                None => push_reply(msg, input),
            }
            return Ok(());
        }
        Step::Message(msg) if msg.parts.is_empty() => {
            let role = match msg.role {
                Role::System => "system",
                _ => "user",
            };
            text_item(role, msg.content.as_str().into())
        }
        Step::Message(msg) => {
            let parts = convert::user_parts(settings, msg)?.into_iter();
            let parts = parts.map(|part| match part {
                Part::Text(text) => WirePart::InputText { text },
                Part::Image(image_url) => WirePart::InputImage { image_url },
            });
            Item::Message {
                role: "user",
                content: Content::Parts(parts.collect()),
            }
        }
        Step::Result { id, content } => Item::Typed(TypedItem::FunctionCallOutput {
            call_id: id,
            output: content,
        }),
        Step::Orphan(orphan) => text_item("user", orphan.to_string().into()),
    };
    input.push(item);
    Ok(())
}

fn text_item<'a>(role: &'static str, text: Text<'a>) -> Item<'a> {
    Item::Message {
        role,
        content: Content::Text(text),
    }
}

fn function_call<'a>(call: &'a ToolCall, id: Option<Text<'a>>) -> Item<'a> {
    Item::Typed(TypedItem::FunctionCall {
        id,
        call_id: &call.id,
        name: &call.name,
        arguments: convert::arguments(call),
    })
}

/// An assistant turn from its text and tool calls.
fn push_reply<'a>(msg: &'a Message, input: &mut Vec<Item<'a>>) {
    if !msg.content.is_empty() {
        input.push(text_item("assistant", msg.content.as_str().into()));
    }
    input.extend(msg.tool_calls.iter().map(|call| function_call(call, None)));
}

/// An assistant turn rebuilt from its recorded items, reasoning included.
///
/// `None` when the message has no state of ours, or when its text or calls
/// no longer match the record (the host edited the message): the API ties a
/// reasoning item to what followed it, so the turn goes out without.
fn replay<'a>(settings: &Settings, msg: &'a Message) -> Option<Vec<Item<'a>>> {
    let stored = state::decode(settings, STATE, msg)?;
    let mut items = Vec::with_capacity(stored.items.len());
    let mut text = msg.content.as_str();
    let mut calls = msg.tool_calls.iter();
    for StoredItem {
        kind,
        item,
        id,
        call_id,
        phase,
        text: recorded,
    } in stored.items
    {
        items.push(match &*kind {
            "reasoning" => Item::Raw(item?),
            "message" => {
                // Borrow the piece from the message, which the record must
                // match.
                let recorded = recorded?;
                if text.len() < msg.content.len() {
                    text = text.strip_prefix(ITEM_BREAK).unwrap_or(text);
                }
                let (piece, rest) = text.split_at_checked(recorded.len())?;
                if *piece != *recorded {
                    return None;
                }
                text = rest;
                Item::Typed(TypedItem::Message {
                    id: id?.0,
                    role: "assistant",
                    status: "completed",
                    phase: phase.map(|p| p.0),
                    content: [OutputText {
                        text: piece,
                        annotations: [],
                    }],
                })
            }
            "function_call" => {
                let call = calls.next()?;
                if Some(call.id.as_str()) != call_id.as_deref() {
                    return None;
                }
                function_call(call, id.map(|id| id.0).filter(|id| !id.is_empty()))
            }
            _ => return None,
        });
    }
    (text.is_empty() && calls.next().is_none()).then_some(items)
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use serde_json::json;
    use suada_core::{ContentPart, ProviderState, StructuredOutput, ToolSpec};

    use super::*;
    use crate::{JsonMode, OpenAi, OpenAiBuilder};

    fn raw(v: &Value) -> Box<RawValue> {
        RawValue::from_string(v.to_string()).unwrap()
    }

    fn body(builder: OpenAiBuilder, req: &GenerateRequest<'_>) -> Value {
        let llm = builder.api_key("k").build().unwrap();
        serde_json::to_value(build(&llm.settings, req).unwrap()).unwrap()
    }

    #[test]
    fn a_conversation_becomes_input_items() {
        let msgs = [
            Message::system("Use tools."),
            Message::user_parts([
                ContentPart::text("What is this?"),
                ContentPart::image_bytes("", Bytes::from_static(b"GIF89a")),
            ]),
            Message::assistant_tool_calls("Looking.", vec![ToolCall::new("c1", "look", "")]),
            Message::tool_result("c1", "a cat"),
        ];
        let tools = [ToolSpec::new(
            "look",
            "Look",
            raw(&json!({"type": "object"})),
        )];
        let req = GenerateRequest::new(&msgs).with_tools(&tools);
        assert_eq!(
            body(OpenAi::builder().model("gpt-x").max_tokens(99), &req),
            json!({
                "model": "gpt-x",
                "input": [
                    {"role": "system", "content": "Use tools."},
                    {"role": "user", "content": [
                        {"type": "input_text", "text": "What is this?"},
                        {"type": "input_image", "image_url": "data:image/gif;base64,R0lGODlh"}
                    ]},
                    {"role": "assistant", "content": "Looking."},
                    {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c1", "output": "a cat"}
                ],
                "tools": [{"type": "function", "name": "look", "description": "Look",
                           "parameters": {"type": "object", "properties": {}}, "strict": false}],
                "max_output_tokens": 99,
                "stream": true,
                "store": false
            })
        );
    }

    #[test]
    fn options_go_where_this_api_takes_them() {
        let msgs = [Message::user("hi")];
        let schema = json!({"type": "object", "properties": {"x": {"type": "string"}},
                            "required": ["x"], "additionalProperties": false});
        let output = StructuredOutput::new("out", raw(&schema)).with_strict(true);
        let tools = [ToolSpec::new(
            "look",
            "Look",
            raw(&json!({"type": "object"})),
        )];
        let req = GenerateRequest::new(&msgs)
            .with_structured_output(&output)
            .with_tools(&tools)
            .with_tool_choice(ToolChoice::Tool("look"));
        let builder = OpenAi::builder()
            .reasoning_effort(ReasoningEffort::High)
            .reasoning_summary(ReasoningSummary::Auto)
            .temperature(0.5)
            .extra_body(Map::from_iter([("store".to_owned(), Value::Bool(true))]));
        let got = body(builder, &req);
        assert_eq!(
            got["reasoning"],
            json!({"effort": "high", "summary": "auto"})
        );
        assert_eq!(got.get("temperature"), None, "rejected beside reasoning");
        assert_eq!(got["store"], true);
        assert_eq!(
            got["tool_choice"],
            json!({"type": "function", "name": "look"})
        );
        let format =
            json!({"type": "json_schema", "name": "out", "strict": true, "schema": schema});
        assert_eq!(got["text"]["format"], format);

        let map = json!({"type": "object", "additionalProperties": {"type": "string"}});
        let lax = StructuredOutput::new("out", raw(&map)).with_strict(true);
        let lax = GenerateRequest::new(&msgs).with_structured_output(&lax);
        let sent = body(OpenAi::builder(), &lax);
        assert_eq!(sent["text"]["format"]["strict"], false, "absent means true");

        let object = body(OpenAi::builder().json_mode(JsonMode::Object), &req);
        assert_eq!(object["text"], json!({"format": {"type": "json_object"}}));
        let last = object["input"].as_array().unwrap().last().unwrap();
        assert!(last["content"].as_str().unwrap().contains("JSON Schema"));
    }

    #[test]
    fn recorded_items_replay_in_place_until_the_message_is_edited() {
        let reasoning =
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"});
        let items = json!({"api": "responses", "items": [
            {"type": "reasoning", "item": reasoning},
            {"type": "message", "id": "msg_1", "phase": "commentary", "text": "Looking."},
            {"type": "function_call", "id": "fc_1", "call_id": "c1"}
        ]});
        let state = |provider: &str| ProviderState::new(provider, items.to_string());
        let reply = Message::assistant_tool_calls("Looking.", vec![ToolCall::new("c1", "f", "{}")]);
        let input = |msg: Message| {
            let msgs = [msg, Message::tool_result("c1", "r")];
            body(OpenAi::builder(), &GenerateRequest::new(&msgs))["input"].clone()
        };
        let result = json!({"type": "function_call_output", "call_id": "c1", "output": "r"});
        assert_eq!(
            input(reply.clone().with_provider_state(Some(state("openai")))),
            json!([
                reasoning,
                {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                 "phase": "commentary",
                 "content": [{"type": "output_text", "text": "Looking.", "annotations": []}]},
                {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "f", "arguments": "{}"},
                result
            ])
        );
        let bare =
            json!({"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"});
        let mut edited = reply.clone().with_provider_state(Some(state("openai")));
        edited.content = "Look!".into();
        assert_eq!(
            input(edited),
            json!([{"role": "assistant", "content": "Look!"}, bare, result])
        );
        let two = json!({"api": "responses", "items": [
            {"type": "message", "id": "m1", "phase": "commentary", "text": "Looking."},
            {"type": "message", "id": "m2", "phase": "final_answer", "text": "Noon."}
        ]});
        let two = ProviderState::new("openai", two.to_string());
        let two = Message::assistant("Looking.\n\nNoon.").with_provider_state(Some(two));
        let msgs = [two];
        let got = body(OpenAi::builder(), &GenerateRequest::new(&msgs));
        assert_eq!(got["input"][1]["content"][0]["text"], "Noon.");
        let foreign = reply.with_provider_state(Some(state("openrouter")));
        assert_eq!(
            input(foreign),
            json!([{"role": "assistant", "content": "Looking."}, bare, result])
        );
    }
}
