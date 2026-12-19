//! The Chat Completions request body, built by borrowing from the
//! [`GenerateRequest`].

use std::borrow::Cow;

use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use suada_core::{GenerateRequest, LlmError, Message, Role, ToolCall, ToolChoice};

use super::STATE;
use crate::config::{MaxTokensField, ReasoningEffort, Settings};
use crate::convert::{self, ImageUrl, Part, Step, Text};
use crate::schema::{self, OutputFormat};
use crate::state;

#[derive(Debug, Serialize)]
pub(crate) struct Body<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<WireToolChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    stream: bool,
    stream_options: StreamOptions,
    /// The builder's extra fields, none of them one of the above.
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

#[derive(Debug, Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Debug, Default, Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    /// Empty, not left out or null, in a turn that only calls tools:
    /// `DeepSeek` requires it, and some `OpenAI` models reject a null.
    content: Content<'a>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireCall<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    // Replayed from the provider state, under the name they came in.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_details: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<Text<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Text<'a>>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Content<'a> {
    Text(Text<'a>),
    Parts(Vec<WirePart<'a>>),
}

impl Default for Content<'_> {
    fn default() -> Self {
        Self::Text(Text::default())
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WirePart<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: WireImage<'a> },
}

#[derive(Debug, Serialize)]
struct WireImage<'a> {
    url: ImageUrl<'a>,
}

/// A tool call (`arguments`), a tool definition (`description`,
/// `parameters`) or a forced choice, which share the shape
/// `{"type":"function","function":{…}}`.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "function")]
struct Function<F> {
    function: F,
}

#[derive(Debug, Serialize)]
struct WireCall<'a> {
    id: &'a str,
    #[serde(flatten)]
    call: Function<CallBody<'a>>,
}

#[derive(Debug, Serialize)]
struct CallBody<'a> {
    name: &'a str,
    arguments: &'a str,
}

type WireTool<'a> = Function<ToolBody<'a>>;

#[derive(Debug, Serialize)]
struct ToolBody<'a> {
    name: &'a str,
    description: &'a str,
    parameters: Cow<'a, RawValue>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum WireToolChoice<'a> {
    Mode(&'static str),
    Tool(Function<ToolName<'a>>),
}

#[derive(Debug, Serialize)]
struct ToolName<'a> {
    name: &'a str,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseFormat<'a> {
    JsonSchema { json_schema: OutputFormat<'a> },
    JsonObject,
}

/// Builds the request body.
pub(crate) fn build<'a>(
    settings: &'a Settings,
    req: &'a GenerateRequest<'a>,
) -> Result<Body<'a>, LlmError> {
    let mut messages = convert::steps(settings, req.messages)?
        .into_iter()
        .map(|step| message(settings, step))
        .collect::<Result<Vec<_>, _>>()?;
    // `DeepSeek` refuses a conversation where one reply has its reasoning and
    // another lacks it: one written by another model, or by the critique.
    if messages.iter().any(|m| m.reasoning_content.is_some()) {
        for msg in messages.iter_mut().filter(|m| m.role == "assistant") {
            msg.reasoning_content.get_or_insert_default();
        }
    }
    let response_format = match req.structured_output {
        None => None,
        Some(output) => Some(match OutputFormat::new(settings, output)? {
            Some(json_schema) => ResponseFormat::JsonSchema { json_schema },
            None => ResponseFormat::JsonObject,
        }),
    };
    if let Some(text) = convert::object_instruction(settings, req.structured_output) {
        messages.push(text_message("system", text.into()));
    }
    let tool_choice = match req.tool_choice {
        // Without tools `none` is the default, and any choice is an error.
        _ if req.tools.is_empty() => None,
        ToolChoice::None => Some(WireToolChoice::Mode("none")),
        ToolChoice::Required => Some(WireToolChoice::Mode("required")),
        ToolChoice::Tool(name) => Some(WireToolChoice::Tool(Function {
            function: ToolName { name },
        })),
        _ => None,
    };
    let tools = req.tools.iter().map(|tool| Function {
        function: ToolBody {
            name: &tool.name,
            description: &tool.description,
            parameters: schema::parameters(&tool.parameters),
        },
    });
    let effort = settings.effort_for(req);
    let (temperature, top_p) = settings.sampling(effort);
    let cap = settings.max_tokens_for(req);
    let cap_in = |field| cap.filter(|_| settings.max_tokens_field == field);
    Ok(Body {
        model: &settings.model,
        messages,
        tools: tools.collect(),
        tool_choice,
        response_format,
        reasoning_effort: effort,
        max_completion_tokens: cap_in(MaxTokensField::MaxCompletionTokens),
        max_tokens: cap_in(MaxTokensField::MaxTokens),
        temperature,
        top_p,
        stream: true,
        stream_options: StreamOptions {
            include_usage: true,
        },
        extra: &settings.extra_body,
    })
}

fn message<'a>(settings: &Settings, step: Step<'a>) -> Result<WireMessage<'a>, LlmError> {
    Ok(match step {
        Step::Message(msg) if msg.role == Role::Assistant => assistant(settings, msg),
        Step::Message(msg) if msg.parts.is_empty() => {
            let role = match msg.role {
                Role::System => "system",
                _ => "user",
            };
            text_message(role, msg.content.as_str().into())
        }
        Step::Message(msg) => {
            let parts = convert::user_parts(settings, msg)?.into_iter();
            let parts = parts.map(|part| match part {
                Part::Text(text) => WirePart::Text { text },
                Part::Image(url) => WirePart::ImageUrl {
                    image_url: WireImage { url },
                },
            });
            WireMessage {
                role: "user",
                content: Content::Parts(parts.collect()),
                ..WireMessage::default()
            }
        }
        Step::Result { id, content } => WireMessage {
            tool_call_id: Some(id),
            ..text_message("tool", content.into())
        },
        Step::Orphan(orphan) => text_message("user", orphan.to_string().into()),
    })
}

fn text_message<'a>(role: &'static str, text: Text<'a>) -> WireMessage<'a> {
    WireMessage {
        role,
        content: Content::Text(text),
        ..WireMessage::default()
    }
}

/// An assistant turn, with the reasoning this endpoint sent beside it.
fn assistant<'a>(settings: &Settings, msg: &'a Message) -> WireMessage<'a> {
    let call = |call: &'a ToolCall| WireCall {
        id: &call.id,
        call: Function {
            function: CallBody {
                name: &call.name,
                arguments: convert::arguments(call),
            },
        },
    };
    let mut out = WireMessage {
        role: "assistant",
        content: Content::Text(msg.content.as_str().into()),
        tool_calls: msg.tool_calls.iter().map(call).collect(),
        ..WireMessage::default()
    };
    if let Some(stored) = state::decode(settings, STATE, msg) {
        let text = stored.text.map(|t| t.0);
        out.reasoning_details = stored.details;
        match stored.field.as_deref() {
            Some("reasoning_content") => out.reasoning_content = text,
            Some("reasoning") => out.reasoning = text,
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use suada_core::{StructuredOutput, ToolSpec};

    use super::*;
    use crate::{JsonMode, OpenAi, OpenAiBuilder};

    fn raw(v: &Value) -> Box<RawValue> {
        RawValue::from_string(v.to_string()).unwrap()
    }

    fn body(builder: OpenAiBuilder, req: &GenerateRequest<'_>) -> Value {
        let llm = builder.model("m").build().unwrap();
        serde_json::to_value(build(&llm.settings, req).unwrap()).unwrap()
    }

    fn compat() -> OpenAiBuilder {
        OpenAi::compat("t", "http://h/v1")
    }

    #[test]
    fn a_tool_choice_goes_out_only_beside_tools() {
        let msgs = [Message::user("hi")];
        let tools = [ToolSpec::new(
            "lookup",
            "d",
            raw(&json!({"type": "object"})),
        )];
        let choice = |choice| {
            let req = GenerateRequest::new(&msgs).with_tool_choice(choice);
            assert!(body(compat(), &req).get("tool_choice").is_none());
            body(compat(), &req.with_tools(&tools))["tool_choice"].clone()
        };
        assert_eq!(choice(ToolChoice::Auto), Value::Null);
        assert_eq!(choice(ToolChoice::None), "none");
        assert_eq!(choice(ToolChoice::Required), "required");
        assert_eq!(
            choice(ToolChoice::Tool("lookup")),
            json!({"type": "function", "function": {"name": "lookup"}})
        );
    }

    #[test]
    fn the_token_cap_goes_in_the_field_the_endpoint_knows() {
        let msgs = [Message::user("hi")];
        let req = GenerateRequest::new(&msgs);
        let got = body(compat().max_tokens(5), &req);
        assert_eq!(
            (&got["max_tokens"], got.get("max_completion_tokens")),
            (&json!(5), None)
        );
        let field = MaxTokensField::MaxCompletionTokens;
        let got = body(compat().max_tokens(5).max_tokens_field(field), &req);
        assert_eq!(
            (got.get("max_tokens"), &got["max_completion_tokens"]),
            (None, &json!(5))
        );
    }

    #[test]
    fn a_lax_schema_goes_out_strict_only_when_it_can_be() {
        let msgs = [Message::user("hi")];
        let format = |schema: Value| {
            let output = StructuredOutput::new("a b", raw(&schema)).with_strict(true);
            let req = GenerateRequest::new(&msgs).with_structured_output(&output);
            body(compat().json_mode(JsonMode::Schema), &req)["response_format"]["json_schema"]
                .clone()
        };
        let lax = json!({"type": "object", "properties": {"x": {"type": "string"}}});
        let sent = format(lax);
        assert_eq!(
            (&sent["strict"], &sent["name"]),
            (&json!(true), &json!("ab"))
        );
        assert_eq!(sent["schema"]["required"], json!(["x"]));
        let map = json!({"type": "object", "additionalProperties": {"type": "string"}});
        let sent = format(map.clone());
        assert_eq!((&sent["strict"], &sent["schema"]), (&json!(false), &map));
    }
}
