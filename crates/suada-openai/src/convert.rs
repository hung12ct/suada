//! What both APIs need done to a conversation before it can be sent.

use std::borrow::Cow;
use std::fmt;

use base64::display::Base64Display;
use base64::engine::general_purpose::STANDARD;
use serde::{Serialize, Serializer};
use suada_core::{
    ContentPart, INTERRUPTED_TOOL_RESULT, ImagePart, ImageSource, LlmError, Message, Role, ToolCall,
};

use crate::config::{JsonMode, Settings};

/// One step of the conversation, in the order to send it.
#[derive(Debug)]
pub(crate) enum Step<'a> {
    /// A system, user or assistant message with something in it.
    Message(&'a Message),
    /// The result of a call of the last assistant step.
    Result { id: &'a str, content: &'a str },
    /// A tool result with no open call to answer, sent as user text.
    Orphan(OrphanResult<'a>),
}

/// The conversation as both APIs accept it: every tool call answered right
/// after the turn that made it, and nothing else in between.
///
/// A call that never got a result is answered as interrupted. A result with
/// no open call (its turn was trimmed away, or it is a second answer) would
/// fail every later request of the session, so it becomes text. That text,
/// or a system message, waits for the last result of the turn it arrives in.
/// Messages with nothing in them are left out.
pub(crate) fn steps<'a>(
    settings: &Settings,
    messages: &'a [Message],
) -> Result<Vec<Step<'a>>, LlmError> {
    let mut steps = Steps {
        out: Vec::with_capacity(messages.len()),
        open: Vec::new(),
        held: Vec::new(),
    };
    for msg in messages {
        if !msg.parts.is_empty() && msg.role != Role::User {
            let detail = format!(
                "{} message carries {} media parts, which this API accepts only on user messages",
                msg.role,
                msg.parts.len()
            );
            return Err(unrenderable(settings, detail));
        }
        let empty = msg.content.is_empty() && msg.parts.is_empty() && msg.tool_calls.is_empty();
        if !empty || msg.role == Role::Tool {
            steps.push(msg);
        }
    }
    steps.close_turn();
    Ok(steps.out)
}

struct Steps<'a> {
    out: Vec<Step<'a>>,
    /// Calls of the last assistant turn still waiting for a result.
    open: Vec<&'a ToolCall>,
    /// What arrived among those results and waits for the last of them.
    held: Vec<Step<'a>>,
}

impl<'a> Steps<'a> {
    fn push(&mut self, msg: &'a Message) {
        match msg.role {
            Role::System => self.aside(Step::Message(msg)),
            Role::User => {
                self.close_turn();
                self.out.push(Step::Message(msg));
            }
            Role::Assistant => {
                self.close_turn();
                self.out.push(Step::Message(msg));
                self.open.extend(&msg.tool_calls);
            }
            Role::Tool => self.result(msg),
        }
    }

    /// Adds what may not stand between a turn and its results.
    fn aside(&mut self, step: Step<'a>) {
        if self.open.is_empty() {
            self.out.push(step);
        } else {
            self.held.push(step);
        }
    }

    fn result(&mut self, msg: &'a Message) {
        let id = msg.tool_call_id.as_deref().unwrap_or_default();
        let content = msg.content.as_str();
        let Some(at) = self.open.iter().position(|call| call.id == id) else {
            return self.aside(Step::Orphan(OrphanResult {
                id,
                is_error: msg.is_error,
                content,
            }));
        };
        self.open.remove(at);
        self.out.push(Step::Result { id, content });
        if self.open.is_empty() {
            self.close_turn();
        }
    }

    /// Answers what is still open and releases the held messages.
    fn close_turn(&mut self) {
        let interrupted = self.open.drain(..).map(|call| Step::Result {
            id: &call.id,
            content: INTERRUPTED_TOOL_RESULT,
        });
        self.out.extend(interrupted);
        self.out.append(&mut self.held);
    }
}

/// The text an orphan tool result is sent as.
#[derive(Debug)]
pub(crate) struct OrphanResult<'a> {
    id: &'a str,
    is_error: bool,
    content: &'a str,
}

impl fmt::Display for OrphanResult<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = if self.is_error { "error" } else { "result" };
        write!(
            f,
            "[Tool {what} for call {}, whose call is no longer in this conversation]\n{}",
            self.id, self.content
        )
    }
}

/// One piece of a user message with media, in neither API's shape yet.
#[derive(Debug)]
pub(crate) enum Part<'a> {
    Text(&'a str),
    Image(ImageUrl<'a>),
}

/// The pieces of a user message: its text as a caption, then its parts.
pub(crate) fn user_parts<'a>(
    settings: &Settings,
    msg: &'a Message,
) -> Result<Vec<Part<'a>>, LlmError> {
    let mut out = Vec::with_capacity(msg.parts.len() + 1);
    let text = |out: &mut Vec<_>, text: &'a str| {
        if !text.is_empty() {
            out.push(Part::Text(text));
        }
    };
    text(&mut out, &msg.content);
    for (i, part) in msg.parts.iter().enumerate() {
        match part {
            ContentPart::Text { text: t } => text(&mut out, t),
            ContentPart::Image(image) => out.push(Part::Image(ImageUrl(image))),
            _ => {
                let detail = format!("part {i} has an unsupported type");
                return Err(unrenderable(settings, detail));
            }
        }
        if let Some(Part::Image(ImageUrl(image))) = out.last()
            && !matches!(image.source, ImageSource::Url(_) | ImageSource::Data(_))
        {
            let detail = format!("part {i} has an unsupported image source");
            return Err(unrenderable(settings, detail));
        }
    }
    if out.is_empty() {
        let detail = format!("{} parts produced no renderable content", msg.parts.len());
        return Err(unrenderable(settings, detail));
    }
    Ok(out)
}

/// An image as the URL both APIs take: its own, or its bytes as a `data:`
/// URI, encoded straight into the request body.
#[derive(Debug)]
pub(crate) struct ImageUrl<'a>(&'a ImagePart);

impl fmt::Display for ImageUrl<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0.source {
            ImageSource::Url(url) => f.write_str(url),
            ImageSource::Data(bytes) => {
                let data = Base64Display::new(bytes, &STANDARD);
                write!(f, "data:{};base64,{data}", self.0.media_type())
            }
            // `user_parts` lets no other source through.
            _ => Ok(()),
        }
    }
}

impl Serialize for ImageUrl<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

fn unrenderable(settings: &Settings, detail: String) -> LlmError {
    LlmError::UnrenderablePart {
        provider: settings.provider.clone(),
        detail,
    }
}

/// A call's arguments as sent back: what the model wrote, or `{}` for a
/// call stored with none.
pub(crate) fn arguments(call: &ToolCall) -> &str {
    if call.arguments.trim().is_empty() {
        "{}"
    } else {
        &call.arguments
    }
}

/// The instruction that carries the schema under [`JsonMode::Object`], to go
/// last in the conversation, where models follow it best. Endpoints with
/// this mode commonly reject a request that never says "JSON".
pub(crate) fn object_instruction(
    settings: &Settings,
    output: Option<&suada_core::StructuredOutput>,
) -> Option<String> {
    let output = output.filter(|_| settings.json_mode == JsonMode::Object)?;
    let description = output.description.as_deref().unwrap_or_default();
    let mut text = format!(
        "Reply with a single JSON object and nothing else: no prose, no code fence.\n\
         It must validate against this JSON Schema:\n{}",
        output.schema.get()
    );
    if !description.is_empty() {
        text.push_str("\nThe object represents: ");
        text.push_str(description);
    }
    if output.strict {
        text.push_str("\nDo not emit any property the schema does not declare.");
    }
    Some(text)
}

/// Text that is borrowed when the conversation holds it and built when it
/// does not.
pub(crate) type Text<'a> = Cow<'a, str>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OpenAi;

    fn order(messages: &[Message]) -> Vec<String> {
        let settings = OpenAi::compat("t", "http://h/v1").model("m").build();
        steps(&settings.unwrap().settings, messages)
            .unwrap()
            .iter()
            .map(|step| match step {
                Step::Message(m) => format!("{}:{}", m.role, m.content),
                Step::Result { id, content } => format!("{id}={content}"),
                Step::Orphan(o) => format!("orphan:{}", o.id),
            })
            .collect()
    }

    fn calls(ids: &[&str]) -> Message {
        let calls = ids.iter().map(|id| ToolCall::new(*id, "t", "{}"));
        Message::assistant_tool_calls("", calls.collect())
    }

    #[test]
    fn results_follow_their_turn_and_nothing_comes_between() {
        let msgs = [
            Message::user("u"),
            calls(&["a", "b"]),
            Message::tool_result("a", "1"),
            Message::system("note"),
            Message::tool_result("b", "2"),
            Message::assistant("done"),
        ];
        let want = [
            "user:u",
            "assistant:",
            "a=1",
            "b=2",
            "system:note",
            "assistant:done",
        ];
        assert_eq!(order(&msgs), want);
    }

    #[test]
    fn unanswered_calls_are_answered_as_interrupted() {
        let msgs = [
            calls(&["a", "b"]),
            Message::tool_result("b", "2"),
            Message::user("never mind"),
            calls(&["c"]),
        ];
        let cancelled = |id: &str| format!("{id}={INTERRUPTED_TOOL_RESULT}");
        assert_eq!(
            order(&msgs),
            [
                "assistant:",
                "b=2",
                &cancelled("a"),
                "user:never mind",
                "assistant:",
                &cancelled("c"),
            ]
        );
    }

    #[test]
    fn results_without_an_open_call_become_text() {
        let msgs = [
            Message::tool_result("gone", "x"),
            Message::user("u"),
            calls(&["a", "b"]),
            Message::tool_result("a", "1"),
            Message::tool_result("a", "again"),
            Message::tool_result("b", "2"),
        ];
        assert_eq!(
            order(&msgs),
            [
                "orphan:gone",
                "user:u",
                "assistant:",
                "a=1",
                "b=2",
                "orphan:a"
            ]
        );
    }

    #[test]
    fn empty_messages_are_left_out() {
        let msgs = [Message::system(""), Message::user("u"), calls(&[])];
        assert_eq!(order(&msgs), ["user:u"]);
    }
}
