//! Folds Messages API stream events into [`Delta`]s.

use std::borrow::Cow;
use std::collections::VecDeque;

use serde::Deserialize;
use serde_json::value::RawValue;
use suada_core::{Delta, IncompleteKind, LlmError, TokenUsage, ToolCall};
use suada_llm::http::status_error;
use suada_llm::sse::SseEvent;

const PROVIDER: &str = "anthropic";

/// Content blocks one response may index. Far past any real response;
/// it keeps a hostile or corrupt `index` from sizing an allocation.
const MAX_BLOCKS: usize = 1 << 16;

/// Output queued for the consumer.
pub(crate) type Queue = VecDeque<Result<Delta, LlmError>>;

/// One stream event, decoded in a single pass into a flat struct.
///
/// Flat rather than an internally tagged enum: serde buffers a tagged
/// enum's content before choosing the variant, which costs an allocation
/// per field on the hottest path (one event per text chunk) and cannot
/// borrow. Here text borrows from the event data unless it has escapes.
#[derive(Deserialize)]
struct Event<'a> {
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
    #[serde(default)]
    index: usize,
    #[serde(default, borrow)]
    content_block: Option<BlockStart<'a>>,
    #[serde(default, borrow)]
    delta: Option<EventDelta<'a>>,
    #[serde(default)]
    message: Option<MessageStart>,
    #[serde(default)]
    usage: Option<WireUsage>,
    #[serde(default, borrow)]
    error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct MessageStart {
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct BlockStart<'a> {
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default, borrow)]
    input: Option<&'a RawValue>,
}

/// The `delta` of `content_block_delta` (typed chunk) or of
/// `message_delta` (stop reason), which share the field name.
#[derive(Deserialize)]
struct EventDelta<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    text: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    thinking: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    partial_json: Option<Cow<'a, str>>,
    #[serde(default)]
    stop_reason: Option<String>,
}

/// Usage as the API reports it. `message_delta` repeats the counts
/// cumulatively; fields it leaves out keep their `message_start` value.
#[derive(Deserialize, Default, Clone, Copy)]
#[expect(clippy::struct_field_names, reason = "the API's field names")]
struct WireUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
}

impl WireUsage {
    fn update(&mut self, newer: Self) {
        let keep = |old: &mut Option<u64>, new: Option<u64>| {
            if new.is_some() {
                *old = new;
            }
        };
        keep(&mut self.input_tokens, newer.input_tokens);
        keep(&mut self.output_tokens, newer.output_tokens);
        keep(
            &mut self.cache_creation_input_tokens,
            newer.cache_creation_input_tokens,
        );
        keep(
            &mut self.cache_read_input_tokens,
            newer.cache_read_input_tokens,
        );
    }

    /// Prompt tokens include cache writes and reads: the API's
    /// `input_tokens` counts only the uncached tail, so reporting it alone
    /// (as the Go reference does) under-counts a cached prompt.
    fn to_usage(self) -> TokenUsage {
        let prompt = self.input_tokens.unwrap_or(0)
            + self.cache_creation_input_tokens.unwrap_or(0)
            + self.cache_read_input_tokens.unwrap_or(0);
        TokenUsage::new(prompt, self.output_tokens.unwrap_or(0))
    }
}

/// A content block being streamed.
enum Block {
    /// Text or thinking: streamed as it arrives, nothing to keep.
    Streamed,
    ToolUse {
        id: String,
        name: String,
        json: String,
        /// Input deltas have started replacing the start's `input`.
        streaming: bool,
    },
    /// A tool call whose input is not valid JSON at `content_block_stop`.
    /// Dropped if the response was cut, yielded as is otherwise.
    Broken(ToolCall),
    Done,
}

/// Accumulates one response.
pub(crate) struct Accumulator {
    max_tokens: u32,
    blocks: Vec<Block>,
    usage: WireUsage,
    stop_reason: Option<String>,
    finished: bool,
}

impl Accumulator {
    pub(crate) const fn new(max_tokens: u32) -> Self {
        Self {
            max_tokens,
            blocks: Vec::new(),
            usage: WireUsage {
                input_tokens: None,
                output_tokens: None,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            },
            stop_reason: None,
            finished: false,
        }
    }

    /// Whether the response ended (`message_stop` or an error event).
    pub(crate) const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Applies one stream event, queueing what it produces.
    /// Events after the end are ignored.
    pub(crate) fn on_event(&mut self, ev: SseEvent<'_>, out: &mut Queue) {
        if self.finished {
            return;
        }
        let event = match serde_json::from_str::<Event<'_>>(ev.data) {
            Ok(event) => event,
            Err(err) => return self.fail(out, decode_error(err)),
        };
        match event.kind.as_ref() {
            "message_start" => {
                if let Some(u) = event.message.and_then(|m| m.usage) {
                    self.usage.update(u);
                }
            }
            "content_block_start" => {
                if let Some(block) = event.content_block {
                    self.start_block(event.index, block, out);
                }
            }
            "content_block_delta" => {
                if let Some(delta) = event.delta {
                    self.delta(event.index, delta, out);
                }
            }
            "content_block_stop" => self.stop_block(event.index, out),
            "message_delta" => {
                if let Some(reason) = event.delta.and_then(|d| d.stop_reason) {
                    self.stop_reason = Some(reason);
                }
                if let Some(u) = event.usage {
                    self.usage.update(u);
                }
            }
            "message_stop" => self.finish(out),
            "error" => {
                let error = event.error.map_or("{}", RawValue::get);
                let body = format!(r#"{{"error":{error}}}"#);
                let status = status_for(error);
                self.fail(out, status_error(PROVIDER, status, None, body.as_bytes()));
            }
            _ => {} // ping, and event types newer than this adapter
        }
    }

    /// The body ended. Without `message_stop` the response is cut short,
    /// which must not pass for a complete answer.
    pub(crate) fn on_eof(&mut self, out: &mut Queue) {
        if !self.finished {
            self.fail(
                out,
                protocol_error("stream ended before message_stop".into()),
            );
        }
    }

    /// A transport failure mid-stream.
    pub(crate) fn on_error(&mut self, out: &mut Queue, err: LlmError) {
        self.fail(out, err);
    }

    fn start_block(&mut self, index: usize, start: BlockStart<'_>, out: &mut Queue) {
        if index >= MAX_BLOCKS {
            let msg = format!("content block index {index} out of range");
            return self.fail(out, protocol_error(msg));
        }
        let block = match start.kind.as_ref() {
            "tool_use" => Block::ToolUse {
                id: start.id,
                name: start.name,
                // The start carries the full input only when no deltas
                // follow; deltas replace it.
                json: start.input.map(|r| r.get().to_owned()).unwrap_or_default(),
                streaming: false,
            },
            _ => Block::Streamed,
        };
        if index >= self.blocks.len() {
            self.blocks.resize_with(index + 1, || Block::Done);
        }
        if let Some(slot) = self.blocks.get_mut(index) {
            *slot = block;
        }
    }

    fn delta(&mut self, index: usize, delta: EventDelta<'_>, out: &mut Queue) {
        let kind = delta.kind.as_deref().unwrap_or_default();
        match (kind, delta.text, delta.thinking, delta.partial_json) {
            ("text_delta", Some(text), _, _) if !text.is_empty() => {
                out.push_back(Ok(Delta::Text(text.into_owned())));
            }
            ("thinking_delta", _, Some(thinking), _) if !thinking.is_empty() => {
                out.push_back(Ok(Delta::Thought(thinking.into_owned())));
            }
            ("input_json_delta", _, _, Some(partial_json)) => {
                if let Some(Block::ToolUse {
                    json, streaming, ..
                }) = self.blocks.get_mut(index)
                {
                    if !*streaming {
                        // `content_block_start` carried a placeholder `{}`.
                        json.clear();
                        *streaming = true;
                    }
                    json.push_str(&partial_json);
                }
            }
            _ => {}
        }
    }

    /// A tool call is complete at its `content_block_stop`: yield it now so
    /// the loop can start safe tools while the response streams on.
    fn stop_block(&mut self, index: usize, out: &mut Queue) {
        let Some(slot) = self.blocks.get_mut(index) else {
            return;
        };
        let Block::ToolUse { id, name, json, .. } = std::mem::replace(slot, Block::Done) else {
            return;
        };
        let arguments = if json.trim().is_empty() {
            "{}".to_owned()
        } else {
            json
        };
        let call = ToolCall::new(id, name, arguments);
        if serde_json::from_str::<&RawValue>(&call.arguments).is_ok() {
            out.push_back(Ok(Delta::ToolCall(call)));
        } else {
            *slot = Block::Broken(call);
        }
    }

    fn finish(&mut self, out: &mut Queue) {
        self.finished = true;
        let reason = self.stop_reason.take().unwrap_or_default();
        let kind = incomplete_kind(&reason);
        let cut = kind == Some(IncompleteKind::Truncated);
        let mut partial_tool_call = false;
        for block in std::mem::take(&mut self.blocks) {
            match block {
                Block::ToolUse { .. } => partial_tool_call = true,
                Block::Broken(_) if cut => partial_tool_call = true,
                // The model finished and still wrote bad JSON: hand the
                // text over so the tool layer reports it to the model.
                Block::Broken(call) => out.push_back(Ok(Delta::ToolCall(call))),
                Block::Streamed | Block::Done => {}
            }
        }
        out.push_back(Ok(Delta::Usage(self.usage.to_usage())));
        if let Some(kind) = kind {
            out.push_back(Err(LlmError::Incomplete {
                provider: PROVIDER,
                reason,
                kind,
                max_tokens: cut.then_some(self.max_tokens),
                partial_tool_call,
            }));
        }
    }

    /// Ends the response with `err`, after the usage billed so far.
    fn fail(&mut self, out: &mut Queue, err: LlmError) {
        self.finished = true;
        if self.usage.input_tokens.is_some() {
            out.push_back(Ok(Delta::Usage(self.usage.to_usage())));
        }
        out.push_back(Err(err));
    }
}

/// Maps a stop reason onto the neutral classification; `None` is a
/// complete response. `pause_turn` is complete: a server tool asks the
/// caller to continue the turn. No reason at all counts as clean.
fn incomplete_kind(reason: &str) -> Option<IncompleteKind> {
    match reason {
        "" | "end_turn" | "stop_sequence" | "tool_use" | "pause_turn" => None,
        "max_tokens" => Some(IncompleteKind::Truncated),
        "refusal" => Some(IncompleteKind::Blocked),
        _ => Some(IncompleteKind::Other),
    }
}

/// The HTTP status the API documents for an in-stream error type, so a
/// mid-stream `overloaded_error` classifies like a 529 response.
fn status_for(error: &str) -> u16 {
    #[derive(Deserialize)]
    struct Kind<'a> {
        #[serde(rename = "type", borrow)]
        kind: Cow<'a, str>,
    }
    let kind = serde_json::from_str::<Kind<'_>>(error).ok();
    match kind.as_ref().map(|k| k.kind.as_ref()) {
        Some("invalid_request_error") => 400,
        Some("authentication_error") => 401,
        Some("billing_error") => 402,
        Some("permission_error") => 403,
        Some("not_found_error") => 404,
        Some("request_too_large") => 413,
        Some("rate_limit_error") => 429,
        Some("timeout_error") => 504,
        Some("overloaded_error") => 529,
        _ => 500,
    }
}

/// A stream that breaks the documented event protocol.
fn protocol_error(detail: String) -> LlmError {
    LlmError::Transport {
        provider: PROVIDER,
        source: detail.into(),
    }
}

/// An event the API sent that does not decode: a protocol break, so the
/// response cannot be trusted past it.
fn decode_error(err: serde_json::Error) -> LlmError {
    LlmError::Transport {
        provider: PROVIDER,
        source: Box::new(err),
    }
}

#[cfg(test)]
mod tests {
    use suada_llm::sse::SseDecoder;

    use super::*;

    fn run(stream: &str) -> Vec<Result<Delta, LlmError>> {
        let mut acc = Accumulator::new(100);
        let mut dec = SseDecoder::new();
        let mut out = Queue::new();
        dec.push(stream.as_bytes());
        while let Some(ev) = dec.next_event() {
            acc.on_event(ev, &mut out);
        }
        acc.on_eof(&mut out);
        out.into_iter().collect()
    }

    #[test]
    fn a_missing_message_stop_is_an_error() {
        let out = run(concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        ));
        assert!(matches!(&out[0], Ok(Delta::Text(t)) if t == "hi"));
        assert!(matches!(&out[1], Ok(Delta::Usage(u)) if u.prompt_tokens == 3));
        assert!(matches!(&out[2], Err(LlmError::Transport { .. })));
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn invalid_tool_json_on_a_clean_stop_is_handed_over() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"n\",\"input\":{}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{bad\"}}\n\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":2}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        assert!(matches!(&out[0], Ok(Delta::ToolCall(c)) if c.arguments == "{bad"));
        assert!(matches!(&out[1], Ok(Delta::Usage(u)) if u.completion_tokens == 2));
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn an_absurd_block_index_fails_without_allocating() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":1000000000000,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        assert!(
            matches!(&out[..], [Err(LlmError::Transport { source, .. })] if source.to_string().contains("out of range")),
            "{out:?}"
        );
    }

    #[test]
    fn in_stream_errors_map_to_documented_statuses() {
        assert_eq!(
            status_for(r#"{"type":"overloaded_error","message":"x"}"#),
            529
        );
        assert_eq!(status_for(r#"{"type":"rate_limit_error"}"#), 429);
        assert_eq!(status_for(r#"{"type":"brand_new_error"}"#), 500);
        assert_eq!(status_for("not json"), 500);
    }
}
