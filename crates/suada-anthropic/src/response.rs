//! Folds Messages API stream events into [`Delta`]s.

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::value::RawValue;
use suada_core::{Delta, IncompleteKind, LlmError, TokenUsage, ToolCall};
use suada_llm::call::{Decode, Queue, cut_short, undecodable};
use suada_llm::http::status_error;
use suada_llm::sse::SseEvent;

use crate::PROVIDER;
use crate::binding::Fingerprint;
use crate::state::{self, Recorded};

/// Content blocks one response may index. Far past any real response;
/// it keeps a hostile or corrupt `index` from sizing an allocation.
const MAX_BLOCKS: usize = 1 << 16;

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
    #[serde(default, borrow)]
    text: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    thinking: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    signature: Option<Cow<'a, str>>,
    /// `redacted_thinking`: the encrypted reasoning.
    #[serde(default, borrow)]
    data: Option<Cow<'a, str>>,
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
    #[serde(default, borrow)]
    signature: Option<Cow<'a, str>>,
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
        let read = self.cache_read_input_tokens.unwrap_or(0);
        let write = self.cache_creation_input_tokens.unwrap_or(0);
        let prompt = self.input_tokens.unwrap_or(0) + write + read;
        TokenUsage::new(prompt, self.output_tokens.unwrap_or(0)).with_cache(read, write)
    }
}

/// A content block being streamed. Text and thinking stream out as they
/// arrive and are also kept, for the provider state.
enum Block {
    Text(String),
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking(String),
    ToolUse {
        id: String,
        name: String,
        json: String,
        /// Input deltas have started replacing the start's `input`.
        streaming: bool,
    },
    /// A tool call yielded at its `content_block_stop`, by ID.
    Called(String),
    /// A tool call whose input is not valid JSON at `content_block_stop`.
    /// Dropped if the response was cut, yielded as is otherwise.
    Broken(ToolCall),
    /// A block type this adapter does not handle, or an unused index.
    Other,
}

impl Block {
    /// The record of this block in the provider state. `cut` drops what
    /// [`Accumulator::finish`] drops.
    fn recorded(&self, cut: bool) -> Option<Recorded<'_>> {
        Some(match self {
            Self::Text(text) => Recorded::Text { text },
            // Cut before its signature came: the API refuses it back.
            Self::Thinking { signature, .. } if signature.is_empty() => return None,
            Self::Thinking {
                thinking,
                signature,
            } => Recorded::Thinking {
                thinking,
                signature,
            },
            Self::RedactedThinking(data) => Recorded::RedactedThinking { data },
            Self::Called(id) => Recorded::ToolUse { id },
            Self::Broken(call) if !cut => Recorded::ToolUse { id: &call.id },
            Self::ToolUse { .. } | Self::Broken(_) | Self::Other => return None,
        })
    }
}

/// Accumulates one response.
pub(crate) struct Accumulator {
    max_tokens: u32,
    /// The request's, kept with the thinking it produced.
    prefix: Fingerprint,
    /// The request was resent without the thinking the API refused.
    restart: bool,
    blocks: Vec<Block>,
    usage: WireUsage,
    stop_reason: Option<String>,
    finished: bool,
}

impl Decode for Accumulator {
    /// Whether the response ended (`message_stop` or an error event).
    fn is_finished(&self) -> bool {
        self.finished
    }

    /// Applies one stream event, queueing what it produces.
    /// Events after the end are ignored.
    fn on_event(&mut self, ev: SseEvent<'_>, out: &mut Queue) {
        if self.finished {
            return;
        }
        let event = match serde_json::from_str::<Event<'_>>(ev.data) {
            Ok(event) => event,
            // A type newer than this adapter may reuse a field name with
            // another shape (`"message": "…"`); only a type read here
            // that does not decode is a protocol break. The second parse
            // runs on this error path only.
            Err(_) if !is_known(ev.data) => return,
            Err(err) => return self.fail(out, undecodable(PROVIDER, err)),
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
    fn on_eof(&mut self, out: &mut Queue) {
        if !self.finished {
            self.fail(out, cut_short(PROVIDER, "stream ended before message_stop"));
        }
    }

    /// A transport failure mid-stream.
    fn on_error(&mut self, err: LlmError, out: &mut Queue) {
        self.fail(out, err);
    }
}

impl Accumulator {
    pub(crate) const fn new(max_tokens: u32, prefix: Fingerprint) -> Self {
        Self {
            max_tokens,
            prefix,
            restart: false,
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

    /// For a request resent without the thinking the API refused.
    pub(crate) const fn restarted(max_tokens: u32, prefix: Fingerprint) -> Self {
        let mut this = Self::new(max_tokens, prefix);
        this.restart = true;
        this
    }

    fn start_block(&mut self, index: usize, start: BlockStart<'_>, out: &mut Queue) {
        if index >= MAX_BLOCKS {
            let msg = format!("content block index {index} out of range");
            return self.fail(out, undecodable(PROVIDER, msg));
        }
        let owned = |s: Option<Cow<'_, str>>| s.map(Cow::into_owned).unwrap_or_default();
        let block = match start.kind.as_ref() {
            "text" => Block::Text(owned(start.text)),
            "thinking" => Block::Thinking {
                thinking: owned(start.thinking),
                signature: owned(start.signature),
            },
            "redacted_thinking" => Block::RedactedThinking(owned(start.data)),
            "tool_use" => Block::ToolUse {
                id: start.id,
                name: start.name,
                // The start carries the full input only when no deltas
                // follow; deltas replace it.
                json: start.input.map(|r| r.get().to_owned()).unwrap_or_default(),
                streaming: false,
            },
            _ => Block::Other,
        };
        if index >= self.blocks.len() {
            self.blocks.resize_with(index + 1, || Block::Other);
        }
        if let Some(slot) = self.blocks.get_mut(index) {
            *slot = block;
        }
    }

    fn delta(&mut self, index: usize, delta: EventDelta<'_>, out: &mut Queue) {
        let block = self.blocks.get_mut(index);
        match (delta.kind.as_deref().unwrap_or_default(), block) {
            ("text_delta", block) => {
                let Some(text) = delta.text.filter(|t| !t.is_empty()) else {
                    return;
                };
                if let Some(Block::Text(kept)) = block {
                    kept.push_str(&text);
                }
                out.push_back(Ok(Delta::Text(text.into_owned())));
            }
            ("thinking_delta", block) => {
                let Some(text) = delta.thinking.filter(|t| !t.is_empty()) else {
                    return;
                };
                if let Some(Block::Thinking { thinking, .. }) = block {
                    thinking.push_str(&text);
                }
                out.push_back(Ok(Delta::Thought(text.into_owned())));
            }
            ("signature_delta", Some(Block::Thinking { signature, .. })) => {
                signature.push_str(delta.signature.as_deref().unwrap_or_default());
            }
            (
                "input_json_delta",
                Some(Block::ToolUse {
                    json, streaming, ..
                }),
            ) => {
                if !*streaming {
                    // `content_block_start` carried a placeholder `{}`.
                    json.clear();
                    *streaming = true;
                }
                json.push_str(delta.partial_json.as_deref().unwrap_or_default());
            }
            _ => {}
        }
    }

    /// A tool call is complete at its `content_block_stop`: yield it now so
    /// the loop can start safe tools while the response streams on.
    fn stop_block(&mut self, index: usize, out: &mut Queue) {
        // Only tool calls finish at their stop; text and thinking stay.
        let Some(slot @ Block::ToolUse { .. }) = self.blocks.get_mut(index) else {
            return;
        };
        let Block::ToolUse { id, name, json, .. } = std::mem::replace(slot, Block::Other) else {
            return;
        };
        let arguments = if json.trim().is_empty() {
            "{}".to_owned()
        } else {
            json
        };
        let call = ToolCall::new(id, name, arguments);
        if serde_json::from_str::<&RawValue>(&call.arguments).is_ok() {
            *slot = Block::Called(call.id.clone());
            out.push_back(Ok(Delta::ToolCall(call)));
        } else {
            *slot = Block::Broken(call);
        }
    }

    fn finish(&mut self, out: &mut Queue) {
        self.finished = true;
        let reason = self.stop_reason.take().unwrap_or_default();
        let kind = incomplete_kind(&reason);
        // Both stop mid-output, so an open tool call is a fragment.
        let cut = matches!(
            kind,
            Some(IncompleteKind::Truncated | IncompleteKind::ContextWindow)
        );
        let prefix = Recorded::Prefix { data: self.prefix };
        let blocks = self.blocks.iter().filter_map(|b| b.recorded(cut));
        let restart = self.restart.then_some(Recorded::Restart);
        let recorded: Vec<_> = restart.into_iter().chain(blocks).chain([prefix]).collect();
        let state = state::encode(&recorded);
        drop(recorded);
        let mut partial_tool_call = false;
        for block in std::mem::take(&mut self.blocks) {
            match block {
                Block::ToolUse { .. } => partial_tool_call = true,
                Block::Broken(_) if cut => partial_tool_call = true,
                // The model finished and still wrote bad JSON: hand the
                // text over so the tool layer reports it to the model.
                Block::Broken(call) => out.push_back(Ok(Delta::ToolCall(call))),
                _ => {}
            }
        }
        if let Some(state) = state {
            out.push_back(Ok(Delta::ProviderState(state)));
        }
        out.push_back(Ok(Delta::Usage(self.usage.to_usage())));
        if let Some(kind) = kind {
            out.push_back(Err(LlmError::Incomplete {
                provider: PROVIDER.into(),
                reason,
                kind,
                max_tokens: (kind == IncompleteKind::Truncated).then_some(self.max_tokens),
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
///
/// Server-tool blocks (`server_tool_use`, `*_tool_result`) are not kept in
/// the response state, which is harmless only while this adapter sends no
/// server tools: supporting them means keeping those blocks, so a paused
/// turn can be continued.
fn incomplete_kind(reason: &str) -> Option<IncompleteKind> {
    match reason {
        "" | "end_turn" | "stop_sequence" | "tool_use" | "pause_turn" => None,
        "max_tokens" => Some(IncompleteKind::Truncated),
        "model_context_window_exceeded" => Some(IncompleteKind::ContextWindow),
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

/// The event types [`Accumulator::on_event`] reads; any other is skipped
/// whatever its shape. An event with no readable `type` counts as known:
/// it is broken, not new.
fn is_known(data: &str) -> bool {
    #[derive(Deserialize)]
    struct Kind<'a> {
        #[serde(rename = "type", borrow)]
        kind: Cow<'a, str>,
    }
    serde_json::from_str::<Kind<'_>>(data).map_or(true, |k| {
        matches!(
            k.kind.as_ref(),
            "message_start"
                | "content_block_start"
                | "content_block_delta"
                | "content_block_stop"
                | "message_delta"
                | "message_stop"
                | "error"
        )
    })
}

#[cfg(test)]
mod tests {
    use suada_llm::sse::SseDecoder;

    use super::*;

    fn run(stream: &str) -> Vec<Result<Delta, LlmError>> {
        let mut acc = Accumulator::new(
            100,
            crate::binding::PrefixHasher::new::<()>(&[]).fingerprint(),
        );
        let mut dec = SseDecoder::new();
        let mut out = Queue::new();
        dec.push(stream.as_bytes()).unwrap();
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
            matches!(&out[..], [Err(err @ LlmError::Protocol { source, .. })] if source.to_string().contains("out of range") && !err.is_transient()),
            "{out:?}"
        );
    }

    #[test]
    fn a_full_context_window_is_its_own_kind_and_drops_the_cut_call() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"n\",\"input\":{}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"a\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"model_context_window_exceeded\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        let err = out.last().unwrap().as_ref().unwrap_err();
        assert!(
            matches!(
                err,
                LlmError::Incomplete {
                    kind: IncompleteKind::ContextWindow,
                    max_tokens: None,
                    partial_tool_call: true,
                    ..
                }
            ),
            "{out:?}"
        );
        assert!(!out.iter().any(|d| matches!(d, Ok(Delta::ToolCall(_)))));
    }

    #[test]
    fn a_newer_event_type_of_any_shape_is_skipped() {
        let out = run(concat!(
            "data: {\"type\":\"status\",\"message\":\"Processing\",\"index\":\"x\"}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        assert!(
            matches!(&out[0], Ok(Delta::Text(t)) if t == "hi"),
            "{out:?}"
        );
        assert!(out.iter().all(Result::is_ok), "{out:?}");
    }

    #[test]
    fn a_known_event_that_does_not_decode_is_a_protocol_error() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":\"zero\"}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        assert!(
            matches!(&out[..], [Err(err @ LlmError::Protocol { .. })] if !err.is_transient()),
            "{out:?}"
        );
        let garbage = run("data: not json\n\n");
        assert!(
            matches!(&garbage[..], [Err(LlmError::Protocol { .. })]),
            "{garbage:?}"
        );
    }

    #[test]
    fn a_cut_tool_call_is_left_out_of_the_state() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"s\"}}\n\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"n\",\"input\":{}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"a\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        let Some(Ok(Delta::ProviderState(state))) = out.first() else {
            panic!("{out:?}");
        };
        assert_eq!(
            std::str::from_utf8(&state.data).unwrap(),
            r#"[{"type":"thinking","thinking":"","signature":"s"},{"type":"prefix","data":"c67b627c04675b2d969eaa0a2569e80f"}]"#
        );
        assert!(matches!(
            out.last(),
            Some(Err(LlmError::Incomplete {
                partial_tool_call: true,
                ..
            }))
        ));
    }

    #[test]
    fn thinking_cut_before_its_signature_leaves_no_state() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Let me\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        assert!(!out.iter().any(|d| matches!(d, Ok(Delta::ProviderState(_)))));
    }

    #[test]
    fn a_reply_without_thinking_leaves_no_state() {
        let out = run(concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        assert!(!out.iter().any(|d| matches!(d, Ok(Delta::ProviderState(_)))));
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
