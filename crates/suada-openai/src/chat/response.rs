//! Folds `chat.completion.chunk` events into [`Delta`]s.

use std::collections::HashSet;

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use suada_core::{Delta, GenerateRequest, IncompleteKind, LlmError, TokenUsage, ToolCall};
use suada_llm::call::{Decode, Queue, cut_short, undecodable};
use suada_llm::sse::SseEvent;

use crate::config::Settings;
use crate::error;
use crate::state::Written;
use crate::wire::{CacheDetails, Charge, Str, is_json, push_text, text, tool_call};

#[derive(Deserialize)]
struct Chunk<'a> {
    #[serde(default, borrow)]
    choices: Option<Vec<Choice<'a>>>,
    #[serde(default)]
    usage: Option<WireUsage>,
    /// A failure after the HTTP 200, in place of a choice or beside one.
    #[serde(default, borrow)]
    error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct Choice<'a> {
    #[serde(default, borrow)]
    delta: Option<WireDelta<'a>>,
    #[serde(default, borrow)]
    finish_reason: Option<Str<'a>>,
}

#[derive(Deserialize)]
struct WireDelta<'a> {
    #[serde(default, borrow)]
    content: Option<Str<'a>>,
    #[serde(default, borrow)]
    refusal: Option<Str<'a>>,
    /// Reasoning text: `OpenRouter`, Groq and current vLLM.
    #[serde(default, borrow)]
    reasoning: Option<Str<'a>>,
    /// Reasoning text: `DeepSeek` and older vLLM.
    #[serde(default, borrow)]
    reasoning_content: Option<Str<'a>>,
    /// Reasoning in pieces, signatures included: `OpenRouter`.
    #[serde(default)]
    reasoning_details: Option<Vec<Map<String, Value>>>,
    #[serde(default, borrow)]
    tool_calls: Option<Vec<Fragment<'a>>>,
}

/// A piece of a tool call.
#[derive(Deserialize)]
struct Fragment<'a> {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default, borrow)]
    id: Option<Str<'a>>,
    #[serde(default, borrow)]
    function: Option<FunctionPiece<'a>>,
}

#[derive(Deserialize)]
struct FunctionPiece<'a> {
    #[serde(default, borrow)]
    name: Option<Str<'a>>,
    #[serde(default, borrow)]
    arguments: Option<Str<'a>>,
}

/// Usage, cumulative when an endpoint repeats it on every chunk.
#[derive(Deserialize, Clone, Copy)]
struct WireUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    prompt_tokens_details: Option<CacheDetails>,
    #[serde(flatten)]
    charge: Charge,
}

impl WireUsage {
    fn to_usage(self) -> TokenUsage {
        let (read, write) = CacheDetails::split(self.prompt_tokens_details);
        TokenUsage::new(
            self.prompt_tokens.unwrap_or(0),
            self.completion_tokens.unwrap_or(0),
        )
        .with_cache(read, write)
        .with_cost_usd(self.charge.usd())
    }
}

/// A tool call being streamed.
struct OpenCall {
    index: usize,
    id: String,
    name: String,
    arguments: String,
}

impl OpenCall {
    /// Whether a piece at this call's index starts another call. Some
    /// endpoints number every call 0, or none, and tell them apart by ID;
    /// some send no ID either, but then each call whole.
    fn is_before(&self, id: &str, name: &str, arguments: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        if !id.is_empty() && !self.id.is_empty() {
            return id != self.id;
        }
        !arguments.is_empty() && self.arguments.ends_with('}') && is_json(&self.arguments)
    }
}

/// Accumulates one response.
pub(crate) struct Accumulator<'a> {
    settings: &'a Settings,
    max_tokens: Option<u32>,
    /// Calls not yielded yet, in order.
    open: Vec<OpenCall>,
    /// IDs given to this reply's calls, and the index each came under.
    ids: HashSet<String>,
    yielded: Vec<usize>,
    /// Plain reasoning text, and the field it came in.
    reasoning: String,
    reasoning_field: Option<&'static str>,
    reasoning_details: Vec<Map<String, Value>>,
    refused: bool,
    usage: Option<WireUsage>,
    finish_reason: Option<String>,
    finished: bool,
}

impl Decode for Accumulator<'_> {
    fn is_finished(&self) -> bool {
        self.finished
    }

    fn on_event(&mut self, event: SseEvent<'_>, out: &mut Queue) {
        let data = event.data.trim();
        if data == "[DONE]" {
            return self.finish(out);
        }
        let chunk = match serde_json::from_str::<Chunk<'_>>(data) {
            Ok(chunk) => chunk,
            Err(err) => {
                let err = undecodable(self.settings.provider.clone(), err);
                return self.fail(err, out);
            }
        };
        if chunk.usage.is_some() {
            self.usage = chunk.usage;
        }
        // One choice was asked for, so one comes.
        if let Some(choice) = chunk.choices.into_iter().flatten().next() {
            if let Some(delta) = choice.delta {
                self.delta(delta, out);
            }
            if let Some(reason) = choice.finish_reason {
                // Every call is whole by now; the usage may be a while.
                if matches!(&*reason, "stop" | "tool_calls") && !self.refused {
                    self.flush(false, out);
                }
                self.finish_reason = Some(reason.0.into_owned());
            }
        }
        if self.finished {
            return;
        }
        if let Some(raw) = chunk.error {
            let err = error::in_stream(self.settings.provider.clone(), raw.get());
            self.fail(err, out);
        }
    }

    /// Some endpoints close the body without `[DONE]`; the finish reason
    /// already said the answer was whole. Without either it was cut.
    fn on_eof(&mut self, out: &mut Queue) {
        if self.finish_reason.is_some() {
            return self.finish(out);
        }
        let provider = self.settings.provider.clone();
        self.fail(cut_short(provider, "stream ended before [DONE]"), out);
    }

    fn on_error(&mut self, err: LlmError, out: &mut Queue) {
        self.fail(err, out);
    }
}

impl<'a> Accumulator<'a> {
    pub(crate) fn new(settings: &'a Settings, req: &GenerateRequest<'_>) -> Self {
        Self {
            settings,
            max_tokens: settings.max_tokens_for(req),
            open: Vec::new(),
            ids: HashSet::new(),
            yielded: Vec::new(),
            reasoning: String::new(),
            reasoning_field: None,
            reasoning_details: Vec::new(),
            refused: false,
            usage: None,
            finish_reason: None,
            finished: false,
        }
    }

    fn delta(&mut self, delta: WireDelta<'_>, out: &mut Queue) {
        for piece in delta.reasoning_details.into_iter().flatten() {
            merge_detail(&mut self.reasoning_details, piece);
        }
        for (field, piece) in [
            ("reasoning_content", delta.reasoning_content),
            ("reasoning", delta.reasoning),
        ] {
            // An endpoint between the two names may send the text twice.
            let wanted = self.reasoning_field.is_none_or(|f| f == field);
            if let Some(piece) = piece.filter(|p| wanted && !p.is_empty()) {
                self.reasoning_field = Some(field);
                self.reasoning.push_str(&piece);
                push_text(out, Some(piece), Delta::Thought);
            }
        }
        push_text(out, delta.content, Delta::Text);
        self.refused |= delta.refusal.as_ref().is_some_and(|r| !r.is_empty());
        // What the model says instead of an answer; the user should see it.
        push_text(out, delta.refusal, Delta::Text);
        for fragment in delta.tool_calls.into_iter().flatten() {
            self.fragment(&fragment, out);
        }
    }

    /// Adds a piece of a tool call, opening the call with its first one.
    fn fragment(&mut self, fragment: &Fragment<'_>, out: &mut Queue) {
        let id = text(fragment.id.as_ref());
        let function = fragment.function.as_ref();
        let name = text(function.and_then(|f| f.name.as_ref()));
        let arguments = text(function.and_then(|f| f.arguments.as_ref()));
        // Endpoints that leave the index out mean the call in progress.
        let index = fragment
            .index
            .or_else(|| self.open.last().map(|c| c.index))
            .unwrap_or(0);
        let found = self
            .open
            .iter()
            .rposition(|c| c.index == index)
            .filter(|&at| {
                !self
                    .open
                    .get(at)
                    .is_some_and(|c| c.is_before(id, name, arguments))
            });
        if found.is_none() {
            // Nothing to open a call with, or a last word on one already
            // yielded.
            let again = self.yielded.contains(&index) && self.ids.contains(id);
            if name.is_empty() && (id.is_empty() || again) || again && arguments.is_empty() {
                return;
            }
        }
        let at = found.unwrap_or_else(|| {
            self.yield_complete(out);
            self.open.push(OpenCall {
                index,
                id: String::new(),
                name: String::new(),
                arguments: String::new(),
            });
            self.open.len() - 1
        });
        let Some(call) = self.open.get_mut(at) else {
            return;
        };
        if call.id.is_empty() {
            id.clone_into(&mut call.id);
        }
        // Sent once, or repeated on every piece.
        if call.name != name {
            call.name.push_str(name);
        }
        call.arguments.push_str(arguments);
    }

    /// Yields the calls before a new one that are whole, so the loop can
    /// start them while the response streams on. Stops at one that is not
    /// yet JSON: an endpoint may interleave its calls, and they are yielded
    /// in the order the model made them.
    fn yield_complete(&mut self, out: &mut Queue) {
        let whole = self.open.iter().take_while(|c| is_json(&c.arguments));
        let whole = whole.count();
        for call in self.open.drain(..whole).collect::<Vec<_>>() {
            self.yield_call(call, out);
        }
    }

    /// Yields the calls still open; if the response was `cut`, not one the
    /// cap fell inside, and says whether there was any. A model that
    /// finished and still wrote bad JSON gets it back from the tool layer.
    fn flush(&mut self, cut: bool, out: &mut Queue) -> bool {
        let mut partial = false;
        for call in std::mem::take(&mut self.open) {
            if cut && !is_json(&call.arguments) {
                partial = true;
            } else {
                self.yield_call(call, out);
            }
        }
        partial
    }

    /// Yields a finished call. One without a name cannot be run, and once
    /// stored would fail every later request, so it fails this one.
    fn yield_call(&mut self, call: OpenCall, out: &mut Queue) {
        if self.finished {
            return;
        }
        if call.name.is_empty() {
            let provider = self.settings.provider.clone();
            return self.fail(undecodable(provider, "a tool call without a name"), out);
        }
        self.yielded.push(call.index);
        let call = self.complete(call);
        out.push_back(Ok(Delta::ToolCall(call)));
    }

    /// The finished call. Some endpoints send no ID, or one ID twice, and a
    /// result can only be matched to a call by it. The replacement is random,
    /// so it repeats no ID of an earlier turn either.
    fn complete(&mut self, call: OpenCall) -> ToolCall {
        let mut id = call.id;
        if id.is_empty() || self.ids.contains(&id) {
            id = format!("call_{:016x}", fastrand::u64(..));
        }
        self.ids.insert(id.clone());
        tool_call(id, call.name, call.arguments)
    }

    fn finish(&mut self, out: &mut Queue) {
        let reason = self.finish_reason.take().unwrap_or_default();
        // DeepSeek's words for an answer its own capacity cut off.
        if matches!(&*reason, "insufficient_system_resource" | "aborted") {
            let provider = self.settings.provider.clone();
            let err = cut_short(provider, "the endpoint gave up on the response midway");
            return self.fail(err, out);
        }
        let incomplete = if self.refused {
            Some((IncompleteKind::Blocked, "refusal".to_owned()))
        } else {
            incomplete_kind(&reason).map(|kind| (kind, reason))
        };
        let cut = matches!(incomplete, Some((IncompleteKind::Truncated, _)));
        let partial_tool_call = self.flush(cut, out);
        if self.finished {
            return;
        }
        self.finished = true;
        out.extend(self.state().map(|s| Ok(Delta::ProviderState(s))));
        self.report_usage(out);
        if let Some((kind, reason)) = incomplete {
            out.push_back(Err(LlmError::Incomplete {
                provider: self.settings.provider.clone(),
                reason,
                kind,
                max_tokens: self.max_tokens.filter(|_| cut),
                partial_tool_call,
            }));
        }
    }

    /// The reasoning to send back with this reply: the detailed form where
    /// there is one, which says everything the plain text does.
    fn state(&self) -> Option<suada_core::ProviderState> {
        if self.reasoning_details.is_empty() && self.reasoning.is_empty() {
            return None;
        }
        let plain = self.reasoning_details.is_empty();
        let written = Written::Chat {
            details: &self.reasoning_details,
            field: self.reasoning_field.filter(|_| plain),
            text: if plain { &self.reasoning } else { "" },
        };
        written.encode(self.settings)
    }

    /// Ends the response with `err`, after the usage billed so far.
    fn fail(&mut self, err: LlmError, out: &mut Queue) {
        self.finished = true;
        self.report_usage(out);
        out.push_back(Err(err));
    }

    fn report_usage(&self, out: &mut Queue) {
        out.extend(self.usage.map(|u| Ok(Delta::Usage(u.to_usage()))));
    }
}

/// Maps a finish reason onto the neutral classification; `None` is a
/// complete response, and so is no reason before a `[DONE]`.
fn incomplete_kind(reason: &str) -> Option<IncompleteKind> {
    match reason {
        // Together ends some models with `eos`; a few servers spell null out.
        "" | "null" | "stop" | "eos" | "tool_calls" | "function_call" => None,
        "length" => Some(IncompleteKind::Truncated),
        "content_filter" => Some(IncompleteKind::Blocked),
        // Endpoints make up their own; what is not a known clean stop is
        // not reported as one.
        _ => Some(IncompleteKind::Other),
    }
}

/// Adds a streamed piece of `reasoning_details` to what came before: text
/// is appended to the block it continues, and everything else is kept as
/// last sent, so the blocks go back as the model produced them.
fn merge_detail(details: &mut Vec<Map<String, Value>>, piece: Map<String, Value>) {
    let key = |d: &Map<String, Value>| (d.get("type").cloned(), d.get("index").cloned());
    let same = |last: &&mut Map<String, Value>| {
        // Whole blocks come without an index; each is its own.
        piece.get("index").is_some_and(|i| !i.is_null()) && key(last) == key(&piece)
    };
    let Some(last) = details.last_mut().filter(same) else {
        details.push(piece);
        return;
    };
    for (field, value) in piece {
        match (last.get_mut(&field), value) {
            (Some(Value::String(old)), Value::String(new))
                if matches!(field.as_str(), "text" | "summary" | "data") =>
            {
                old.push_str(&new);
            }
            (Some(_), Value::Null) => {}
            (_, value) => {
                last.insert(field, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::OpenAi;
    use crate::wire::tests::{Got, replay};

    /// Decodes `events`, then the end of the body.
    fn run(events: &[&str]) -> Got {
        let llm = OpenAi::compat("t", "http://h/v1").model("m").max_tokens(9);
        let llm = llm.build().unwrap();
        replay(
            Accumulator::new(&llm.settings, &GenerateRequest::new(&[])),
            events,
        )
    }

    fn chunk(delta: &Value, finish: Option<&str>) -> String {
        json!({"id": "c1", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            .to_string()
    }

    fn call(fragment: &Value) -> String {
        chunk(&json!({"tool_calls": [fragment]}), None)
    }

    fn run_chunks(chunks: &[String]) -> Got {
        run(&chunks.iter().map(String::as_str).collect::<Vec<_>>())
    }

    #[test]
    fn a_call_is_yielded_as_soon_as_the_next_one_starts() {
        let first =
            call(&json!({"index": 0, "id": "a", "function": {"name": "f", "arguments": "{}"}}));
        let second =
            call(&json!({"index": 1, "id": "b", "function": {"name": "g", "arguments": ""}}));
        let got = run_chunks(&[first, second]);
        assert_eq!(got.calls, [("a".into(), "f".into(), "{}".into())]);
        assert!(matches!(got.error, Some(LlmError::Transport { .. })));
    }

    #[test]
    fn endpoints_that_number_every_call_zero_or_not_at_all_are_understood() {
        for index in [json!(0), Value::Null] {
            let piece = |id: &str, name: &str, args: &str| {
                call(
                    &json!({"index": index, "id": id, "function": {"name": name, "arguments": args}}),
                )
            };
            let got = run_chunks(&[
                piece("a", "f", "{\"x\":"),
                piece("", "", "1}"),
                piece("b", "g", "{\"x\":2}"),
                chunk(&json!({}), Some("tool_calls")),
            ]);
            let want = [("a", "f", "{\"x\":1}"), ("b", "g", "{\"x\":2}")];
            assert_eq!(
                got.calls,
                want.map(|(a, b, c)| (a.into(), b.into(), c.into()))
            );
            assert!(
                got.error.is_none(),
                "a finish reason ends it without [DONE]"
            );
        }
    }

    #[test]
    fn whole_calls_without_an_id_or_index_are_kept_apart() {
        let piece =
            |name: &str, args: &str| call(&json!({"function": {"name": name, "arguments": args}}));
        let got = run_chunks(&[
            piece("f", "{\"x\":1}"),
            piece("g", "{\"y\":2}"),
            "[DONE]".to_owned(),
        ]);
        let calls: Vec<_> = got.calls.iter().map(|c| (&*c.1, &*c.2)).collect();
        assert_eq!(calls, [("f", "{\"x\":1}"), ("g", "{\"y\":2}")]);
    }

    #[test]
    fn a_last_word_on_a_yielded_call_is_not_another_call() {
        let piece = |index: usize, id: &str, name: &str, args: &str| {
            call(&json!({"index": index, "id": id, "function": {"name": name, "arguments": args}}))
        };
        for late in [
            piece(0, "", "", ""),
            piece(0, "a", "", ""),
            piece(0, "a", "f", ""),
        ] {
            let got = run_chunks(&[
                piece(0, "a", "f", "{}"),
                piece(1, "b", "g", "{}"),
                late,
                "[DONE]".to_owned(),
            ]);
            let ids: Vec<_> = got.calls.iter().map(|c| c.0.as_str()).collect();
            assert_eq!(ids, ["a", "b"]);
            assert!(got.error.is_none());
        }
    }

    #[test]
    fn a_call_without_a_name_is_a_protocol_error() {
        let nameless = call(&json!({"index": 0, "id": "a", "function": {"arguments": "{}"}}));
        for end in ["[DONE]".to_owned(), chunk(&json!({}), Some("tool_calls"))] {
            let got = run_chunks(&[nameless.clone(), end]);
            assert_eq!(got.calls, []);
            assert!(matches!(got.error, Some(LlmError::Protocol { .. })));
        }
    }

    /// The loop starts a tool while the response is still open, so the last
    /// call may not wait for `[DONE]`.
    #[test]
    fn the_last_call_is_yielded_with_the_finish_reason() {
        let llm = OpenAi::compat("t", "http://h/v1").model("m");
        let llm = llm.build().unwrap();
        let mut decode = Accumulator::new(&llm.settings, &GenerateRequest::new(&[]));
        let mut out = Queue::new();
        let only =
            call(&json!({"index": 0, "id": "a", "function": {"name": "f", "arguments": ""}}));
        for data in [only, chunk(&json!({}), Some("tool_calls"))] {
            decode.on_event(
                SseEvent {
                    event: "",
                    data: &data,
                },
                &mut out,
            );
        }
        assert!(matches!(out.pop_front(), Some(Ok(Delta::ToolCall(c))) if c.arguments == "{}"));
        assert!(!decode.is_finished());
    }

    #[test]
    fn endpoints_have_their_own_words_for_the_end() {
        let end = |reason| run_chunks(&[chunk(&json!({"content": "x"}), Some(reason))]).error;
        for clean in ["eos", "null", "stop"] {
            assert!(end(clean).is_none(), "{clean}");
        }
        assert!(end("aborted").is_some_and(|e| e.is_transient()));
        let odd = end("load_shed");
        assert!(matches!(
            odd,
            Some(LlmError::Incomplete {
                kind: IncompleteKind::Other,
                ..
            })
        ));
    }

    #[test]
    fn interleaved_and_repeated_pieces_are_put_together() {
        let piece = |index: usize, args: &str| {
            call(
                &json!({"index": index, "id": format!("c{index}"), "function": {"name": "f", "arguments": args}}),
            )
        };
        let got = run_chunks(&[
            piece(0, "{\"x\""),
            piece(1, "{\"y\""),
            piece(0, ":1}"),
            piece(1, ":2}"),
            "[DONE]".to_owned(),
        ]);
        let want = [("c0", "f", "{\"x\":1}"), ("c1", "f", "{\"y\":2}")];
        assert_eq!(
            got.calls,
            want.map(|(a, b, c)| (a.into(), b.into(), c.into()))
        );
    }

    #[test]
    fn missing_and_repeated_ids_are_replaced() {
        let piece = |index: usize, id: &str| {
            call(&json!({"index": index, "id": id, "function": {"name": "f", "arguments": "{}"}}))
        };
        let got = run_chunks(&[
            piece(0, ""),
            piece(1, "x"),
            piece(2, "x"),
            "[DONE]".to_owned(),
        ]);
        let ids: Vec<_> = got.calls.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(ids[1], "x");
        assert!(ids[0].starts_with("call_") && ids[2].starts_with("call_"));
        assert_ne!(ids[0], ids[2]);
    }

    #[test]
    fn a_refusal_is_shown_and_blocks_the_answer() {
        let got = run_chunks(&[
            chunk(&json!({"refusal": "I can't help."}), None),
            chunk(&json!({}), Some("stop")),
            "[DONE]".to_owned(),
        ]);
        assert_eq!(got.text, "I can't help.");
        assert!(matches!(
            got.error,
            Some(LlmError::Incomplete { kind: IncompleteKind::Blocked, reason, .. }) if reason == "refusal"
        ));
    }

    #[test]
    fn reasoning_streams_as_thoughts_and_is_kept_under_its_own_name() {
        let got = run_chunks(&[
            chunk(&json!({"reasoning_content": "Let me "}), None),
            chunk(&json!({"reasoning_content": "see.", "content": null}), None),
            chunk(&json!({"content": "42"}), Some("stop")),
        ]);
        assert_eq!(
            (got.thoughts.as_str(), got.text.as_str()),
            ("Let me see.", "42")
        );
        let want = json!({"api": "chat", "field": "reasoning_content", "text": "Let me see."});
        assert_eq!(got.state, Some(want));
    }

    #[test]
    fn reasoning_details_are_merged_block_by_block() {
        let detail = |d: Value| chunk(&json!({"reasoning": "", "reasoning_details": [d]}), None);
        let got = run_chunks(&[
            detail(json!({"type": "reasoning.text", "index": 0, "text": "a", "signature": null})),
            detail(json!({"type": "reasoning.text", "index": 0, "text": "b", "signature": "s"})),
            detail(json!({"type": "reasoning.encrypted", "index": 1, "data": "x"})),
            detail(json!({"type": "reasoning.encrypted", "data": "y"})),
            "[DONE]".to_owned(),
        ]);
        let want = json!({"api": "chat", "details": [
            {"type": "reasoning.text", "index": 0, "text": "ab", "signature": "s"},
            {"type": "reasoning.encrypted", "index": 1, "data": "x"},
            {"type": "reasoning.encrypted", "data": "y"}
        ]});
        assert_eq!(got.state, Some(want));
    }

    #[test]
    fn a_router_error_beside_a_choice_ends_the_response() {
        let chunk = json!({
            "id": "g", "error": {"code": 502, "message": "upstream died"},
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]
        });
        let got = run(&[&chunk.to_string()]);
        assert!(matches!(
            got.error,
            Some(LlmError::Status { status: 502, .. })
        ));
    }

    #[test]
    fn repeated_usage_counts_once_with_its_cost() {
        let usage = |n: u64, cost: Value| {
            json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": n, "cost": cost}})
                .to_string()
        };
        let got = run(&[&usage(1, Value::Null), &usage(2, json!(0.5)), "[DONE]"]);
        assert_eq!(got.usage, TokenUsage::new(10, 2).with_cost_usd(0.5));
        let byok = json!({"choices": [], "usage": {"prompt_tokens": 1, "cost": 0.25, "is_byok": true,
                          "cost_details": {"upstream_inference_cost": 0.5}}});
        let got = run(&[&byok.to_string(), "[DONE]"]);
        assert_eq!(got.usage, TokenUsage::new(1, 0).with_cost_usd(0.75));
        let odd = json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                         "cost": {"total": 1}, "is_byok": "no", "cost_details": "x"}});
        let odd = run(&[&odd.to_string(), "[DONE]"]);
        assert_eq!(odd.usage, TokenUsage::new(10, 2));
        assert!(odd.error.is_none());
    }

    #[test]
    fn an_undecodable_chunk_is_a_protocol_error() {
        let got = run(&["{\"choices\": 7}"]);
        assert!(matches!(got.error, Some(LlmError::Protocol { .. })));
    }
}
