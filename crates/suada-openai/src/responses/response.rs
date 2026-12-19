//! Folds Responses stream events into [`Delta`]s.

use serde::Deserialize;
use serde_json::value::RawValue;
use suada_core::{Delta, GenerateRequest, IncompleteKind, LlmError, TokenUsage, ToolCall};
use suada_llm::call::{Decode, Queue, cut_short, undecodable};
use suada_llm::sse::SseEvent;

use super::ITEM_BREAK;
use crate::config::Settings;
use crate::error;
use crate::state::{Item, Written};
use crate::wire::{CacheDetails, Charge, Str, is_json, push_text, text, tool_call};

/// One stream event, flat: each type uses a few of the fields. The big
/// ones stay unparsed until the type says they matter.
#[derive(Deserialize)]
struct Event<'a> {
    #[serde(rename = "type", borrow)]
    kind: Str<'a>,
    #[serde(default, borrow)]
    delta: Option<Str<'a>>,
    #[serde(default)]
    output_index: u64,
    #[serde(default)]
    summary_index: u64,
    #[serde(default, borrow)]
    item: Option<&'a RawValue>,
    /// The whole response, on the first and last events.
    #[serde(default, borrow)]
    response: Option<&'a RawValue>,
    #[serde(default, borrow)]
    error: Option<&'a RawValue>,
}

/// What is known of an output item when it starts.
#[derive(Deserialize)]
struct ItemStart<'a> {
    #[serde(rename = "type", borrow)]
    kind: Str<'a>,
    #[serde(default, borrow)]
    phase: Option<Str<'a>>,
}

/// The parts of an output item this adapter reads.
#[derive(Deserialize)]
struct OutputItem<'a> {
    #[serde(rename = "type", borrow)]
    kind: Str<'a>,
    #[serde(default, borrow)]
    id: Option<Str<'a>>,
    #[serde(default, borrow)]
    call_id: Option<Str<'a>>,
    #[serde(default, borrow)]
    name: Option<Str<'a>>,
    #[serde(default, borrow)]
    arguments: Option<Str<'a>>,
    #[serde(default, borrow)]
    phase: Option<Str<'a>>,
    #[serde(default, borrow)]
    status: Option<Str<'a>>,
    #[serde(default, borrow)]
    encrypted_content: Option<&'a RawValue>,
    #[serde(default, borrow)]
    content: Option<Vec<ContentPart<'a>>>,
}

#[derive(Deserialize)]
struct ContentPart<'a> {
    #[serde(rename = "type", borrow)]
    kind: Str<'a>,
    #[serde(default, borrow)]
    text: Option<Str<'a>>,
}

/// The parts of the finished response this adapter reads.
#[derive(Default, Deserialize)]
struct Ended<'a> {
    #[serde(default)]
    usage: Option<WireUsage>,
    #[serde(default, borrow)]
    incomplete_details: Option<IncompleteDetails<'a>>,
    #[serde(default, borrow)]
    error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct IncompleteDetails<'a> {
    #[serde(default, borrow)]
    reason: Option<Str<'a>>,
}

#[derive(Deserialize, Clone, Copy)]
struct WireUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    input_tokens_details: Option<CacheDetails>,
    #[serde(flatten)]
    charge: Charge,
}

impl WireUsage {
    fn to_usage(self) -> TokenUsage {
        let (read, write) = CacheDetails::split(self.input_tokens_details);
        TokenUsage::new(
            self.input_tokens.unwrap_or(0),
            self.output_tokens.unwrap_or(0),
        )
        .with_cache(read, write)
        .with_cost_usd(self.charge.usd())
    }
}

/// What a started item asks of its events, or of the end if none come.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Current {
    /// A tool call not finished yet.
    Call,
    /// A comment beside a structured answer, which must stay out of it.
    Comment,
    Other,
}

/// Accumulates one response.
pub(crate) struct Accumulator<'a> {
    settings: &'a Settings,
    max_tokens: Option<u32>,
    /// The reply's items so far, for the state; `None` once it holds one
    /// that cannot be sent back.
    items: Option<Vec<Item>>,
    /// The item being streamed.
    current: Current,
    /// Finished calls waiting for the end: one whose arguments are not JSON
    /// may be what a cap left of it, and those after it keep their order.
    held: Vec<ToolCall>,
    /// The item whose text is being streamed.
    text_item: Option<u64>,
    /// The item and part whose reasoning is being streamed.
    thought_part: Option<(u64, u64)>,
    /// The caller wants JSON, so only the answer itself may be text.
    structured: bool,
    refused: bool,
    finished: bool,
}

impl Decode for Accumulator<'_> {
    fn is_finished(&self) -> bool {
        self.finished
    }

    fn on_event(&mut self, event: SseEvent<'_>, out: &mut Queue) {
        let parsed = match serde_json::from_str::<Event<'_>>(event.data) {
            Ok(parsed) => parsed,
            // A type newer than this adapter may reuse a field name with
            // another shape; only a type read here must decode.
            Err(_) if !is_known(event.data) => return,
            Err(err) => return self.undecodable(err, out),
        };
        match &*parsed.kind {
            "response.output_text.delta" if self.current == Current::Comment => {
                self.thought(parsed, out);
            }
            "response.output_text.delta" => self.text(parsed, out),
            "response.refusal.delta" => {
                // What the model says instead of an answer; the user
                // should see it.
                self.refused = true;
                self.text(parsed, out);
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                self.thought(parsed, out);
            }
            "response.output_item.added" => {
                let item = parsed.item.map(|i| serde_json::from_str(i.get()));
                if let Some(Ok(ItemStart { kind, phase })) = item {
                    let comment = phase.as_deref() == Some("commentary");
                    self.current = match &*kind {
                        "function_call" => Current::Call,
                        "message" if comment && self.structured => Current::Comment,
                        _ => Current::Other,
                    };
                }
            }
            "response.output_item.done" => {
                if let Some(raw) = parsed.item {
                    self.item(raw, out);
                }
            }
            "response.completed" => self.end(parsed.response, None, out),
            "response.incomplete" => self.end(parsed.response, Some("incomplete"), out),
            "response.failed" => self.failed(parsed.response, out),
            "error" => {
                // Documented flat; sent nested by some versions.
                let raw = parsed.error.map_or(event.data, RawValue::get);
                let err = error::in_stream(self.settings.provider.clone(), raw);
                self.fail(err, None, out);
            }
            _ => {} // progress events, and types newer than this adapter
        }
    }

    fn on_eof(&mut self, out: &mut Queue) {
        let provider = self.settings.provider.clone();
        let err = cut_short(provider, "stream ended before the response completed");
        self.fail(err, None, out);
    }

    fn on_error(&mut self, err: LlmError, out: &mut Queue) {
        self.fail(err, None, out);
    }
}

impl<'a> Accumulator<'a> {
    pub(crate) fn new(settings: &'a Settings, req: &GenerateRequest<'_>) -> Self {
        Self {
            settings,
            max_tokens: settings.max_tokens_for(req),
            items: Some(Vec::new()),
            current: Current::Other,
            held: Vec::new(),
            text_item: None,
            thought_part: None,
            structured: req.structured_output.is_some(),
            refused: false,
            finished: false,
        }
    }

    fn text(&mut self, event: Event<'_>, out: &mut Queue) {
        let item = event.output_index;
        if self.text_item.replace(item).is_some_and(|i| i != item) {
            out.push_back(Ok(Delta::Text(ITEM_BREAK.to_owned())));
        }
        push_text(out, event.delta, Delta::Text);
    }

    fn thought(&mut self, event: Event<'_>, out: &mut Queue) {
        let part = (event.output_index, event.summary_index);
        if self.thought_part.replace(part).is_some_and(|p| p != part) {
            out.push_back(Ok(Delta::Thought("\n\n".to_owned())));
        }
        push_text(out, event.delta, Delta::Thought);
    }

    /// Takes a finished output item. A tool call is yielded here, so the
    /// loop can start it while the response streams on.
    fn item(&mut self, raw: &RawValue, out: &mut Queue) {
        let item = match serde_json::from_str::<OutputItem<'_>>(raw.get()) {
            Ok(item) => item,
            // As with events: a kind not read here may have any shape.
            Err(_) if !is_known_item(raw.get()) => return,
            Err(err) => return self.undecodable(err, out),
        };
        let current = std::mem::replace(&mut self.current, Current::Other);
        let owned = |s: Option<Str<'_>>| s.map(|s| s.0.into_owned());
        match &*item.kind {
            "reasoning" => {
                // Without its encrypted content the item is only an ID,
                // which means nothing to a server that stored nothing; and
                // the items it led to are refused without it.
                let stored = self.settings.extra_body.get("store");
                if item.encrypted_content.is_none() && stored != Some(&true.into()) {
                    self.items = None;
                }
                let item = raw.to_owned();
                self.record(Item::Reasoning { item });
            }
            // It went out as a thought, so the message does not have it.
            "message" if current == Current::Comment => self.items = None,
            "message" => {
                let parts = item.content.iter().flatten();
                let said = parts.filter(|p| &*p.kind == "output_text");
                let said: String = said.map(|p| text(p.text.as_ref())).collect();
                if let Some(id) = owned(item.id).filter(|_| !said.is_empty()) {
                    self.record(Item::Message {
                        id,
                        phase: owned(item.phase),
                        text: said,
                    });
                }
            }
            "function_call" => {
                let status = item.status.as_deref();
                // A cap fell in it: still open, as far as the end cares.
                if status == Some("incomplete") {
                    self.current = Current::Call;
                    return;
                }
                let whole = status == Some("completed");
                let call = tool_call(
                    owned(item.call_id).unwrap_or_default(),
                    owned(item.name).unwrap_or_default(),
                    owned(item.arguments).unwrap_or_default(),
                );
                self.record(Item::FunctionCall {
                    id: owned(item.id).unwrap_or_default(),
                    call_id: call.id.clone(),
                });
                if self.held.is_empty() && (whole || is_json(&call.arguments)) {
                    out.push_back(Ok(Delta::ToolCall(call)));
                } else {
                    self.held.push(call);
                }
            }
            _ => {}
        }
    }

    fn record(&mut self, item: Item) {
        if let Some(items) = &mut self.items {
            items.push(item);
        }
    }

    /// The response ended; `incomplete` when it says so, with the reason to
    /// report if it gives none.
    fn end(&mut self, raw: Option<&RawValue>, incomplete: Option<&str>, out: &mut Queue) {
        let ended = match raw.map(|r| serde_json::from_str::<Ended<'_>>(r.get())) {
            Some(Ok(ended)) => ended,
            Some(Err(err)) => return self.undecodable(err, out),
            None => Ended::default(),
        };
        self.finished = true;
        let reason = incomplete.map(|unnamed| {
            let reason = ended.incomplete_details.and_then(|d| d.reason);
            reason.map_or_else(|| unnamed.to_owned(), |r| r.0.into_owned())
        });
        let stop = if self.refused {
            Some((IncompleteKind::Blocked, "refusal".to_owned()))
        } else {
            reason.map(|reason| (incomplete_kind(&reason), reason))
        };
        let cut = matches!(stop, Some((IncompleteKind::Truncated, _)));
        let mut partial_tool_call = cut && self.current == Current::Call;
        for call in std::mem::take(&mut self.held) {
            // A model that finished and still wrote bad JSON gets it back
            // from the tool layer.
            if cut && !is_json(&call.arguments) {
                partial_tool_call = true;
                let cut_off = |i: &Item| matches!(i, Item::FunctionCall { call_id, .. } if *call_id == call.id);
                if let Some(items) = &mut self.items {
                    items.retain(|i| !cut_off(i));
                }
                continue;
            }
            out.push_back(Ok(Delta::ToolCall(call)));
        }
        out.extend(self.state().map(|s| Ok(Delta::ProviderState(s))));
        out.extend(ended.usage.map(|u| Ok(Delta::Usage(u.to_usage()))));
        if let Some((kind, reason)) = stop {
            out.push_back(Err(LlmError::Incomplete {
                provider: self.settings.provider.clone(),
                reason,
                kind,
                max_tokens: self.max_tokens.filter(|_| cut),
                partial_tool_call,
            }));
        }
    }

    /// The reply's items, when they hold something the message does not:
    /// reasoning, or the phase of a text. Reasoning that nothing followed is
    /// left out, since the API refuses it alone.
    fn state(&mut self) -> Option<suada_core::ProviderState> {
        let items = self.items.as_mut()?;
        while let Some(Item::Reasoning { .. }) = items.last() {
            items.pop();
        }
        let matters = items.iter().any(|item| {
            matches!(
                item,
                Item::Reasoning { .. } | Item::Message { phase: Some(_), .. }
            )
        });
        let written = Written::Responses { items };
        matters.then(|| written.encode(self.settings)).flatten()
    }

    fn failed(&mut self, raw: Option<&RawValue>, out: &mut Queue) {
        let ended = raw.and_then(|r| serde_json::from_str::<Ended<'_>>(r.get()).ok());
        let ended = ended.unwrap_or_default();
        let error = ended.error.map_or("{}", RawValue::get);
        let err = error::in_stream(self.settings.provider.clone(), error);
        self.fail(err, ended.usage, out);
    }

    fn undecodable(&mut self, err: serde_json::Error, out: &mut Queue) {
        let err = undecodable(self.settings.provider.clone(), err);
        self.fail(err, None, out);
    }

    /// Ends the response with `err`, after what it billed.
    fn fail(&mut self, err: LlmError, usage: Option<WireUsage>, out: &mut Queue) {
        self.finished = true;
        out.extend(usage.map(|u| Ok(Delta::Usage(u.to_usage()))));
        out.push_back(Err(err));
    }
}

/// Maps the reason a response is incomplete onto the neutral
/// classification.
fn incomplete_kind(reason: &str) -> IncompleteKind {
    match reason {
        "max_output_tokens" => IncompleteKind::Truncated,
        "content_filter" => IncompleteKind::Blocked,
        _ => IncompleteKind::Other,
    }
}

/// Whether [`Accumulator::on_event`] reads this event's type; any other is
/// skipped whatever its shape. An event with no readable type counts as
/// known: it is broken, not new.
fn is_known(data: &str) -> bool {
    #[derive(Deserialize)]
    struct Kind<'a> {
        #[serde(rename = "type", borrow)]
        kind: Str<'a>,
    }
    serde_json::from_str::<Kind<'_>>(data).map_or(true, |k| {
        matches!(
            &*k.kind,
            "response.output_text.delta"
                | "response.refusal.delta"
                | "response.reasoning_summary_text.delta"
                | "response.reasoning_text.delta"
                | "response.output_item.added"
                | "response.output_item.done"
                | "response.completed"
                | "response.incomplete"
                | "response.failed"
                | "error"
        )
    })
}

/// Whether [`Accumulator::item`] reads this item's type, by the same rule.
fn is_known_item(item: &str) -> bool {
    serde_json::from_str::<ItemStart<'_>>(item).map_or(true, |i| {
        matches!(&*i.kind, "reasoning" | "message" | "function_call")
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::OpenAi;
    use crate::wire::tests::{Got, replay};

    fn run(events: &[Value]) -> Got {
        let llm = OpenAi::builder()
            .api_key("k")
            .max_tokens(64)
            .build()
            .unwrap();
        let events: Vec<_> = events.iter().map(Value::to_string).collect();
        let events: Vec<_> = events.iter().map(String::as_str).collect();
        replay(
            Accumulator::new(&llm.settings, &GenerateRequest::new(&[])),
            &events,
        )
    }

    fn delta(kind: &str, text: &str) -> Value {
        json!({"type": format!("response.{kind}.delta"), "delta": text})
    }

    fn done(item: &Value) -> Value {
        json!({"type": "response.output_item.done", "item": item})
    }

    fn message(text: &str, phase: Option<&str>) -> Value {
        json!({"type": "message", "id": "msg_1", "role": "assistant", "phase": phase,
               "content": [{"type": "output_text", "text": text, "annotations": []}]})
    }

    fn call(id: &str, arguments: &str, status: &str) -> Value {
        json!({"type": "function_call", "id": format!("fc_{id}"), "call_id": id, "name": "f",
               "arguments": arguments, "status": status})
    }

    fn end(kind: &str, extra: &Value) -> Value {
        let mut response = json!({"usage": {
            "input_tokens": 300, "output_tokens": 7,
            "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 50},
            "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 307
        }});
        response
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        json!({"type": format!("response.{kind}"), "response": response})
    }

    #[test]
    fn a_reply_with_reasoning_text_and_a_call() {
        let reasoning = json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "enc",
                               "summary": [{"type": "summary_text", "text": "Hm."}]});
        let got = run(&[
            json!({"type": "response.created", "response": {"id": "resp_1"}}),
            json!({"type": "response.reasoning_summary_text.delta", "summary_index": 0, "delta": "Hm."}),
            json!({"type": "response.reasoning_summary_text.delta", "summary_index": 1, "delta": "Ok."}),
            done(&reasoning),
            delta("output_text", "Look"),
            delta("output_text", "ing."),
            done(&message("Looking.", Some("commentary"))),
            done(&call("c1", "{\"x\":1}", "completed")),
            end("completed", &json!({})),
        ]);
        assert_eq!(got.thoughts, "Hm.\n\nOk.");
        assert_eq!(got.text, "Looking.");
        assert_eq!(got.calls, [("c1".into(), "f".into(), "{\"x\":1}".into())]);
        assert_eq!(got.usage, TokenUsage::new(300, 7).with_cache(200, 50));
        assert_eq!(
            got.state,
            Some(json!({"api": "responses", "items": [
                {"type": "reasoning", "item": reasoning},
                {"type": "message", "id": "msg_1", "phase": "commentary", "text": "Looking."},
                {"type": "function_call", "id": "fc_c1", "call_id": "c1"}
            ]}))
        );
        assert!(got.error.is_none());
    }

    #[test]
    fn a_plain_reply_leaves_no_state() {
        let got = run(&[
            delta("output_text", "hi"),
            done(&message("hi", None)),
            end("completed", &json!({})),
        ]);
        assert_eq!((got.text.as_str(), got.state), ("hi", None));
    }

    #[test]
    fn a_cap_drops_the_call_it_fell_in() {
        let cut = json!({"incomplete_details": {"reason": "max_output_tokens"}});
        let reasoning = json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "enc"});
        for last in [
            done(&call("c2", "{\"x\":", "incomplete")),
            done(
                &json!({"type": "function_call", "id": "fc", "call_id": "c2", "arguments": "{\"x\":"}),
            ),
            json!({"type": "response.output_item.added", "item": call("c2", "", "in_progress")}),
        ] {
            let got = run(&[
                done(&call("c1", "{}", "completed")),
                done(&reasoning),
                last,
                end("incomplete", &cut),
            ]);
            assert_eq!(got.calls.len(), 1);
            assert_eq!(
                got.state, None,
                "reasoning nothing follows is not replayable"
            );
            match got.error {
                Some(LlmError::Incomplete {
                    kind: IncompleteKind::Truncated,
                    max_tokens: Some(64),
                    partial_tool_call: true,
                    reason,
                    ..
                }) => assert_eq!(reason, "max_output_tokens"),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn bad_arguments_of_a_finished_reply_are_handed_over_in_order() {
        let unmarked =
            json!({"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"x\":"});
        let got = run(&[
            done(&unmarked),
            done(&call("c2", "{}", "completed")),
            end("completed", &json!({})),
        ]);
        let want = [("c1", "f", "{\"x\":"), ("c2", "f", "{}")];
        assert_eq!(
            got.calls,
            want.map(|(a, b, c)| (a.into(), b.into(), c.into()))
        );
        assert!(got.error.is_none());
    }

    #[test]
    fn refusals_and_filters_block_the_answer() {
        let filtered = json!({"incomplete_details": {"reason": "content_filter"}});
        for (events, want) in [
            (
                vec![delta("refusal", "No."), end("completed", &json!({}))],
                "refusal",
            ),
            (vec![end("incomplete", &filtered)], "content_filter"),
        ] {
            assert!(matches!(
                run(&events).error,
                Some(LlmError::Incomplete { kind: IncompleteKind::Blocked, reason, .. }) if reason == want
            ));
        }
    }

    #[test]
    fn failures_in_the_stream_classify_by_code() {
        let error = json!({"code": "rate_limit_exceeded", "message": "slow down"});
        let failed = end("failed", &json!({"status": "failed", "error": error}));
        let got = run(&[failed]);
        assert_eq!(got.usage.prompt_tokens, 300, "billed though it failed");
        assert!(matches!(
            got.error,
            Some(LlmError::Status { status: 429, .. })
        ));
        for event in [
            json!({"type": "error", "code": "server_is_overloaded", "message": "m", "param": null}),
            json!({"type": "error", "error": {"code": "server_is_overloaded", "message": "m"}}),
        ] {
            let got = run(&[event]);
            match got.error {
                Some(LlmError::Status {
                    status: 503,
                    message,
                    ..
                }) => assert!(message.ends_with('m')),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn a_stream_without_its_last_event_was_cut() {
        let got = run(&[delta("output_text", "par")]);
        assert_eq!(got.text, "par");
        assert!(matches!(got.error, Some(LlmError::Transport { .. })));
    }

    /// `kind` deltas of item `at`.
    fn at(at: u64, kind: &str, text: &str) -> Value {
        json!({"type": format!("response.{kind}.delta"), "output_index": at, "delta": text})
    }

    #[test]
    fn separate_items_do_not_run_together() {
        let got = run(&[
            at(0, "reasoning_summary_text", "First."),
            at(1, "reasoning_summary_text", "Second."),
            at(2, "output_text", "Looking."),
            at(3, "output_text", "It is "),
            at(3, "output_text", "noon."),
            end("completed", &json!({})),
        ]);
        assert_eq!(got.thoughts, "First.\n\nSecond.");
        assert_eq!(got.text, "Looking.\n\nIt is noon.");
    }

    #[test]
    fn a_comment_beside_a_structured_answer_is_a_thought() {
        let schema = serde_json::value::to_raw_value(&json!({"type": "object"})).unwrap();
        let output = suada_core::StructuredOutput::new("o", schema);
        let llm = OpenAi::builder().api_key("k").build().unwrap();
        let req = GenerateRequest::new(&[]).with_structured_output(&output);
        let started =
            |phase| json!({"type": "response.output_item.added", "item": message("", Some(phase))});
        let events = [
            started("commentary"),
            at(0, "output_text", "Let me see."),
            done(&message("Let me see.", Some("commentary"))),
            started("final_answer"),
            at(1, "output_text", "{}"),
            done(&message("{}", Some("final_answer"))),
            end("completed", &json!({})),
        ]
        .map(|e| e.to_string());
        let events: Vec<_> = events.iter().map(String::as_str).collect();
        let got = replay(Accumulator::new(&llm.settings, &req), &events);
        assert_eq!(
            (got.thoughts.as_str(), got.text.as_str()),
            ("Let me see.", "{}")
        );
        assert_eq!(got.state, None);
    }

    /// The API refuses a call whose reasoning is missing, so a reply whose
    /// reasoning cannot go back is sent as plain items.
    #[test]
    fn reasoning_that_cannot_go_back_leaves_no_state() {
        let events = [
            done(&json!({"type": "reasoning", "id": "rs_1", "encrypted_content": null})),
            done(&message("Looking.", Some("commentary"))),
            done(&call("c1", "{}", "completed")),
            end("completed", &json!({})),
        ];
        assert_eq!(run(&events).state, None);
        let stored = serde_json::Map::from_iter([("store".to_owned(), Value::Bool(true))]);
        let llm = OpenAi::builder()
            .api_key("k")
            .extra_body(stored)
            .build()
            .unwrap();
        let events = events.map(|e| e.to_string());
        let events: Vec<_> = events.iter().map(String::as_str).collect();
        let decode = Accumulator::new(&llm.settings, &GenerateRequest::new(&[]));
        let state = replay(decode, &events).state.unwrap();
        assert_eq!(state["items"][0]["item"]["id"], "rs_1", "the server has it");
    }

    #[test]
    fn unknown_items_are_skipped_whatever_their_shape() {
        let odd = done(&json!({"type": "tool_search_call", "arguments": {"q": 1}}));
        assert!(run(&[odd, end("completed", &json!({}))]).error.is_none());
    }

    #[test]
    fn unknown_events_are_skipped_whatever_their_shape() {
        let odd = json!({"type": "response.hologram.delta", "delta": {"x": 1}});
        assert!(run(&[odd, end("completed", &json!({}))]).error.is_none());
        let broken = json!({"type": "response.output_text.delta", "delta": {"x": 1}});
        assert!(matches!(
            run(&[broken]).error,
            Some(LlmError::Protocol { .. })
        ));
    }
}
