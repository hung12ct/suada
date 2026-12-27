//! Rust-only (the Go reference keeps no thinking): the agent loop over the
//! real Anthropic adapter, against a stub whose log is checked the way the
//! API checks a request. Each thinking block is signed for the system
//! prompt, the tools and the messages before it, and for the thinking
//! block before it; sent back after any of them changed, the API answers
//! 400 and the session is stuck.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

#[expect(dead_code, reason = "only the bodies are checked here")]
#[path = "support/http.rs"]
mod http;

use std::fmt::Write as _;
use std::sync::Arc;

use futures_util::StreamExt as _;
use serde_json::{Value, json};
use suada_agent::{Agent, AgentBuilder};
use suada_anthropic::Anthropic;
use suada_core::event::EventKind;
use suada_core::{
    Delta, GenerateRequest, LlmError, LlmProvider as _, Message, SessionManager as _,
};
use suada_history::InMemorySessions;
use suada_tools::Registry;
use suada_tools::fake::FakeTool;

use http::{Captured, stub};

/// Reply `n`, signed `sig_n`: a tool call, or the answer.
fn reply(n: usize, call: bool) -> Value {
    let block = |i: usize, start: Value, delta: Option<Value>| {
        let mut events =
            vec![json!({"type": "content_block_start", "index": i, "content_block": start})];
        events
            .extend(delta.map(|d| json!({"type": "content_block_delta", "index": i, "delta": d})));
        events.push(json!({"type": "content_block_stop", "index": i}));
        events
    };
    let mut events =
        vec![json!({"type": "message_start", "message": {"usage": {"input_tokens": 5}}})];
    events.extend(block(
        0,
        json!({"type": "thinking", "thinking": "", "signature": ""}),
        Some(json!({"type": "signature_delta", "signature": format!("sig_{n}")})),
    ));
    let (last, reason) = if call {
        let start =
            json!({"type": "tool_use", "id": format!("toolu_{n}"), "name": "dump", "input": {}});
        (block(1, start, None), "tool_use")
    } else {
        let text = json!({"type": "text_delta", "text": format!("answer {n}")});
        (
            block(1, json!({"type": "text", "text": ""}), Some(text)),
            "end_turn",
        )
    };
    events.extend(last);
    events.push(json!({"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {"output_tokens": 9}}));
    events.push(json!({"type": "message_stop"}));
    let mut body = String::new();
    for e in &events {
        write!(
            body,
            "event: {}\ndata: {e}\n\n",
            e["type"].as_str().unwrap()
        )
        .unwrap();
    }
    json!({"status": 200, "headers": {"content-type": "text/event-stream"}, "body": body})
}

fn without_breakpoints(value: &Value) -> Value {
    let mut value = value.clone();
    for block in value.as_array_mut().into_iter().flatten() {
        block.as_object_mut().unwrap().remove("cache_control");
    }
    value
}

/// A request as the API binds it: the system prompt and tools, then each
/// block with its role.
fn blocks(request: &Captured) -> (Value, Vec<(String, Value)>) {
    let body = &request.body;
    let fixed = json!([without_breakpoints(&body["system"]), body["tools"]]);
    let mut out = Vec::new();
    for message in body["messages"].as_array().unwrap() {
        let content = without_breakpoints(&message["content"]);
        for block in content.as_array().unwrap() {
            out.push((message["role"].as_str().unwrap().to_owned(), block.clone()));
        }
    }
    (fixed, out)
}

/// Checks every thinking block of every request against the request it
/// answered, and returns how many each request carried.
fn check(log: &[Captured]) -> Vec<usize> {
    let sent: Vec<_> = log.iter().map(blocks).collect();
    let is_thinking = |b: &&(String, Value)| b.1["type"] == "thinking";
    let mut counts = Vec::new();
    for (n, (fixed, now)) in sent.iter().enumerate() {
        let mut thinking = 0;
        for (at, (_, block)) in now.iter().enumerate() {
            let Some(sig) = block["signature"].as_str() else {
                continue;
            };
            thinking += 1;
            let answered: usize = sig.strip_prefix("sig_").unwrap().parse().unwrap();
            let (then_fixed, then) = &sent[answered];
            assert_eq!(fixed, then_fixed, "request {n}: {sig}: system or tools");
            let said = |blocks: &[(String, Value)]| -> Vec<(String, Value)> {
                blocks.iter().filter(|b| !is_thinking(b)).cloned().collect()
            };
            assert_eq!(said(&now[..at]), said(then), "request {n}: {sig}: messages");
            // Blocks may go from the front, not from the middle.
            if let Some(previous) = now[..at].iter().rfind(is_thinking) {
                assert_eq!(
                    Some(previous),
                    then.iter().rfind(is_thinking),
                    "request {n}: {sig}"
                );
            }
        }
        counts.push(thinking);
    }
    counts
}

/// Two turns, the first a loop of four long tool results.
async fn two_turns(configure: impl FnOnce(AgentBuilder) -> AgentBuilder) -> Vec<usize> {
    let replies = (0..7).map(|n| reply(n, n < 4 || n == 5)).collect();
    let (url, log) = stub(replies).await;
    let llm = Anthropic::builder()
        .api_key("k")
        .base_url(url)
        .build()
        .unwrap();
    let sessions = InMemorySessions::new();
    sessions
        .save_history("s", &[Message::system("sys")])
        .await
        .unwrap();
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("dump").with_result("r".repeat(6000)))
        .unwrap();
    let builder = Agent::builder(Arc::new(llm), Arc::new(sessions)).tools(tools.build().unwrap());
    let agent = configure(builder).build();
    for question in ["q0", "q1"] {
        let events: Vec<_> = agent.run("s", Message::user(question)).collect().await;
        let failed = events
            .iter()
            .find(|e| matches!(e.kind, EventKind::Error(_)));
        assert!(failed.is_none(), "{failed:?}");
    }
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 7);
    check(&log)
}

#[tokio::test]
async fn a_tool_loop_sends_all_its_thinking_back() {
    // The second turn trims the first one's results, so of its thinking
    // only the block before the first result still holds.
    assert_eq!(two_turns(|b| b).await, [0, 1, 2, 3, 4, 1, 2]);
}

#[tokio::test]
async fn text_added_to_one_request_takes_the_thinking_after_it_along() {
    let counts = two_turns(|b| b.dynamic_context(|_: &str| Some("now".to_owned()))).await;
    assert_eq!(counts, [0; 7]);
}

const BOUND: &str = "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.";

fn refusal(message: &str) -> Value {
    let error =
        json!({"type": "error", "error": {"type": "invalid_request_error", "message": message}});
    json!({"status": 400, "headers": {"content-type": "application/json"}, "body": error.to_string()})
}

/// Which signatures each request sent back.
fn signatures(log: &[Captured]) -> Vec<Vec<String>> {
    let of = |c: &Captured| {
        let (_, blocks) = blocks(c);
        let signed = blocks.iter().filter_map(|(_, b)| b["signature"].as_str());
        signed.map(str::to_owned).collect()
    };
    log.iter().map(of).collect()
}

/// What the adapter cannot see, such as an image URL that serves other
/// bytes now, it learns from the refusal: the call goes out once more
/// without thinking, unannounced, and any other refusal ends it.
#[tokio::test]
async fn a_refused_block_is_left_out_and_the_call_sent_again() {
    for (message, resent) in [
        (BOUND, true),
        // Signed by another service.
        (
            "messages.1.content.0: Invalid `signature` in `thinking` block",
            true,
        ),
        (
            "messages.1.content.0: `thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified.",
            true,
        ),
        ("messages: too long", false),
    ] {
        let replies = vec![reply(0, false), refusal(message), refusal(message)];
        let (url, log) = stub(replies).await;
        let llm = Anthropic::builder()
            .api_key("k")
            .base_url(url)
            .build()
            .unwrap();
        let mut history = vec![Message::user("q0")];
        let ask = async |history: &[Message]| {
            let req = GenerateRequest::new(history);
            llm.stream(&req).collect::<Vec<_>>().await
        };
        let first: Result<Vec<Delta>, _> = ask(&history).await.into_iter().collect();
        let state = first.unwrap().into_iter().find_map(|d| match d {
            Delta::ProviderState(state) => Some(state),
            _ => None,
        });
        history.push(Message::assistant("answer 0").with_provider_state(state));
        history.push(Message::user("q1"));

        // One narration and one error, however often it was sent.
        let failed = ask(&history).await;
        assert!(
            matches!(
                failed.as_slice(),
                [
                    Ok(Delta::Thought(_)),
                    Err(LlmError::Status { status: 400, .. })
                ]
            ),
            "{message}: {failed:?}"
        );
        let sent = signatures(&log.lock().unwrap());
        let mut expected = vec![vec![], vec!["sig_0".to_owned()]];
        expected.extend(resent.then(Vec::new));
        assert_eq!(sent, expected, "{message}");
    }
}

/// One refusal, then the session goes on: the refused thinking stays out
/// and what the model thinks afterwards goes back.
#[tokio::test]
async fn a_session_is_refused_once_and_keeps_its_later_thinking() {
    // Whether the resent call's reply thinks: the restart is recorded
    // either way.
    for thinks in [true, false] {
        let mut resent = reply(1, true);
        if !thinks {
            let body = resent["body"].as_str().unwrap();
            let bare = body.replace("signature_delta", "ignored_delta");
            resent["body"] = bare.into();
        }
        let mut replies = vec![reply(0, false), refusal(BOUND), resent];
        replies.extend([reply(2, true), reply(3, false), reply(4, false)]);
        let (url, log) = stub(replies).await;
        let llm = Anthropic::builder()
            .api_key("k")
            .base_url(url)
            .build()
            .unwrap();
        let mut tools = Registry::builder();
        tools
            .register(FakeTool::new("dump").with_result("r"))
            .unwrap();
        let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
            .tools(tools.build().unwrap())
            .build();
        for (question, answer) in [("q0", "answer 0"), ("q1", "answer 3"), ("q2", "answer 4")] {
            assert_eq!(
                agent.answer("s", Message::user(question)).await.unwrap(),
                answer
            );
        }
        let mut expected: Vec<Vec<&str>> = vec![
            vec![],
            vec!["sig_0"],
            vec![],
            vec!["sig_1"],
            vec!["sig_1", "sig_2"],
            vec!["sig_1", "sig_2", "sig_3"],
        ];
        if !thinks {
            for sent in &mut expected {
                sent.retain(|s| *s != "sig_1");
            }
        }
        assert_eq!(
            signatures(&log.lock().unwrap()),
            expected,
            "thinks: {thinks}"
        );
    }
}
