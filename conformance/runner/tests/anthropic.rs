//! Phase 3 gate, Anthropic half: for every recorded call, the Rust provider
//! sends the request the Go provider sent (body, path, headers, retries)
//! and streams the same output from the same SSE transcript.
//!
//! Each case serves its scripted replies from an in-process HTTP stub.
//! Where Rust deliberately differs from Go (fixes logged in the
//! gopheragent backlog), the expectation is adjusted in one named place
//! here, with the reason.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::fmt::Write as _;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_anthropic::{Anthropic, Effort, HeaderName, HeaderValue};
use suada_conformance::{fixtures_root, load_dir, normalize};
use suada_core::{
    BoxStream, Delta, GenerateRequest, IncompleteKind, LlmError, LlmProvider, LlmResult, Message,
    ProviderState, StructuredOutput, TokenUsage, ToolSpec,
};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};

// --- HTTP stub ------------------------------------------------------------

#[derive(Debug, Clone)]
struct Captured {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Value,
}

/// Serves `responses` in order, one per connection, recording requests.
async fn stub(responses: Vec<Value>) -> (String, Arc<Mutex<Vec<Captured>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&log);
    tokio::spawn(async move {
        for i in 0.. {
            let Ok((conn, _)) = listener.accept().await else {
                return;
            };
            let reply = responses.get(i).cloned();
            serve(conn, reply, &seen).await;
        }
    });
    (url, log)
}

async fn serve(mut conn: TcpStream, reply: Option<Value>, log: &Mutex<Vec<Captured>>) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        let n = conn.read(&mut chunk).await.unwrap();
        assert_ne!(n, 0, "client closed before sending headers");
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8(buf[..head_end].to_vec()).unwrap();
    let mut lines = head.split("\r\n");
    let mut request_line = lines.next().unwrap().split(' ');
    let (method, path) = (request_line.next().unwrap(), request_line.next().unwrap());
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(": "))
        .map(|(k, v)| (k.to_ascii_lowercase(), v.to_owned()))
        .collect();
    let len: usize = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .map_or(0, |(_, v)| v.parse().unwrap());
    let mut body = buf[head_end..].to_vec();
    while body.len() < len {
        let n = conn.read(&mut chunk).await.unwrap();
        body.extend_from_slice(&chunk[..n]);
    }
    log.lock().unwrap().push(Captured {
        method: method.to_owned(),
        path: path.to_owned(),
        headers,
        body: serde_json::from_slice(&body).unwrap(),
    });

    let reply = reply.unwrap_or_else(|| json!({"status": 599, "body": ""}));
    let status = reply["status"].as_u64().unwrap();
    let text = reply["body"].as_str().unwrap();
    let mut out = format!(
        "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n",
        text.len()
    );
    for (k, v) in reply["headers"].as_object().into_iter().flatten() {
        write!(out, "{k}: {}\r\n", v.as_str().unwrap()).unwrap();
    }
    out.push_str("\r\n");
    out.push_str(text);
    conn.write_all(out.as_bytes()).await.unwrap();
    conn.shutdown().await.unwrap();
}

// --- one case ---------------------------------------------------------------

/// What one call streamed.
#[derive(Debug, Default)]
struct Outcome {
    thoughts: Vec<String>,
    text: String,
    calls: Vec<(String, String, Value)>,
    usage: TokenUsage,
    state: Option<ProviderState>,
    error: Option<LlmError>,
}

async fn run(case: &Value) -> (Outcome, Vec<Captured>) {
    let replies = case["responses"].as_array().cloned().unwrap_or_default();
    let (url, log) = stub(replies).await;
    let llm = provider(case, url);
    let messages: Vec<Message> = serde_json::from_value(case["messages"].clone()).unwrap();
    let tools = tools(case);
    let so = case.get("structured_output").map(|so| {
        let schema = RawValue::from_string(so["schema"].to_string()).unwrap();
        StructuredOutput::new(so["name"].as_str().unwrap(), schema)
            .with_strict(so["strict"].as_bool().unwrap_or(false))
    });
    let mut req = GenerateRequest::new(&messages).with_tools(&tools);
    if let Some(so) = &so {
        req = req.with_structured_output(so);
    }
    if let Some(n) = case["thinking_budget"].as_u64() {
        req = req.with_thinking_budget(NonZeroU32::new(u32::try_from(n).unwrap()).unwrap());
    }
    let out = collect(llm.stream(&req)).await;
    let captured = log.lock().unwrap().clone();
    (out, captured)
}

/// The provider a case configures, pointed at the stub.
fn provider(case: &Value, url: String) -> Anthropic {
    let mut b = Anthropic::builder()
        .api_key("test-key")
        .base_url(url)
        .model(case["model"].as_str().unwrap())
        .max_tokens(u32::try_from(case["max_tokens"].as_u64().unwrap()).unwrap());
    if let Some(e) = case["effort"].as_str() {
        b = b.effort(match e {
            "low" => Effort::Low,
            "medium" => Effort::Medium,
            "high" => Effort::High,
            "xhigh" => Effort::XHigh,
            "max" => Effort::Max,
            other => Effort::Other(other.to_owned()),
        });
    }
    if let Some(t) = case["temperature"].as_f64() {
        b = b.temperature(t);
    }
    if let Some(p) = case["top_p"].as_f64() {
        b = b.top_p(p);
    }
    b.build().unwrap()
}

/// The case's tools, sorted by name as Go's registry hands them over.
fn tools(case: &Value) -> Vec<ToolSpec> {
    let mut tools: Vec<ToolSpec> = case["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            let schema = RawValue::from_string(t["schema"].to_string()).unwrap();
            ToolSpec::new(
                t["name"].as_str().unwrap(),
                t["description"].as_str().unwrap(),
                schema,
            )
        })
        .collect();
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    tools
}

/// Drains a response, checking that an error is its last item.
async fn collect(mut stream: BoxStream<'_, Result<Delta, LlmError>>) -> Outcome {
    let mut out = Outcome::default();
    while let Some(item) = stream.next().await {
        match item {
            Ok(Delta::Thought(t)) => out.thoughts.push(t),
            Ok(Delta::Text(t)) => out.text.push_str(&t),
            Ok(Delta::ToolCall(c)) => out.calls.push((
                c.id,
                c.name,
                serde_json::from_str(&c.arguments).unwrap_or(Value::String(c.arguments)),
            )),
            Ok(Delta::Usage(u)) => out.usage += u,
            Ok(Delta::ProviderState(state)) => {
                assert!(out.state.replace(state).is_none(), "one state per reply");
            }
            Ok(other) => panic!("unexpected delta {other:?}"),
            Err(e) => {
                out.error = Some(e);
                assert!(
                    stream.next().await.is_none(),
                    "an error must end the stream"
                );
                break;
            }
        }
    }
    out
}

// --- expectations -----------------------------------------------------------

/// Rewrites Go's recorded request body into what Rust sends, for the fixes
/// Rust makes on purpose:
/// - consecutive same-role messages merge: Go sends each tool result as
///   its own user message, which the API documents as teaching the model
///   to stop calling tools in parallel;
/// - `"properties": null` in a tool's input schema is dropped: Go writes
///   it for a schema without properties, and JSON Schema requires an
///   object there;
/// - a base64 `data:` URI image becomes a base64 source: URL sources must
///   be fetchable.
fn rust_body(go: &Value) -> Value {
    let mut body = go.clone();
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        let mut merged: Vec<Value> = Vec::with_capacity(messages.len());
        for m in messages.drain(..) {
            match merged.last_mut() {
                Some(prev) if prev["role"] == m["role"] => {
                    let blocks = m["content"].as_array().unwrap().clone();
                    prev["content"].as_array_mut().unwrap().extend(blocks);
                }
                _ => merged.push(m),
            }
        }
        for m in &mut merged {
            for block in m["content"].as_array_mut().unwrap() {
                data_uri_to_base64(block);
            }
        }
        *messages = merged;
    }
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        for t in tools {
            let schema = t["input_schema"].as_object_mut().unwrap();
            if schema.get("properties") == Some(&Value::Null) {
                schema.remove("properties");
            }
        }
    }
    normalize(&mut body);
    body
}

fn data_uri_to_base64(block: &mut Value) {
    let Some(url) = block.pointer("/source/url").and_then(Value::as_str) else {
        return;
    };
    let Some((mime, data)) = url
        .strip_prefix("data:")
        .and_then(|r| r.split_once(','))
        .and_then(|(m, d)| Some((m.strip_suffix(";base64")?, d)))
    else {
        return;
    };
    block["source"] = json!({"type": "base64", "media_type": mime, "data": data});
}

/// The error Rust must end with, from Go's error text and cap event.
#[derive(Debug, PartialEq)]
enum Expect {
    None,
    Incomplete {
        reason: String,
        kind: IncompleteKind,
        max_tokens: Option<u32>,
        partial_tool_call: bool,
    },
    Auth,
    Status(u16),
    Unrenderable,
    InvalidRequest,
}

fn expected_error(case: &Value) -> Expect {
    let call = &case["call"];
    let Some(text) = call.get("error").and_then(Value::as_str) else {
        return Expect::None;
    };
    let limit = call["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["type"] == "limit_exhausted");
    if let Some(rest) = text.split("generation stopped early (").nth(1) {
        let reason = rest.split(')').next().unwrap().to_owned();
        let kind = match reason.as_str() {
            "max_tokens" => IncompleteKind::Truncated,
            "model_context_window_exceeded" => IncompleteKind::ContextWindow,
            "refusal" => IncompleteKind::Blocked,
            _ => IncompleteKind::Other,
        };
        return Expect::Incomplete {
            reason,
            kind,
            max_tokens: limit
                .map(|l| u32::try_from(l["payload"]["limit"].as_u64().unwrap()).unwrap()),
            partial_tool_call: limit
                .is_some_and(|l| l["payload"]["reason"] == "incomplete_tool_use"),
        };
    }
    if text.contains("authentication or configuration failed") {
        return Expect::Auth;
    }
    if text.contains("media part") {
        return Expect::Unrenderable;
    }
    if text.contains("corrupt tool call args") {
        return Expect::InvalidRequest;
    }
    // Go wraps a mid-stream error event as an opaque string; Rust
    // classifies it by the status the API documents for its type.
    if text.contains("overloaded_error") && text.contains("while streaming") {
        return Expect::Status(529);
    }
    let status = text
        .split("\": ")
        .nth(1)
        .and_then(|s| s.get(..3))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("unclassified Go error: {text}"));
    Expect::Status(status)
}

fn classify(err: Option<&LlmError>) -> Expect {
    match err {
        None => Expect::None,
        Some(LlmError::Incomplete {
            reason,
            kind,
            max_tokens,
            partial_tool_call,
            ..
        }) => Expect::Incomplete {
            reason: reason.clone(),
            kind: *kind,
            max_tokens: *max_tokens,
            partial_tool_call: *partial_tool_call,
        },
        Some(LlmError::Auth { .. }) => Expect::Auth,
        Some(LlmError::Status { status, .. }) => Expect::Status(*status),
        Some(LlmError::UnrenderablePart { .. }) => Expect::Unrenderable,
        Some(LlmError::InvalidRequest { .. }) => Expect::InvalidRequest,
        Some(other) => panic!("unexpected error {other:?}"),
    }
}

/// Usage Rust must report. Go's own numbers are kept except where Rust
/// fixes them: cache tokens count as prompt tokens, a soft truncation
/// still reads the final usage, and a mid-stream failure reports the
/// input already billed.
fn expected_usage(case: &Value) -> TokenUsage {
    match case["name"].as_str().unwrap() {
        "usage_with_cache" => TokenUsage::new(5 + 200 + 3000, 7).with_cache(3000, 200),
        "max_tokens_in_tool_use" => TokenUsage::new(10, 1024),
        "stream_error_event" => TokenUsage::new(10, 1),
        _ => {
            let u = &case["call"]["result"]["usage"];
            TokenUsage::new(
                u["prompt_tokens"].as_u64().unwrap(),
                u["completion_tokens"].as_u64().unwrap(),
            )
        }
    }
}

fn check(case: &Value, got: &Outcome, requests: &[Captured]) {
    let name = case["name"].as_str().unwrap();
    let want_requests = case["requests"].as_array().unwrap();
    assert_eq!(requests.len(), want_requests.len(), "{name}: request count");
    for (want, got) in want_requests.iter().zip(requests) {
        assert_eq!(got.method, want["method"], "{name}");
        assert_eq!(got.path, want["path"], "{name}");
        for (k, v) in want["headers"].as_object().unwrap() {
            let header = got.headers.iter().find(|(h, _)| h.eq_ignore_ascii_case(k));
            assert_eq!(
                header.map(|(_, v)| v.as_str()),
                v.as_str(),
                "{name}: header {k}"
            );
        }
        let mut body = got.body.clone();
        normalize(&mut body);
        assert_eq!(body, rust_body(&want["body"]), "{name}: request body");
    }

    let events = case["call"]["events"].as_array().unwrap();
    let of = |kind: &'static str| events.iter().filter(move |e| e["type"] == kind);
    let go_thoughts: Vec<&str> = of("thought")
        .map(|e| e["payload"]["message"].as_str().unwrap())
        .collect();
    // Rust also streams thinking text as thoughts; Go drops it.
    let narration: Vec<&str> = got
        .thoughts
        .iter()
        .map(String::as_str)
        .filter(|t| t.starts_with("Analyzing with Claude"))
        .collect();
    assert_eq!(narration, go_thoughts, "{name}: narration");
    let go_text: String = of("content")
        .map(|e| e["payload"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(got.text, go_text, "{name}: text");
    // Go's ready events are the calls that completed; its result list also
    // carries a call the cap cut, with `{}` arguments, which Rust drops.
    let go_calls: Vec<(String, String, Value)> = of("tool_call_ready")
        .map(|e| {
            let p = &e["payload"];
            (
                p["id"].as_str().unwrap().to_owned(),
                p["name"].as_str().unwrap().to_owned(),
                serde_json::from_str(p["args"].as_str().unwrap()).unwrap(),
            )
        })
        .collect();
    assert_eq!(got.calls, go_calls, "{name}: tool calls");
    assert_eq!(got.usage, expected_usage(case), "{name}: usage");
    assert_eq!(
        classify(got.error.as_ref()),
        expected_error(case),
        "{name}: error"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn anthropic_provider_matches_go() {
    let fixture = load_dir(&fixtures_root().join("anthropic"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "anthropic.provider")
        .expect("no anthropic.provider fixture; run the Go harness");
    let cases = fixture.payload["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for case in cases {
        let (got, requests) = run(case).await;
        check(case, &got, &requests);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn thinking_text_streams_as_thoughts() {
    let fixture = load_dir(&fixtures_root().join("anthropic")).unwrap();
    let case = fixture[0].payload["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "thinking_adaptive")
        .unwrap();
    let (got, _) = run(case).await;
    assert_eq!(
        got.thoughts,
        [
            "Analyzing with Claude (claude-opus-5-5)...",
            "Let me think."
        ]
    );
    // Rust-only: the signed thinking block is kept for the next turn.
    let state = got.state.expect("thinking leaves provider state");
    assert_eq!(state.provider, "anthropic");
    assert_eq!(
        serde_json::from_slice::<Value>(&state.data).unwrap(),
        json!([
            {"type": "thinking", "thinking": "Let me think.", "signature": "sig_abc"},
            {"type": "text", "text": "Done."}
        ])
    );
}

fn sse(events: &[Value]) -> Value {
    let mut body = String::new();
    for e in events {
        write!(
            body,
            "event: {}\ndata: {e}\n\n",
            e["type"].as_str().unwrap()
        )
        .unwrap();
    }
    json!({"status": 200, "headers": {"content-type": "text/event-stream"}, "body": body})
}

fn start(index: usize, block: &Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": block})
}

fn delta(index: usize, delta: &Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

fn stop(index: usize) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

/// Rust-only (the Go reference keeps no thinking): a tool-loop turn's
/// signed thinking goes back in place, byte for byte, on the next request,
/// and an edited reply goes back without it.
#[tokio::test]
async fn thinking_blocks_replay_on_the_next_turn() {
    let first = sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 5}}}),
        start(0, &json!({"type": "redacted_thinking", "data": "enc=="})),
        stop(0),
        start(
            1,
            &json!({"type": "thinking", "thinking": "", "signature": ""}),
        ),
        delta(
            1,
            &json!({"type": "thinking_delta", "thinking": "Need the weather.\n"}),
        ),
        delta(1, &json!({"type": "signature_delta", "signature": "sig_1"})),
        stop(1),
        start(2, &json!({"type": "text", "text": ""})),
        delta(2, &json!({"type": "text_delta", "text": "Checking "})),
        delta(2, &json!({"type": "text_delta", "text": "now."})),
        stop(2),
        start(
            3,
            &json!({"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}),
        ),
        delta(
            3,
            &json!({"type": "input_json_delta", "partial_json": "{\"city\":\"Hue\"}"}),
        ),
        stop(3),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ]);
    let done = sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 9}}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_stop"}),
    ]);
    let (url, log) = stub(vec![first, done.clone(), done]).await;
    let llm = Anthropic::builder()
        .api_key("k")
        .base_url(url)
        .build()
        .unwrap();

    let ask = [Message::user("Weather in Hue?")];
    let reply = LlmResult::collect(llm.stream(&GenerateRequest::new(&ask)))
        .await
        .unwrap()
        .into_message();
    assert_eq!(reply.content, "Checking now.");

    let mut history = vec![
        ask[0].clone(),
        reply,
        Message::tool_result("toolu_1", "sunny"),
    ];
    LlmResult::collect(llm.stream(&GenerateRequest::new(&history)))
        .await
        .unwrap();
    // Edited after the fact: the signature no longer matches the turn.
    history[1].content = "Checking.".into();
    LlmResult::collect(llm.stream(&GenerateRequest::new(&history)))
        .await
        .unwrap();

    let log = log.lock().unwrap();
    assert_eq!(
        log[1].body["messages"][1],
        json!({"role": "assistant", "content": [
            {"type": "redacted_thinking", "data": "enc=="},
            {"type": "thinking", "thinking": "Need the weather.\n", "signature": "sig_1"},
            {"type": "text", "text": "Checking now."},
            {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Hue"}}
        ]})
    );
    assert_eq!(
        log[2].body["messages"][1],
        json!({"role": "assistant", "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Hue"}}
        ]})
    );
}

/// Serves every request on a connection, keeping it open, with a chunked
/// body whose terminating chunk comes a moment after `message_stop`, as a
/// real server's may. Counts the connections accepted.
async fn keep_alive_stub(sse: &'static str) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let conns = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&conns);
    tokio::spawn(async move {
        while let Ok((mut conn, _)) = listener.accept().await {
            counted.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                loop {
                    // A request: its head, then a content-length body.
                    let head_end = loop {
                        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break i + 4;
                        }
                        match conn.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length: "))
                        .map_or(0, |v| v.trim().parse().unwrap());
                    while buf.len() < head_end + len {
                        match conn.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    }
                    buf.drain(..head_end + len);
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{sse}\r\n",
                        sse.len()
                    );
                    conn.write_all(reply.as_bytes()).await.unwrap();
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    conn.write_all(b"0\r\n\r\n").await.unwrap();
                }
            });
        }
    });
    (url, conns)
}

#[tokio::test]
async fn a_finished_stream_leaves_its_connection_for_the_next_call() {
    const SSE: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    let (url, conns) = keep_alive_stub(SSE).await;
    let llm = Anthropic::builder()
        .api_key("test-key")
        .base_url(url)
        .build()
        .unwrap();
    let messages = [Message::user("hi")];
    for _ in 0..2 {
        let out = collect(llm.stream(&GenerateRequest::new(&messages))).await;
        assert_eq!((out.text.as_str(), out.error.is_none()), ("hi", true));
    }
    assert_eq!(
        conns.load(Ordering::SeqCst),
        1,
        "the second call reused the connection"
    );
}

#[tokio::test]
async fn extra_headers_and_body_fields_reach_the_wire() {
    let reply = sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 1}}}),
        json!({"type": "message_stop"}),
    ]);
    let (url, log) = stub(vec![reply]).await;
    let mut fields = serde_json::Map::new();
    fields.insert("metadata".into(), json!({"user_id": "u1"}));
    let llm = Anthropic::builder()
        .api_key("k")
        .base_url(url)
        .header(
            HeaderName::from_static("anthropic-beta"),
            HeaderValue::from_static("a-feature"),
        )
        .extra_body(fields)
        .build()
        .unwrap();
    let ask = [Message::user("hi")];
    LlmResult::collect(llm.stream(&GenerateRequest::new(&ask)))
        .await
        .unwrap();
    let log = log.lock().unwrap();
    assert_eq!(log[0].body["metadata"], json!({"user_id": "u1"}));
    assert!(
        log[0]
            .headers
            .iter()
            .any(|(k, v)| k == "anthropic-beta" && v == "a-feature")
    );
}
