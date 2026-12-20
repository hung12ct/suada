//! Phase 5 gate, provider half: for every recorded call, the Rust provider
//! sends through Chat Completions the request the Go provider sent (body,
//! path, headers) and streams the same output from the same transcript.
//!
//! Go has no Responses client, so that API is checked by the adapter's unit
//! tests, by the transcripts here, and by the agent suite (`agent.rs`).
//!
//! Where Rust deliberately differs from Go (fixes logged in the gopheragent
//! backlog), the expectation is adjusted in one named place here, with the
//! reason.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

#[path = "support/http.rs"]
mod http;
#[path = "support/outcome.rs"]
mod outcome;

use std::fmt::Write as _;
use std::num::NonZeroU32;
use std::time::Duration;

use serde_json::value::RawValue;
use serde_json::{Map, Value, json};
use suada_conformance::{fixtures_root, load_dir, normalize};
use suada_core::{
    Embedder as _, GenerateRequest, IncompleteKind, LlmError, LlmProvider as _, LlmResult, Message,
    StructuredOutput, TokenUsage,
};
use suada_openai::{
    Api, HeaderName, HeaderValue, JsonMode, OpenAi, OpenAiBuilder, ReasoningEffort, RetryPolicy,
};

use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use http::{Captured, stub};
use outcome::{Outcome, collect, tools};

// --- one case ---------------------------------------------------------------

async fn run(case: &Value) -> (Outcome, Vec<Captured>) {
    let replies = case["responses"].as_array().cloned().unwrap_or_default();
    let (url, log) = stub(replies).await;
    let llm = builder(case, &format!("{url}/v1/")).build().unwrap();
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
fn builder(case: &Value, url: &str) -> OpenAiBuilder {
    let mut b = if case["compat"] == true {
        OpenAi::compat("openai", url)
    } else {
        OpenAi::builder().api(Api::ChatCompletions).base_url(url)
    };
    b = b
        .api_key("test-key")
        .model(case["model"].as_str().unwrap())
        // Go sends each request once.
        .retry(RetryPolicy::NONE);
    if case["json_mode"] == "object" {
        b = b.json_mode(JsonMode::Object);
    }
    if case["image_input"] == true {
        b = b.image_input(true);
    }
    for (name, value) in case["headers"].as_object().into_iter().flatten() {
        let name = HeaderName::try_from(name.as_str()).unwrap();
        b = b.header(
            name,
            HeaderValue::from_str(value.as_str().unwrap()).unwrap(),
        );
    }
    if case["effort"] == "none" {
        b = b.reasoning_effort(ReasoningEffort::None);
    }
    if let Some(t) = case["temperature"].as_f64() {
        b = b.temperature(t);
    }
    if let Some(p) = case["top_p"].as_f64() {
        b = b.top_p(p);
    }
    b
}

// --- expectations -----------------------------------------------------------

/// Rewrites Go's recorded request body into what Rust sends, for the fixes
/// Rust makes on purpose:
/// - empty content (a turn that only calls tools, a tool with no output) is
///   an empty string: Go puts a space there, which the model reads;
/// - a tool with no required argument says nothing of it: Go writes an
///   empty `required` list;
/// - the object instruction quotes the schema as the caller wrote it: Go
///   re-encodes it with sorted keys.
fn rust_body(go: &Value) -> Value {
    let mut body = go.clone();
    for m in body["messages"].as_array_mut().unwrap() {
        if m["content"] == " " {
            m["content"] = "".into();
        }
    }
    for tool in body
        .get_mut("tools")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let parameters = tool["function"]["parameters"].as_object_mut().unwrap();
        if parameters.get("required") == Some(&json!([])) {
            parameters.remove("required");
        }
    }
    normalize(&mut body);
    body
}

#[derive(Debug, PartialEq)]
enum Expect {
    None,
    Incomplete(String, IncompleteKind, bool),
    Auth,
    Status(u16, Option<String>),
    Unrenderable,
    InvalidRequest,
}

fn expected_error(case: &Value) -> Expect {
    let Some(text) = case["call"].get("error").and_then(Value::as_str) else {
        return Expect::None;
    };
    if let Some(rest) = text.split("generation stopped early (").nth(1) {
        let reason = rest.split(')').next().unwrap().to_owned();
        let kind = match reason.as_str() {
            "length" => IncompleteKind::Truncated,
            "content_filter" => IncompleteKind::Blocked,
            _ => IncompleteKind::Other,
        };
        // Go returns the call the cap cut as if it were whole.
        let partial = case["name"] == "length_in_tool_call";
        return Expect::Incomplete(reason, kind, partial);
    }
    if text.contains("authentication or configuration failed") {
        return Expect::Auth;
    }
    if text.contains("media part") {
        return Expect::Unrenderable;
    }
    if text.contains("structured output requested") {
        return Expect::InvalidRequest;
    }
    // Go drops the code of an HTTP error, and everything but the message of
    // one inside the stream.
    let reply = &case["responses"][0];
    let body = reply["body"].as_str().unwrap();
    let error = body.rfind(r#"{"error""#).map(|at| &body[at..]).unwrap();
    let error: Value = serde_json::from_str(error.trim()).unwrap();
    let code = error["error"]["code"].as_str().map(str::to_owned);
    let status = match reply["status"].as_u64().unwrap() {
        200 => 500,
        status => u16::try_from(status).unwrap(),
    };
    assert!(text.contains(error["error"]["message"].as_str().unwrap()));
    Expect::Status(status, code)
}

fn classify(err: Option<&LlmError>) -> Expect {
    match err {
        None => Expect::None,
        Some(LlmError::Incomplete {
            reason,
            kind,
            partial_tool_call,
            ..
        }) => Expect::Incomplete(reason.clone(), *kind, *partial_tool_call),
        Some(LlmError::Auth { .. }) => Expect::Auth,
        Some(LlmError::Status { status, code, .. }) => {
            Expect::Status(*status, code.as_deref().map(str::to_owned))
        }
        Some(LlmError::UnrenderablePart { .. }) => Expect::Unrenderable,
        Some(LlmError::InvalidRequest { .. }) => Expect::InvalidRequest,
        Some(other) => panic!("unexpected error {other:?}"),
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
            let header = header.map(|(_, v)| v.as_str());
            assert_eq!(header, v.as_str(), "{name}: header {k}");
        }
        let mut body = got.body.clone();
        normalize(&mut body);
        let mut want = rust_body(&want["body"]);
        if name == "structured_object" {
            same_instruction(&mut body, &mut want);
        }
        assert_eq!(body, want, "{name}: request body");
    }

    let events = case["call"]["events"].as_array().unwrap();
    let text: String = events
        .iter()
        .filter(|e| e["type"] == "content")
        .map(|e| e["payload"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(got.text, text, "{name}: text");
    // Go narrates once connected, Rust before: it is there to fill the wait.
    if matches!(
        expected_error(case),
        Expect::Unrenderable | Expect::InvalidRequest
    ) {
        assert!(got.thoughts.is_empty(), "{name}: nothing was sent");
    } else {
        assert_eq!(got.thoughts, ["Analyzing with OpenAI..."], "{name}");
    }
    let result = &case["call"]["result"];
    let mut calls: Vec<(String, String, Value)> = result["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let field = |k: &str| c[k].as_str().unwrap().to_owned();
            let args = field("args");
            let args = serde_json::from_str(&args).unwrap_or(Value::String(args));
            (field("id"), field("name"), args)
        })
        .collect();
    if name == "length_in_tool_call" {
        // The last call is the one the cap cut.
        calls.pop();
    }
    assert_eq!(got.calls, calls, "{name}: tool calls");
    let usage = &result["usage"];
    let mut want_usage = TokenUsage::new(
        usage["prompt_tokens"].as_u64().unwrap(),
        usage["completion_tokens"].as_u64().unwrap(),
    );
    if name == "usage_with_cache" {
        // Go does not read the cached share.
        want_usage = want_usage.with_cache(3000, 200);
    }
    assert_eq!(got.usage, want_usage, "{name}: usage");
    assert_eq!(
        classify(got.error.as_ref()),
        expected_error(case),
        "{name}: error"
    );
}

/// Checks the object-mode instruction apart from its schema, which each
/// side serializes its own way, then drops it from both.
fn same_instruction(got: &mut Value, want: &mut Value) {
    let split = |body: &mut Value| {
        let last = body["messages"].as_array_mut().unwrap().pop().unwrap();
        assert_eq!(last["role"], "system");
        let text = last["content"].as_str().unwrap().to_owned();
        let (from, to) = (text.find('{').unwrap(), text.rfind('}').unwrap());
        let schema: Value = serde_json::from_str(&text[from..=to]).unwrap();
        (text[..from].to_owned(), schema, text[to + 1..].to_owned())
    };
    assert_eq!(split(got), split(want));
}

fn cases() -> Vec<Value> {
    let fixture = load_dir(&fixtures_root().join("openai"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "openai.provider")
        .unwrap_or_else(|| panic!("no openai.provider fixture; run the Go harness"));
    fixture.payload["cases"].as_array().unwrap().clone()
}

#[tokio::test]
async fn openai_provider_matches_go() {
    let cases = cases();
    assert!(cases.len() >= 23);
    for case in &cases {
        let (got, requests) = run(case).await;
        check(case, &got, &requests);
    }
}

// --- Rust only ----------------------------------------------------------------

fn sse(events: &[Value], end: &str) -> Value {
    let mut body = String::new();
    for e in events {
        write!(body, "data: {e}\n\n").unwrap();
    }
    body.push_str(end);
    json!({"status": 200, "headers": {"content-type": "text/event-stream"}, "body": body})
}

fn error(status: u16, code: &str) -> Value {
    let body = json!({"error": {"type": code, "code": code, "message": "m"}}).to_string();
    let headers = json!({"retry-after-ms": "1", "x-request-id": "req_1"});
    json!({"status": status, "headers": headers, "body": body})
}

/// The tool loop the Responses API asks for: the reply's reasoning goes
/// back in place, with nothing stored on the server.
#[tokio::test]
async fn reasoning_carries_over_a_tool_loop() {
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"});
    let call = json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "weather",
                      "arguments": "{\"city\":\"Hue\"}", "status": "completed"});
    let first = sse(
        &[
            json!({"type": "response.output_item.done", "item": reasoning}),
            json!({"type": "response.output_item.done", "item": call}),
            json!({"type": "response.completed", "response": {"usage": {"input_tokens": 5, "output_tokens": 9}}}),
        ],
        "",
    );
    let done = sse(&[json!({"type": "response.completed", "response": {}})], "");
    let (url, log) = stub(vec![first, done]).await;
    let llm = OpenAi::builder()
        .api_key("k")
        .base_url(url)
        .build()
        .unwrap();

    let ask = Message::user("Weather in Hue?");
    let msgs = [ask.clone()];
    let reply = LlmResult::collect(llm.stream(&GenerateRequest::new(&msgs))).await;
    let reply = reply.unwrap().into_message();
    let msgs = [ask, reply, Message::tool_result("call_1", "sunny")];
    let second = LlmResult::collect(llm.stream(&GenerateRequest::new(&msgs))).await;
    second.unwrap();

    let log = log.lock().unwrap();
    assert_eq!(log[1].path, "/responses");
    assert_eq!(log[1].body["store"], false);
    assert_eq!(
        log[1].body["input"],
        json!([
            {"role": "user", "content": "Weather in Hue?"},
            reasoning,
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "weather",
             "arguments": "{\"city\":\"Hue\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
        ])
    );
}

/// `DeepSeek` and `OpenRouter` want their reasoning back, each under the
/// name it came in, and only from the endpoint that wrote it.
#[tokio::test]
async fn a_compatible_endpoint_gets_its_own_reasoning_back() {
    let details = json!([{"type": "reasoning.text", "index": 0, "text": "hm", "signature": "s"}]);
    for (sent, back) in [
        (
            json!({"reasoning_content": "hm"}),
            json!({"reasoning_content": "hm"}),
        ),
        (json!({"reasoning": "hm"}), json!({"reasoning": "hm"})),
        (
            json!({"reasoning": "hm", "reasoning_details": details}),
            json!({"reasoning_details": details}),
        ),
    ] {
        let reply = sse(
            &[
                json!({"choices": [{"delta": sent}]}),
                json!({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
            ],
            "data: [DONE]\n\n",
        );
        let (url, log) = stub(vec![reply.clone(), reply.clone(), reply]).await;
        let llm = |name: &str| OpenAi::compat(name, &url).model("m").build().unwrap();
        let (mine, other) = (llm("mine"), llm("other"));
        let mut msgs = vec![Message::user("q")];
        let reply = LlmResult::collect(mine.stream(&GenerateRequest::new(&msgs))).await;
        msgs.push(reply.unwrap().into_message());
        for llm in [&mine, &other] {
            let next = LlmResult::collect(llm.stream(&GenerateRequest::new(&msgs))).await;
            next.unwrap();
        }
        let log = log.lock().unwrap();
        let mut want = json!({"role": "assistant", "content": "ok"});
        assert_eq!(log[2].body["messages"][1], want, "not another's");
        let fields: Map<_, _> = back.as_object().unwrap().clone();
        want.as_object_mut().unwrap().extend(fields);
        assert_eq!(log[1].body["messages"][1], want);
    }
}

#[tokio::test]
async fn transient_errors_are_resent_and_a_spent_account_is_not() {
    let ok = sse(&[json!({"type": "response.completed", "response": {}})], "");
    let replies = vec![
        error(503, "server_is_overloaded"),
        error(429, "rate_limit_exceeded"),
        ok,
        error(429, "insufficient_quota"),
    ];
    let (url, log) = stub(replies).await;
    let llm = OpenAi::builder()
        .api_key("k")
        .base_url(url)
        .build()
        .unwrap();
    let msgs = [Message::user("hi")];
    let req = GenerateRequest::new(&msgs);
    let first = collect(llm.stream(&req)).await;
    assert!(first.error.is_none());
    let second = collect(llm.stream(&req)).await;
    match second.error {
        Some(
            ref err @ LlmError::Status {
                status: 429,
                ref request_id,
                ..
            },
        ) => {
            assert_eq!(request_id.as_deref(), Some("req_1"));
            assert!(!err.is_transient());
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(log.lock().unwrap().len(), 4, "three tries, then one");
}

/// A server may send the last event and leave the body open.
#[tokio::test]
async fn an_open_body_does_not_hold_the_end_back() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut conn, _) = listener.accept().await.unwrap();
        let mut buf = [0; 4096];
        let _ = conn.read(&mut buf).await.unwrap();
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n";
        conn.write_all(head.as_bytes()).await.unwrap();
        conn.write_all(b"data: [DONE]\n\n").await.unwrap();
        // Returns once the client hangs up.
        let _ = conn.read(&mut buf).await;
    });
    let llm = OpenAi::compat("t", url).model("m").build().unwrap();
    let msgs = [Message::user("hi")];
    let req = GenerateRequest::new(&msgs);
    let call = tokio::time::timeout(Duration::from_secs(20), collect(llm.stream(&req)));
    assert!(call.await.unwrap().error.is_none());
    server.await.unwrap();
}

/// A redirect would take the prompt, and Azure's `api-key`, to another host.
#[tokio::test]
async fn redirects_are_not_followed() {
    let (other, seen) = stub(Vec::new()).await;
    let location = json!({"location": format!("{other}/x")});
    let reply = json!({"status": 307, "headers": location, "body": ""});
    let (url, _) = stub(vec![reply]).await;
    let llm = OpenAi::builder()
        .base_url(url)
        .header(
            HeaderName::from_static("api-key"),
            HeaderValue::from_static("k"),
        )
        .build()
        .unwrap();
    let msgs = [Message::user("hi")];
    let out = collect(llm.stream(&GenerateRequest::new(&msgs))).await;
    assert!(matches!(
        out.error,
        Some(LlmError::Status { status: 307, .. })
    ));
    assert_eq!(seen.lock().unwrap().len(), 0);
}

/// `DeepSeek` refuses a conversation with reasoning on some replies only.
#[tokio::test]
async fn replies_without_reasoning_say_so_beside_ones_with_it() {
    let reply = |delta: Value| {
        let chunk = json!({"choices": [{"delta": delta, "finish_reason": "stop"}]});
        sse(&[chunk], "data: [DONE]\n\n")
    };
    let thought = reply(json!({"reasoning_content": "hm", "content": "ok"}));
    let (url, log) = stub(vec![thought, reply(json!({"content": "ok"}))]).await;
    let llm = OpenAi::compat("t", url).model("m").build().unwrap();
    let mut msgs = vec![
        Message::user("q"),
        Message::assistant("a"),
        Message::user("q"),
    ];
    let first = LlmResult::collect(llm.stream(&GenerateRequest::new(&msgs))).await;
    msgs.push(first.unwrap().into_message());
    msgs.push(Message::user("q"));
    let second = LlmResult::collect(llm.stream(&GenerateRequest::new(&msgs))).await;
    second.unwrap();
    let log = log.lock().unwrap();
    assert!(
        log[0].body["messages"][1]
            .get("reasoning_content")
            .is_none()
    );
    assert_eq!(log[1].body["messages"][1]["reasoning_content"], "");
    assert_eq!(log[1].body["messages"][3]["reasoning_content"], "hm");
}

#[tokio::test]
async fn embeddings_come_back_in_order() {
    let body = json!({"data": [
        {"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}
    ]});
    let reply = |body: &Value| json!({"status": 200, "body": body.to_string()});
    let (url, log) = stub(vec![reply(&body), reply(&json!({"data": []}))]).await;
    let embedder = OpenAi::compat("local", format!("{url}/v1"))
        .build_embedder("embed-small")
        .unwrap()
        .with_dimensions(NonZeroU32::new(2).unwrap());
    let vectors = embedder.embed(&["a", "b"]).await.unwrap();
    assert_eq!(vectors, [[1.0, 0.0], [0.0, 1.0]]);
    let short = embedder.embed(&["a"]).await.unwrap_err();
    assert!(matches!(short, LlmError::Protocol { .. }));
    assert_eq!(embedder.embed(&[]).await.unwrap().len(), 0);
    let empty = embedder.embed(&["a", ""]).await.unwrap_err();
    assert!(matches!(empty, LlmError::InvalidRequest { .. }));

    let log = log.lock().unwrap();
    assert_eq!(log.len(), 2, "no request for no text");
    assert_eq!(log[0].path, "/v1/embeddings");
    let want = json!({"model": "embed-small", "input": ["a", "b"], "encoding_format": "float", "dimensions": 2});
    assert_eq!(log[0].body, want);
    assert!(!log[0].headers.iter().any(|(k, _)| k == "authorization"));
}

/// The text fields of a multipart body, by name, and its file part's head.
fn form_fields(body: &Value) -> (Vec<(String, String)>, String) {
    let text = body.as_str().unwrap();
    let mut fields = Vec::new();
    let mut file = String::new();
    for part in text.split("--").skip(1) {
        let Some((head, value)) = part.split_once("\r\n\r\n") else {
            continue;
        };
        let name = head
            .split("name=\"")
            .nth(1)
            .and_then(|r| r.split('"').next());
        match name {
            Some("file") => head.clone_into(&mut file),
            Some(name) => fields.push((name.to_owned(), value.trim_end().to_owned())),
            None => {}
        }
    }
    (fields, file)
}

#[tokio::test]
async fn a_transcription_uploads_one_form_and_reads_timings() {
    use suada_core::audio::{Clip, TranscribeError, TranscribeOptions, Transcriber};

    let verbose = json!({"text": " hi there ", "language": "english", "duration": 1.5,
        "segments": [{"id": 0, "start": 0.0, "end": 1.5, "text": " hi there"}]});
    let busy = json!({"status": 503, "body": "{}"});
    let ok = json!({"status": 200, "body": verbose.to_string()});
    let (url, log) = stub(vec![busy, ok]).await;
    let transcriber = OpenAi::compat("local", format!("{url}/v1"))
        .retry(
            suada_openai::RetryPolicy::default()
                .with_max_retries(1)
                .with_backoff(std::time::Duration::ZERO, std::time::Duration::ZERO),
        )
        .build_transcriber("whisper-large-v3")
        .unwrap();
    let clip = Clip::new("audio/webm;codecs=opus", vec![7_u8; 300]);
    let options = TranscribeOptions {
        language: Some("en".into()),
        prompt: Some("Rust".into()),
    };
    let got = transcriber.transcribe(&clip, &options).await.unwrap();
    assert_eq!(got.text, "hi there");
    assert_eq!(got.segments.len(), 1);
    assert_eq!(got.duration, Some(std::time::Duration::from_millis(1500)));

    let log = log.lock().unwrap().clone();
    assert_eq!(log.len(), 2, "retried once");
    let sent = &log[1];
    assert_eq!(sent.path, "/v1/audio/transcriptions");
    let types: Vec<_> = sent
        .headers
        .iter()
        .filter(|(k, _)| k == "content-type")
        .collect();
    assert_eq!(types.len(), 1, "{types:?}");
    assert!(types[0].1.starts_with("multipart/form-data; boundary="));
    let (fields, file) = form_fields(&sent.body);
    let field = |name: &str| {
        fields
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(field("model"), Some("whisper-large-v3"));
    assert_eq!(field("response_format"), Some("verbose_json"));
    assert_eq!(field("timestamp_granularities[]"), Some("segment"));
    assert_eq!(field("language"), Some("en"));
    assert_eq!(field("prompt"), Some("Rust"));
    assert!(file.contains("filename=\"clip.webm\""), "{file}");
    assert!(file.contains("audio/webm"), "{file}");
    assert!(
        sent.body.as_str().unwrap().contains(&"\u{7}".repeat(300)),
        "the clip whole"
    );

    // OpenAI itself: its own field names and limits, checked before upload.
    let (url, log) = stub(vec![json!({"status": 200, "body": r#"{"text":"ok"}"#})]).await;
    let openai = || {
        OpenAi::builder()
            .api_key("k")
            .base_url(format!("{url}/v1"))
            .build_transcriber(suada_openai::DEFAULT_TRANSCRIPTION_MODEL)
            .unwrap()
    };
    let aac = openai()
        .transcribe(&Clip::new("audio/aac", "x"), &options)
        .await;
    assert!(matches!(
        aac,
        Err(TranscribeError::UnsupportedFormat {
            backend: Some(_),
            ..
        })
    ));
    let huge = Clip::new("audio/wav", vec![0_u8; (25 << 20) + 1]);
    let huge = openai().transcribe(&huge, &options).await;
    assert!(matches!(huge, Err(TranscribeError::TooLarge { .. })));
    // The limit counts the whole request, so a clip just under 25 MiB is
    // refused too: the form around it would pass the limit.
    let edge = Clip::new("audio/wav", vec![0_u8; (25 << 20) - 100]);
    let edge = openai().transcribe(&edge, &options).await;
    assert!(
        matches!(edge, Err(TranscribeError::TooLarge { limit, .. }) if limit < (25 << 20) - 4096),
        "{edge:?}"
    );
    let empty = openai()
        .transcribe(&Clip::new("audio/wav", ""), &options)
        .await;
    assert!(matches!(empty, Err(TranscribeError::NoAudio)));
    let got = openai().transcribe(&clip, &options).await.unwrap();
    assert_eq!(got, suada_core::audio::Transcript::new("ok"));
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1, "nothing refused was sent");
    let (fields, _) = form_fields(&log[0].body);
    let names: Vec<_> = fields.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(names, ["model", "response_format", "languages[]", "prompt"]);
}
