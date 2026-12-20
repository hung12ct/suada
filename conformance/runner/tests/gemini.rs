//! Phase 9 gate, Gemini half: for every recorded call, the Rust adapter
//! sends the request the Go provider sent (path, headers, body) and reads
//! the same output from the same stream; the embedder and transcriber
//! likewise.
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

use serde_json::value::RawValue;
use serde_json::{Map, Value, json};
use suada_conformance::{fixtures_root, load_dir, normalize};
use suada_core::audio::{Clip, TranscribeOptions, Transcriber as _};
use suada_core::{
    Embedder as _, GenerateRequest, IncompleteKind, LlmError, LlmProvider as _, Message,
    StructuredOutput, TokenUsage,
};
use suada_gemini::{Gemini, GeminiBuilder, RetryPolicy};

use http::{Captured, stub};
use outcome::{Outcome, collect, tools};

// --- one case ---------------------------------------------------------------

fn builder(url: &str) -> GeminiBuilder {
    Gemini::builder()
        .api_key("test-key")
        .base_url(url)
        // Go sends each request once.
        .retry(RetryPolicy::NONE)
}

async fn run_chat(case: &Value) -> (Outcome, Vec<Captured>) {
    let replies = case["responses"].as_array().cloned().unwrap_or_default();
    let (url, log) = stub(replies).await;
    let mut b = builder(&url).model(case["model"].as_str().unwrap());
    if let Some(t) = case["temperature"].as_f64() {
        b = b.temperature(t);
    }
    if let Some(p) = case["top_p"].as_f64() {
        b = b.top_p(p);
    }
    if let Some(s) = case["seed"].as_i64() {
        b = b.seed(i32::try_from(s).unwrap());
    }
    let llm = b.build().unwrap();
    let messages: Vec<Message> = serde_json::from_value(case["messages"].clone()).unwrap();
    let tools = tools(case);
    let so = case.get("structured_output").map(|so| {
        let schema = RawValue::from_string(so["schema"].to_string()).unwrap();
        StructuredOutput::new(so["name"].as_str().unwrap(), schema)
    });
    let mut req = GenerateRequest::new(&messages).with_tools(&tools);
    if let Some(so) = &so {
        req = req.with_structured_output(so);
    }
    let out = collect(llm.stream(&req)).await;
    let captured = log.lock().unwrap().clone();
    (out, captured)
}

// --- expectations -----------------------------------------------------------

/// Rewrites Go's recorded chat body into what Rust sends, for the fixes Rust
/// makes on purpose:
/// - an empty `generationConfig` is left out;
/// - a system message after the conversation started stays in place as a
///   note in a user turn: Go moves it into the system instruction, which
///   changes the cached prefix of every request;
/// - one round of results is one turn of responses, as many parts as calls:
///   Go sends a turn per result;
/// - a failed tool's text goes under `error`, the key Google documents for
///   a failure: Go sends it under `result`, so the model cannot tell;
/// - an ID the model did not make up here goes back on the call and its
///   result, so parallel calls of one tool pair up: Go never sends one;
/// - tool schemas go as JSON Schema (`parametersJsonSchema`), checked apart
///   in [`same_tools`].
fn rust_body(case: &Value, go: &Value) -> Value {
    let mut body = go.clone();
    let obj = body.as_object_mut().unwrap();
    if obj.get("generationConfig") == Some(&json!({})) {
        obj.remove("generationConfig");
    }
    obj.remove("tools");
    if case["name"] == "text_stop" {
        let system = obj["systemInstruction"]["parts"].as_array_mut().unwrap();
        let note = system.pop().unwrap();
        let text = format!("<system>\n{}\n</system>", note["text"].as_str().unwrap());
        let contents = obj["contents"].as_array_mut().unwrap();
        contents.push(json!({"role": "user", "parts": [{"text": text}]}));
    }
    patch_tool_turns(case, obj);
    normalize(&mut body);
    body
}

/// The ID rule and the turn and failure fixes above.
fn patch_tool_turns(case: &Value, body: &mut Map<String, Value>) {
    let messages = case["messages"].as_array().unwrap();
    let mut calls = messages
        .iter()
        .flat_map(|m| m["tool_calls"].as_array().into_iter().flatten());
    let mut results = messages.iter().filter(|m| m["role"] == "tool");
    // `ids::model_given`: an ID is made up when it is the name, or the
    // name, `#` and digits.
    let model_given = |id: &str, name: &str| {
        let made_up = id.is_empty()
            || id == name
            || id
                .strip_prefix(name)
                .and_then(|rest| rest.strip_prefix('#'))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        !made_up
    };
    let mut ids_by_call = Vec::new();
    let mut merged: Vec<Value> = Vec::new();
    for mut content in body["contents"].as_array().unwrap().clone() {
        for part in content["parts"].as_array_mut().unwrap() {
            if let Some(fc) = part.get_mut("functionCall") {
                let call = calls.next().unwrap();
                let (id, name) = (call["id"].as_str().unwrap(), call["name"].as_str().unwrap());
                if model_given(id, name) {
                    fc["id"] = id.into();
                }
                ids_by_call.push((id.to_owned(), name.to_owned()));
            }
            if let Some(fr) = part.get_mut("functionResponse") {
                let result = results.next().unwrap();
                let id = result["tool_call_id"].as_str().unwrap();
                let (_, name) = ids_by_call.iter().find(|(i, _)| i == id).unwrap();
                if model_given(id, name) {
                    fr["id"] = id.into();
                }
                if result["is_error"] == true {
                    let text = fr["response"]["result"].take();
                    fr["response"] = json!({"error": text});
                }
            }
        }
        let is_responses = |c: &Value| {
            c["role"] == "user"
                && c["parts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|p| p.get("functionResponse").is_some())
        };
        match merged.last_mut() {
            Some(last) if is_responses(last) && is_responses(&content) => {
                let parts = content["parts"].as_array().unwrap().clone();
                last["parts"].as_array_mut().unwrap().extend(parts);
            }
            _ => merged.push(content),
        }
    }
    body["contents"] = Value::Array(merged);
}

/// Go maps a tool schema onto Gemini's `Schema` type (`parameters`), and
/// drops what that type cannot say: a property with no `type` (or an
/// `anyOf`), and its name from `required`. Rust sends the schema as JSON
/// Schema, so the model sees every parameter. Seen through Go's mapping,
/// the two must agree.
fn same_tools(name: &str, go: &Value, rust: &Value) {
    let go_decls = go["tools"][0]["functionDeclarations"].as_array();
    let rust_decls = rust["tools"][0]["functionDeclarations"].as_array();
    let (Some(go_decls), Some(rust_decls)) = (go_decls, rust_decls) else {
        assert_eq!(go.get("tools"), rust.get("tools"), "{name}: tools");
        return;
    };
    assert_eq!(go_decls.len(), rust_decls.len(), "{name}: tool count");
    for (g, r) in go_decls.iter().zip(rust_decls) {
        assert_eq!(g["name"], r["name"], "{name}");
        assert_eq!(g["description"], r["description"], "{name}");
        let mut want = g["parameters"].clone();
        lowercase_types(&mut want);
        assert_eq!(
            through_go(&r["parametersJsonSchema"]),
            want,
            "{name}: schema of {}",
            g["name"]
        );
    }
}

fn lowercase_types(v: &mut Value) {
    match v {
        Value::Object(map) => {
            for (k, child) in map.iter_mut() {
                match child {
                    Value::String(t) if k == "type" => *t = t.to_lowercase(),
                    _ => lowercase_types(child),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(lowercase_types),
        _ => {}
    }
}

/// A Rust schema as Go's mapping would leave it.
fn through_go(schema: &Value) -> Value {
    let mut out = schema.clone();
    let Some(obj) = out.as_object_mut() else {
        return out;
    };
    if let Some(Value::Object(props)) = obj.get_mut("properties") {
        props.retain(|_, p| p.get("type").is_some());
        for p in props.values_mut() {
            *p = through_go(p);
        }
    }
    let kept: Vec<String> = obj
        .get("properties")
        .and_then(Value::as_object)
        .map(|p| p.keys().cloned().collect())
        .unwrap_or_default();
    if let Some(Value::Array(req)) = obj.get_mut("required") {
        req.retain(|n| kept.iter().any(|k| n == k));
    }
    if obj.get("required") == Some(&json!([])) {
        obj.remove("required");
    }
    if obj.get("properties") == Some(&json!({})) {
        obj.remove("properties");
    }
    if let Some(items) = obj.get_mut("items") {
        *items = through_go(items);
    }
    out
}

#[derive(Debug, PartialEq)]
enum Expect {
    None,
    Incomplete(String, IncompleteKind),
    Auth,
    Status(u16),
    Unrenderable,
}

fn expected_error(case: &Value) -> Expect {
    let Some(text) = case["call"].get("error").and_then(Value::as_str) else {
        return Expect::None;
    };
    if let Some(rest) = text.split("generation stopped early (").nth(1) {
        let reason = rest.split(')').next().unwrap().to_owned();
        let kind = match reason.as_str() {
            "MAX_TOKENS" => IncompleteKind::Truncated,
            "SAFETY" => IncompleteKind::Blocked,
            _ => IncompleteKind::Other,
        };
        return Expect::Incomplete(reason, kind);
    }
    if text.contains("authentication or configuration failed") {
        return Expect::Auth;
    }
    if text.contains("media part") {
        return Expect::Unrenderable;
    }
    let code = text
        .split("Error ")
        .nth(1)
        .unwrap()
        .split(',')
        .next()
        .unwrap();
    Expect::Status(code.parse().unwrap())
}

fn classify(err: Option<&LlmError>) -> Expect {
    match err {
        None => Expect::None,
        Some(LlmError::Incomplete { reason, kind, .. }) => {
            Expect::Incomplete(reason.clone(), *kind)
        }
        Some(LlmError::Auth { .. }) => Expect::Auth,
        Some(LlmError::Status { status, .. }) => Expect::Status(*status),
        Some(LlmError::UnrenderablePart { .. }) => Expect::Unrenderable,
        Some(other) => panic!("unexpected error {other:?}"),
    }
}

fn check_requests(case: &Value, requests: &[Captured], rust_body: impl Fn(&Value) -> Value) {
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
        same_tools(name, &want["body"], &got.body);
        let mut body = got.body.clone();
        if let Some(obj) = body.as_object_mut() {
            obj.remove("tools");
        }
        normalize(&mut body);
        assert_eq!(body, rust_body(&want["body"]), "{name}: request body");
    }
}

fn check_chat(case: &Value, got: &Outcome, requests: &[Captured]) {
    let name = case["name"].as_str().unwrap();
    check_requests(case, requests, |go| rust_body(case, go));
    let events = case["call"]["events"].as_array().unwrap();
    let text: String = events
        .iter()
        .filter(|e| e["type"] == "content")
        .map(|e| e["payload"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(got.text, text, "{name}: text");
    if expected_error(case) == Expect::Unrenderable {
        assert!(got.thoughts.is_empty(), "{name}: nothing was sent");
    } else {
        assert_eq!(got.thoughts, ["Analyzing with Gemini..."], "{name}");
    }
    let result = &case["call"]["result"];
    let calls: Vec<(String, String, Value)> = result["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let field = |k: &str| c[k].as_str().unwrap().to_owned();
            (
                field("id"),
                field("name"),
                serde_json::from_str(&field("args")).unwrap(),
            )
        })
        .collect();
    assert_eq!(got.calls, calls, "{name}: tool calls");
    let usage = &result["usage"];
    let mut want_usage = TokenUsage::new(
        usage["prompt_tokens"].as_u64().unwrap(),
        usage["completion_tokens"].as_u64().unwrap(),
    );
    if name == "tool_round_trip" {
        // Go counts neither the 30 thinking tokens, billed as output, nor
        // the 8 cached ones.
        want_usage = TokenUsage::new(40, 42).with_cache(8, 0);
    }
    if matches!(expected_error(case), Expect::Auth | Expect::Status(_)) {
        // Go reports a zero usage for a call that never streamed; Rust
        // reports none.
        want_usage = TokenUsage::default();
    }
    assert_eq!(got.usage, want_usage, "{name}: usage");
    assert_eq!(
        classify(got.error.as_ref()),
        expected_error(case),
        "{name}: error"
    );
}

async fn check_embed(case: &Value) {
    let (url, log) = stub(case["responses"].as_array().unwrap().clone()).await;
    let embedder = builder(&url)
        .build_embedder(case["model"].as_str().unwrap())
        .unwrap();
    let texts: Vec<&str> = case["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    let got = embedder.embed(&texts).await.unwrap();
    let want: Vec<Vec<f32>> = serde_json::from_value(case["vectors"].clone()).unwrap();
    assert_eq!(got, want, "embed: vectors");
    // Go sends `RETRIEVAL_DOCUMENT` for every text, queries too; Rust sends
    // no task type, which `gemini-embedding-2` refuses.
    let requests = log.lock().unwrap().clone();
    check_requests(case, &requests, |go| {
        let mut body = go.clone();
        for r in body["requests"].as_array_mut().unwrap() {
            r.as_object_mut().unwrap().remove("taskType");
        }
        normalize(&mut body);
        body
    });
}

async fn check_transcribe(case: &Value) {
    let (url, log) = stub(case["responses"].as_array().unwrap().clone()).await;
    let transcriber = builder(&url)
        .build_transcriber(case["model"].as_str().unwrap())
        .unwrap();
    let clip = &case["clip"];
    let data: Vec<u8> = {
        use base64::Engine as _;
        let encoded = clip["Data"].as_str().unwrap();
        base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap()
    };
    let clip = Clip::new(clip["MIME"].as_str().unwrap(), data);
    let opts = &case["clip_options"];
    let options = TranscribeOptions {
        language: opts["Language"].as_str().map(str::to_owned),
        prompt: opts["Prompt"].as_str().map(str::to_owned),
    };
    let got = transcriber.transcribe(&clip, &options).await.unwrap();
    assert_eq!(got.text, case["transcript"]["Text"].as_str().unwrap());
    assert_eq!(
        got.language.as_deref(),
        case["transcript"]["Language"].as_str()
    );
    // The media type goes without its parameters, as Google lists types;
    // Gemini 3 keeps its default temperature (Google warns a lower one can
    // loop) and thinks little.
    let requests = log.lock().unwrap().clone();
    check_requests(case, &requests, |go| {
        let mut body = go.clone();
        let blob = &mut body["contents"][0]["parts"][0]["inlineData"]["mimeType"];
        let bare = blob.as_str().unwrap().split(';').next().unwrap().to_owned();
        *blob = bare.into();
        assert_eq!(body["generationConfig"], json!({"temperature": 0}));
        body["generationConfig"] = json!({"thinkingConfig": {"thinkingLevel": "LOW"}});
        normalize(&mut body);
        body
    });
}

fn cases() -> Vec<Value> {
    let fixture = load_dir(&fixtures_root().join("gemini"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "gemini.provider")
        .unwrap_or_else(|| panic!("no gemini.provider fixture; run the Go harness"));
    fixture.payload["cases"].as_array().unwrap().clone()
}

#[tokio::test]
async fn gemini_provider_matches_go() {
    let cases = cases();
    assert!(cases.len() >= 14);
    for case in &cases {
        match case["kind"].as_str() {
            Some("embed") => check_embed(case).await,
            Some("transcribe") => check_transcribe(case).await,
            _ => {
                let (got, requests) = run_chat(case).await;
                check_chat(case, &got, &requests);
            }
        }
    }
}

// --- Rust only ----------------------------------------------------------------

fn sse(frames: &[Value]) -> Value {
    let mut body = String::new();
    for frame in frames {
        write!(body, "data: {frame}\r\n\r\n").unwrap();
    }
    json!({"status": 200, "headers": {"content-type": "text/event-stream"}, "body": body})
}

struct Token;

impl suada_gemini::Credentials for Token {
    fn authorization(
        &self,
    ) -> suada_core::BoxFuture<'_, Result<suada_gemini::HeaderValue, LlmError>> {
        Box::pin(async { Ok(suada_gemini::HeaderValue::from_static("Bearer tok")) })
    }
}

/// A Gemini 3 tool loop on Vertex AI: the call's signature and the text's
/// go back in place, a bearer token rides on every call, and a thinking
/// budget asks for a level and for thought summaries.
#[tokio::test]
async fn signatures_round_trip_on_vertex_with_a_token() {
    let first = sse(&[
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "plan", "thought": true}]}}]}),
        json!({"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "weather", "args": {"city": "Hue"}}, "thoughtSignature": "c2lnLWE="}]},
            "finishReason": "STOP"}]}),
    ]);
    let second = sse(&[
        json!({"candidates": [{"content": {"role": "model", "parts": [
        {"text": "Sunny."}, {"text": "", "thoughtSignature": "c2lnLWI="}]}, "finishReason": "STOP"}]}),
    ]);
    let third = sse(&[
        json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}),
    ]);
    let (url, log) = stub(vec![first, second, third]).await;
    let llm = Gemini::vertex()
        .credentials(std::sync::Arc::new(Token))
        .project("p")
        .location("us-east5")
        .base_url(&url)
        .retry(RetryPolicy::NONE)
        .build()
        .unwrap();
    let budget = std::num::NonZeroU32::new(4000).unwrap();
    let mut msgs = vec![Message::user("Weather in Hue?")];
    let reply = ask(&llm, &msgs, budget).await;
    assert_eq!(reply.tool_calls[0].id, "weather");
    msgs.push(reply.into_message());
    let mut result = Message::new(suada_core::Role::Tool, "sunny");
    result.tool_call_id = Some("weather".into());
    msgs.push(result);
    let reply = ask(&llm, &msgs, budget).await;
    assert_eq!(reply.content, "Sunny.");
    msgs.push(reply.into_message());
    msgs.push(Message::user("Thanks"));
    ask(&llm, &msgs, budget).await;

    let log = log.lock().unwrap().clone();
    assert_eq!(
        log[0].path,
        "/v1/projects/p/locations/us-east5/publishers/google/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
    );
    for request in &log {
        let auth = request.headers.iter().find(|(k, _)| k == "authorization");
        assert_eq!(auth.map(|(_, v)| v.as_str()), Some("Bearer tok"));
        assert!(!request.headers.iter().any(|(k, _)| k == "x-goog-api-key"));
        assert_eq!(
            request.body["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel": "MEDIUM", "includeThoughts": true})
        );
    }
    let contents = &log[2].body["contents"];
    assert_eq!(
        contents[1]["parts"][0],
        json!({"functionCall": {"name": "weather", "args": {"city": "Hue"}}, "thoughtSignature": "c2lnLWE="})
    );
    assert_eq!(
        contents[2]["parts"][0],
        json!({"functionResponse": {"name": "weather", "response": {"result": "sunny"}}})
    );
    assert_eq!(
        contents[3]["parts"][0],
        json!({"text": "Sunny.", "thoughtSignature": "c2lnLWI="})
    );
}

/// An invalid key, as Google reports it, is an authentication failure, not
/// a bad request to retry or report as the caller's fault.
#[tokio::test]
async fn an_invalid_key_is_an_auth_error() {
    let body = json!({"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT",
        "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}});
    let (url, _log) = stub(vec![json!({"status": 400, "body": body.to_string()})]).await;
    let llm = builder(&url).build().unwrap();
    let msgs = [Message::user("hi")];
    let got = collect(llm.stream(&GenerateRequest::new(&msgs))).await;
    assert!(
        matches!(got.error, Some(LlmError::Auth { .. })),
        "{:?}",
        got.error
    );
}

async fn ask(
    llm: &Gemini,
    msgs: &[Message],
    budget: std::num::NonZeroU32,
) -> suada_core::LlmResult {
    let req = GenerateRequest::new(msgs).with_thinking_budget(budget);
    suada_core::LlmResult::collect(llm.stream(&req))
        .await
        .unwrap()
}
