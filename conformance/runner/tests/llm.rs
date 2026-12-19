//! Phase 3 gate, provider-neutral half: the scripted fake and the router
//! behave like the Go reference's `llmfake` and `RouterProvider`.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::error::Error as _;
use std::sync::Arc;

use futures_executor::block_on;
use futures_util::StreamExt as _;
use serde_json::Value;
use suada_conformance::{Fixture, fixtures_root, load_dir};
use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider, LlmResult, Message,
    TokenUsage, ToolCall,
};
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_llm::router::{self, Router};

fn fixture(kind: &str) -> Fixture {
    load_dir(&fixtures_root().join("llm"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap_or_else(|| panic!("no {kind} fixture; run the Go harness"))
}

/// Drains one call: every delta, and the terminal error if any.
fn call(p: &dyn LlmProvider, msgs: &[Message]) -> (Vec<Delta>, Option<LlmError>) {
    let req = GenerateRequest::new(msgs);
    let mut stream = p.stream(&req);
    let mut deltas = Vec::new();
    while let Some(item) = block_on(stream.next()) {
        match item {
            Ok(d) => deltas.push(d),
            Err(e) => return (deltas, Some(e)),
        }
    }
    (deltas, None)
}

/// Checks one recorded call against what the Rust provider streamed.
fn assert_call(want: &Value, deltas: &[Delta], err: Option<&LlmError>, label: &str) {
    let texts: Vec<&str> = want["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            assert_eq!(e["type"], "content", "{label}");
            e["payload"]["text"].as_str().unwrap()
        })
        .collect();
    let mut result = LlmResult::default();
    result.extend(deltas.iter().cloned());
    let got_texts: Vec<&str> = deltas
        .iter()
        .filter_map(|d| match d {
            Delta::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(got_texts, texts, "{label}: text chunks");
    let recorded = &want["result"];
    if err.is_none() {
        assert_eq!(
            result.content,
            recorded["content"].as_str().unwrap(),
            "{label}"
        );
    }
    let calls: Vec<(String, String, String)> = result
        .tool_calls
        .iter()
        .map(|c| (c.id.clone(), c.name.clone(), c.arguments.clone()))
        .collect();
    let want_calls: Vec<(String, String, String)> = recorded["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let s = |k: &str| c[k].as_str().unwrap().to_owned();
            (s("id"), s("name"), s("args"))
        })
        .collect();
    assert_eq!(calls, want_calls, "{label}: tool calls");
    let usage = &recorded["usage"];
    let n = |k: &str| usage[k].as_u64().unwrap();
    assert_eq!(
        (
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.total_tokens
        ),
        (
            n("prompt_tokens"),
            n("completion_tokens"),
            n("total_tokens")
        ),
        "{label}: usage"
    );
    match (want.get("error").and_then(Value::as_str), err) {
        (None, None) => {}
        (Some(text), Some(e)) => {
            let chain = e
                .source()
                .map_or_else(|| e.to_string(), ToString::to_string);
            assert_eq!(chain, text, "{label}: error");
        }
        (want, got) => panic!("{label}: error mismatch: want {want:?}, got {got:?}"),
    }
}

fn boom() -> LlmError {
    LlmError::Transport {
        provider: "fake".into(),
        source: "boom".into(),
    }
}

#[test]
fn scripted_provider_matches_llmfake() {
    let f = fixture("llm.fake");
    let msgs = [Message::user("hi")];
    let lenient = ScriptedProvider::new([
        Turn::text("hello").with_usage(TokenUsage::new(10, 2)),
        Turn::tool_calls([ToolCall::new("c1", "search", r#"{"q":"x"}"#)]),
        Turn::fail(boom),
    ]);
    let strict = ScriptedProvider::new([Turn::text("only")]).strict();
    let custom = ScriptedProvider::new([]).with_default(Turn::text("fallback"));
    for (name, p) in [
        ("lenient", &lenient),
        ("strict", &strict),
        ("custom_default", &custom),
    ] {
        let calls = f.payload[name].as_array().unwrap();
        for (i, want) in calls.iter().enumerate() {
            let (deltas, err) = call(p, &msgs);
            let label = format!("{name}[{i}]");
            assert_call(want, &deltas, err.as_ref(), &label);
            if let Some(taken) = want.get("turns_taken").and_then(Value::as_u64) {
                assert_eq!(p.turns_taken() as u64, taken, "{label}: turns taken");
            }
        }
    }
}

fn named(name: &str) -> Arc<dyn LlmProvider> {
    Arc::new(ScriptedProvider::new([]).with_default(Turn::text(name)))
}

#[test]
fn router_picks_the_same_route_as_go() {
    let f = fixture("llm.router");
    let r = Router::new(named("fallback"))
        .route(
            router::system_prompt_contains("Summarizer"),
            named("summarizer"),
        )
        .route(
            router::last_message_contains(["TLDR", "shorten"]),
            named("fast"),
        )
        .route(router::message_count_under(2), named("single"))
        .route(router::tokens_under(8), named("tiny"));
    let cases = f.payload["routes"].as_array().unwrap();
    assert_eq!(cases.len(), 9);
    for (i, c) in cases.iter().enumerate() {
        let msgs: Vec<Message> = serde_json::from_value(c["messages"].clone()).unwrap();
        let (deltas, err) = call(&r, &msgs);
        assert!(err.is_none());
        let mut got = LlmResult::default();
        got.extend(deltas);
        assert_eq!(got.content, c["want"].as_str().unwrap(), "case {i}");
    }
}

/// Declares nothing, like a Go provider without `Capabilities`.
struct Silent;

impl LlmProvider for Silent {
    fn stream<'a>(&'a self, _: &'a GenerateRequest<'a>) -> BoxStream<'a, Result<Delta, LlmError>> {
        Box::pin(suada_llm::stream::IterStream::new(Vec::new()))
    }
}

#[test]
fn router_capabilities_intersect_like_go() {
    let f = fixture("llm.router");
    let full = LlmCapabilities::NONE
        .with_image_input(true)
        .with_structured_output(true);
    let member = |name: &str| -> Arc<dyn LlmProvider> {
        let caps = |c| Arc::new(ScriptedProvider::new([]).with_capabilities(c));
        match name {
            "full" => caps(full),
            "image_only" => caps(LlmCapabilities::NONE.with_image_input(true)),
            "schema" => caps(LlmCapabilities::NONE.with_structured_output(true)),
            "scripted" => Arc::new(ScriptedProvider::new([])),
            "silent" => Arc::new(Silent),
            other => panic!("unknown member {other}"),
        }
    };
    for c in f.payload["capabilities"].as_array().unwrap() {
        let names: Vec<&str> = c["members"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_str().unwrap())
            .collect();
        let r = names[1..]
            .iter()
            .fold(Router::new(member(names[0])), |r, n| {
                r.route(router::always(), member(n))
            });
        let want = LlmCapabilities::NONE
            .with_image_input(c["want"]["image_input"].as_bool().unwrap())
            .with_structured_output(c["want"]["structured_output"].as_bool().unwrap());
        assert_eq!(r.capabilities(), Some(want), "{names:?}");
    }
}
