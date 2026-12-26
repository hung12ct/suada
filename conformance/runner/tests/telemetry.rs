//! Phase 10 gate: a run's OpenTelemetry spans match those of Go's `otelllm`
//! and `oteltools` decorators, in the current `GenAI` schema: names, kinds,
//! which failed, which is whose parent, and every `gen_ai.*` attribute Go
//! sets. Rust sets more of them, and its error texts are its own.
//! Documented differences:
//! - Go records a usage of zero for a call that reported none; Rust leaves
//!   it out.
//! - Go gives a tool-call ID that is random per run; not recorded.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::Arc;

use opentelemetry::trace::{SpanId, Status, TracerProvider as _};
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider, SpanData};
use serde::Deserialize;
use serde_json::Value;
use suada_agent::{Agent, ContentCapture, PromptCache};
use suada_conformance::{fixtures_root, load_dir};
use suada_core::{Delta, LlmError, Message, SessionManager as _, TokenUsage, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_telemetry::trace_layer;
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, ToolError};
use tracing_subscriber::layer::SubscriberExt as _;

const SESSION: &str = "s-1";

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    capture: bool,
    seed: Vec<Message>,
    script: Vec<TurnSpec>,
    tools: Option<Vec<ToolSpec>>,
    input: String,
    spans: Vec<Span>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TurnSpec {
    content: String,
    tool_calls: Vec<CallSpec>,
    usage: TokenUsage,
    error: String,
}

#[derive(Debug, Deserialize)]
struct CallSpec {
    id: String,
    name: String,
    args: String,
}

#[derive(Debug, Deserialize)]
struct ToolSpec {
    name: String,
    #[serde(default)]
    result: String,
    #[serde(default)]
    error: String,
}

/// What both sides are reduced to.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Span {
    name: String,
    kind: String,
    failed: bool,
    parent: String,
    attrs: BTreeMap<String, Value>,
}

impl TurnSpec {
    fn to_turn(&self) -> Turn {
        if !self.error.is_empty() {
            let text = self.error.clone();
            return Turn::fail(move || LlmError::Transport {
                provider: "llmfake".into(),
                source: text.clone().into(),
            });
        }
        let calls = self.tool_calls.iter();
        let calls = calls.map(|c| Delta::ToolCall(ToolCall::new(&c.id, &c.name, &c.args)));
        let text = (!self.content.is_empty()).then(|| Delta::Text(self.content.clone()));
        let usage = Delta::Usage(self.usage);
        let deltas = text.into_iter().chain(calls).chain([usage]);
        Turn::deltas(deltas.collect::<Vec<_>>())
    }
}

async fn run(case: &Case) -> Vec<Span> {
    let mut tools = Registry::builder();
    for spec in case.tools.iter().flatten() {
        let mut tool = FakeTool::new(&spec.name).with_result(&spec.result);
        if !spec.error.is_empty() {
            let text = spec.error.clone();
            tool = tool.with_error(move || ToolError::other(text.clone()));
        }
        tools.register(tool).unwrap();
    }
    let llm = ScriptedProvider::new(case.script.iter().map(TurnSpec::to_turn))
        .strict()
        .with_target("anthropic", "claude-test");
    let sessions = InMemorySessions::new();
    sessions.save_history(SESSION, &case.seed).await.unwrap();
    let mut agent = Agent::builder(Arc::new(llm), Arc::new(sessions))
        .name("helper")
        .tools(tools.build().unwrap())
        .prompt_cache(PromptCache::Off);
    if case.capture {
        agent = agent.capture_content(ContentCapture::default());
    }
    let agent = agent.build();

    let exporter = InMemorySpanExporter::default();
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let layer = trace_layer(provider.tracer("conformance"));
    let guard = tracing::subscriber::set_default(tracing_subscriber::registry().with(layer));
    let answer = agent.answer(SESSION, Message::user(&case.input)).await;
    drop(guard);
    assert_eq!(
        answer.is_err(),
        case.script.iter().any(|t| !t.error.is_empty()),
        "{}: {answer:?}",
        case.name
    );
    let mut spans = exporter.get_finished_spans().unwrap();
    spans.sort_by_key(|s| s.start_time);
    spans.iter().map(|s| reduce(s, &spans)).collect()
}

fn reduce(span: &SpanData, all: &[SpanData]) -> Span {
    let parent = all
        .iter()
        .find(|s| s.span_context.span_id() == span.parent_span_id);
    assert_eq!(parent.is_none(), span.parent_span_id == SpanId::INVALID);
    let attrs = span.attributes.iter().map(|kv| {
        let value = match &kv.value {
            opentelemetry::Value::I64(n) => (*n).into(),
            opentelemetry::Value::Bool(b) => (*b).into(),
            other => other.as_str().into_owned().into(),
        };
        (kv.key.to_string(), value)
    });
    Span {
        name: span.name.to_string(),
        kind: format!("{:?}", span.span_kind).to_lowercase(),
        failed: matches!(span.status, Status::Error { .. }),
        parent: parent.map(|p| p.name.to_string()).unwrap_or_default(),
        attrs: attrs.collect(),
    }
}

/// Attributes that hold JSON are compared as JSON.
fn parsed(value: &Value) -> Value {
    let parse = |text| serde_json::from_str(text).ok();
    value
        .as_str()
        .and_then(parse)
        .unwrap_or_else(|| value.clone())
}

#[tokio::test(flavor = "current_thread")]
async fn spans_match_go() {
    let fixture = load_dir(&fixtures_root().join("telemetry")).unwrap();
    let cases: Vec<Case> = serde_json::from_value(fixture[0].payload.clone()).unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let got = run(&case).await;
        assert_eq!(got.len(), case.spans.len(), "{}: {got:#?}", case.name);
        for (mut got, want) in got.into_iter().zip(&case.spans) {
            let place = format!("{}: {}", case.name, want.name);
            for (key, go) in &want.attrs {
                if *go == 0 && key.starts_with("gen_ai.usage.") {
                    assert_eq!(got.attrs.get(key), None, "{place}: {key}");
                    got.attrs.insert(key.clone(), go.clone());
                }
                let rust = got.attrs.get(key).unwrap_or(&Value::Null);
                assert_eq!(parsed(rust), parsed(go), "{place}: {key}");
            }
            if !case.capture {
                let quoted = ["weather?", "terse", "sunny"];
                let all = format!("{:?}", got.attrs);
                assert!(!quoted.iter().any(|q| all.contains(q)), "{place}: {all}");
            }
            got.attrs.clone_from(&want.attrs);
            assert_eq!(&got, want, "{place}");
        }
    }
}
