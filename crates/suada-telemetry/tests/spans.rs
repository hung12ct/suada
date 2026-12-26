//! What the agent's spans become in OpenTelemetry: names, kinds, status,
//! typed attributes, parents, and the metrics read from them.

#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

use std::sync::Arc;

use opentelemetry::baggage::BaggageExt as _;
use opentelemetry::metrics::MeterProvider as _;
use opentelemetry::trace::{SpanId, SpanKind, Status, TracerProvider as _};
use opentelemetry::{Context, KeyValue, Value};
use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData};
use opentelemetry_sdk::metrics::{InMemoryMetricExporter, SdkMeterProvider};
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider, SpanData};
use serde_json::value::RawValue;
use suada_agent::{Agent, ModelPricing, RetryPolicy, SubAgent};
use suada_core::{BoxFuture, LlmError, Message, TokenUsage, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_telemetry::{BaggageAttributes, MetricsLayer, trace_layer};
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput};
use tracing::Instrument as _;
use tracing_opentelemetry::OpenTelemetrySpanExt as _;
use tracing_subscriber::layer::SubscriberExt as _;

struct Collected {
    spans: Vec<SpanData>,
    metrics: InMemoryMetricExporter,
}

impl Collected {
    fn span(&self, name: &str) -> &SpanData {
        let mut found = self.spans.iter().filter(|s| s.name == name);
        let names: Vec<_> = self.spans.iter().map(|s| &s.name).collect();
        found
            .next()
            .unwrap_or_else(|| unreachable!("{name} not in {names:?}"))
    }

    /// Every point of metric `name`: its attributes and its value (a
    /// histogram's count and sum).
    fn points(&self, name: &str) -> Vec<(Vec<KeyValue>, u64, f64)> {
        let mut out = Vec::new();
        // The last export holds every earlier one: the points are cumulative.
        if let Some(resource) = self.metrics.get_finished_metrics().unwrap().last() {
            for scope in resource.scope_metrics() {
                for metric in scope.metrics().filter(|m| m.name() == name) {
                    match metric.data() {
                        AggregatedMetrics::F64(MetricData::Histogram(h)) => out.extend(
                            h.data_points()
                                .map(|p| (p.attributes().cloned().collect(), p.count(), p.sum())),
                        ),
                        AggregatedMetrics::U64(MetricData::Histogram(h)) => {
                            out.extend(h.data_points().map(|p| {
                                #[expect(clippy::cast_precision_loss)] // small counts
                                let sum = p.sum() as f64;
                                (p.attributes().cloned().collect(), p.count(), sum)
                            }));
                        }
                        AggregatedMetrics::U64(MetricData::Sum(s)) => out.extend(
                            s.data_points()
                                .map(|p| (p.attributes().cloned().collect(), p.value(), 0.0)),
                        ),
                        AggregatedMetrics::F64(MetricData::Sum(s)) => out.extend(
                            s.data_points()
                                .map(|p| (p.attributes().cloned().collect(), 1, p.value())),
                        ),
                        _ => {}
                    }
                }
            }
        }
        out
    }
}

/// Runs `work` with both layers installed.
async fn collect(work: impl Future<Output = ()>) -> Collected {
    let spans = InMemorySpanExporter::default();
    let tracer = SdkTracerProvider::builder()
        .with_span_processor(BaggageAttributes::new(["tenant.id", "gen_ai.agent.name"]))
        .with_simple_exporter(spans.clone())
        .build();
    let metrics = InMemoryMetricExporter::default();
    let meter = SdkMeterProvider::builder()
        .with_periodic_exporter(metrics.clone())
        .build();
    let subscriber = tracing_subscriber::registry()
        .with(trace_layer(tracer.tracer("test")))
        .with(MetricsLayer::new(&meter.meter("test")));
    let guard = tracing::subscriber::set_default(subscriber);
    work.await;
    drop(guard);
    meter.force_flush().unwrap();
    Collected {
        spans: spans.get_finished_spans().unwrap(),
        metrics,
    }
}

fn attribute(span: &SpanData, key: &str) -> Option<Value> {
    span.attributes
        .iter()
        .find(|kv| kv.key.as_str() == key)
        .map(|kv| kv.value.clone())
}

/// A tool that never answers.
struct Stuck(ToolDescriptor);

impl Tool for Stuck {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.0
    }

    fn call<'a>(
        &'a self,
        _: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(std::future::pending())
    }
}

/// `support` calls a tool that works, one that fails and a worker, then
/// answers.
async fn support_run() {
    let worker = Agent::builder(
        Arc::new(
            ScriptedProvider::new([Turn::text("found").with_usage(TokenUsage::new(5, 1))])
                .with_target("openai", "small"),
        ),
        Arc::new(InMemorySessions::new()),
    )
    .build();
    let llm = ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "lookup", "{}"),
            ToolCall::new("c2", "broken", "{}"),
            ToolCall::new("c3", "scout", r#"{"task_description":"look"}"#),
        ])
        .with_usage(TokenUsage::new(1000, 7).with_cache(600, 0)),
        Turn::text("It is 42.").with_usage(TokenUsage::new(1200, 5)),
    ])
    .with_target("anthropic", "big");
    let mut tools = Registry::builder();
    tools.register(FakeTool::new("lookup")).unwrap();
    tools
        .register(FakeTool::new("broken").with_error(|| ToolError::transient("boom")))
        .unwrap();
    tools
        .register(SubAgent::new("scout", "looks around", worker).unwrap())
        .unwrap();
    let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
        .name("support")
        .pricing("big", ModelPricing::new(1000.0, 0.0).with_cache_read(0.0))
        .tools(tools.build().unwrap())
        .build();
    agent.answer("s1", Message::user("what?")).await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn spans_export_with_names_kinds_status_and_typed_attributes() {
    let got = collect(support_run()).await;
    let run = got.span("invoke_agent support");
    assert_eq!(run.span_kind, SpanKind::Internal);
    assert_eq!(run.status, Status::Unset);
    assert_eq!(run.parent_span_id, SpanId::INVALID);
    assert_eq!(
        attribute(run, "gen_ai.agent.invocation.root"),
        Some(true.into())
    );
    assert_eq!(
        attribute(run, "gen_ai.usage.input_tokens"),
        Some(2200.into())
    );

    let chat = got.span("chat big");
    assert_eq!(chat.span_kind, SpanKind::Client);
    assert_eq!(chat.parent_span_id, run.span_context.span_id());
    // An integer, not its text, or no backend can add it up.
    let read = attribute(chat, "gen_ai.usage.cache_read.input_tokens");
    assert_eq!(read, Some(600.into()));
    assert_eq!(attribute(chat, "suada.iteration"), Some(0.into()));
    assert_eq!(attribute(chat, "otel.name"), None);

    let broken = got.span("execute_tool broken");
    assert_eq!(broken.status, Status::error("boom"));
    assert_eq!(attribute(broken, "error.type"), Some("transient".into()));

    let worker = got.span("invoke_agent scout");
    let tool = got.span("execute_tool scout");
    assert_eq!(worker.parent_span_id, tool.span_context.span_id());
    assert_eq!(attribute(worker, "gen_ai.agent.invocation.root"), None);
    assert_eq!(
        attribute(worker, "gen_ai.conversation.id"),
        Some("s1".into())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn metrics_are_read_from_the_spans() {
    let got = collect(support_run()).await;
    let with = |points: Vec<(Vec<KeyValue>, u64, f64)>, key: &'static str, value: &'static str| {
        points
            .into_iter()
            .filter(|(attrs, ..)| attrs.contains(&KeyValue::new(key, value)))
            .collect::<Vec<_>>()
    };
    let model = "gen_ai.request.model";
    let calls = with(got.points("gen_ai.client.inference.duration"), model, "big");
    assert_eq!(calls.len(), 1, "one series: {calls:?}");
    assert_eq!(calls[0].1, 2);
    let input = got.points("gen_ai.client.inference.usage.input_tokens");
    assert_eq!(with(input, model, "big")[0].1, 2200);
    let read = got.points("gen_ai.client.inference.usage.cache_read.input_tokens");
    assert_eq!(read[0].1, 600);
    // (2200 - 600) tokens at $1000 per million.
    let cost = with(got.points("suada.cost"), model, "big");
    assert!((cost[0].2 - 1.6).abs() < 1e-9);

    let agent = "gen_ai.agent.name";
    let tools = with(
        got.points("gen_ai.invoke_agent.tool_calls"),
        agent,
        "support",
    );
    assert_eq!((tools[0].1, tools[0].2), (1, 3.0));
    // The worker's call is its own, not its caller's.
    let calls = got.points("gen_ai.invoke_agent.inference_calls");
    assert_eq!(with(calls.clone(), agent, "support")[0].2, 2.0);
    assert_eq!(with(calls, agent, "scout")[0].2, 1.0);
    let failed = got.points("gen_ai.execute_tool.duration");
    assert_eq!(with(failed, "error.type", "transient").len(), 1);
    let runs = got.points("gen_ai.invoke_agent.duration");
    assert_eq!(with(runs, "suada.outcome", "done").len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn a_dropped_run_is_cancelled_not_failed() {
    let got = collect(async {
        let mut tools = Registry::builder();
        tools
            .register(Stuck(FakeTool::new("slow").descriptor().clone()))
            .unwrap();
        let llm = ScriptedProvider::new([Turn::tool_calls([ToolCall::new("c1", "slow", "{}")])]);
        let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
            .tools(tools.build().unwrap())
            .build();
        let answer = agent.answer("s1", Message::user("hi"));
        let limit = std::time::Duration::from_millis(50);
        assert!(tokio::time::timeout(limit, answer).await.is_err());
    })
    .await;
    assert_eq!(got.span("invoke_agent").status, Status::Unset);
    let (attrs, ..) = got.points("gen_ai.invoke_agent.duration").remove(0);
    assert!(attrs.contains(&KeyValue::new("suada.outcome", "cancelled")));
    let (attrs, ..) = got.points("gen_ai.execute_tool.duration").remove(0);
    assert!(attrs.contains(&KeyValue::new("error.type", "cancelled")));
}

#[tokio::test(flavor = "current_thread")]
async fn listed_baggage_reaches_every_span_and_replaces_nothing() {
    let got = collect(async {
        let request = tracing::info_span!("request");
        let baggage = Context::new().with_baggage([
            KeyValue::new("tenant.id", "acme"),
            KeyValue::new("secret", "x"),
            KeyValue::new("gen_ai.agent.name", "forged"),
        ]);
        request.set_parent(baggage).unwrap();
        support_run().instrument(request).await;
    })
    .await;
    for name in [
        "request",
        "invoke_agent support",
        "chat big",
        "execute_tool broken",
    ] {
        let span = got.span(name);
        assert_eq!(attribute(span, "tenant.id"), Some("acme".into()), "{name}");
        assert_eq!(attribute(span, "secret"), None);
    }
    let run = got.span("invoke_agent support");
    let names = run
        .attributes
        .iter()
        .filter(|kv| kv.key.as_str() == "gen_ai.agent.name");
    assert_eq!(
        names.map(|kv| kv.value.clone()).collect::<Vec<_>>(),
        ["support".into()]
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_retried_call_is_one_call_of_its_run_and_each_attempt_a_sample() {
    let got = collect(async {
        let down = || LlmError::Transport {
            provider: "test".into(),
            source: "down".into(),
        };
        let llm = ScriptedProvider::new([
            Turn::fail(down),
            Turn::text("ok").with_usage(TokenUsage::new(9, 1)),
        ]);
        let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
            .retry(RetryPolicy::default())
            .build();
        agent.answer("s1", Message::user("hi")).await.unwrap();
    })
    .await;
    let calls = got.points("gen_ai.invoke_agent.inference_calls");
    assert_eq!((calls[0].1, calls[0].2), (1, 1.0));
    let input = got.points("gen_ai.client.inference.operation.input_tokens");
    let samples: u64 = input.iter().map(|(_, count, _)| count).sum();
    assert_eq!(samples, 2, "{input:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn two_metrics_layers_each_measure_everything() {
    let build = || {
        let out = InMemoryMetricExporter::default();
        let provider = SdkMeterProvider::builder()
            .with_periodic_exporter(out.clone())
            .build();
        (out, provider)
    };
    let ((one, a), (two, b)) = (build(), build());
    let layer = MetricsLayer::new(&a.meter("test"));
    let subscriber = tracing_subscriber::registry()
        .with(layer)
        .with(MetricsLayer::new(&b.meter("test")));
    let guard = tracing::subscriber::set_default(subscriber);
    support_run().await;
    drop(guard);
    for (metrics, provider) in [(one, a), (two, b)] {
        provider.force_flush().unwrap();
        let got = Collected {
            spans: Vec::new(),
            metrics,
        };
        let runs = got.points("gen_ai.invoke_agent.duration");
        assert_eq!(runs.iter().map(|(_, count, _)| count).sum::<u64>(), 2);
    }
}
