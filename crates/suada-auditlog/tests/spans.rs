//! Records link to the spans they were made in. Alone in its binary: tests
//! that hit the same spans without a subscriber can switch them off for the
//! process.

#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

use std::sync::{Arc, Mutex};

use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
use suada_agent::Agent;
use suada_auditlog::{Actor, Audit, AuditLog, Record, Sink, SinkError};
use suada_core::{BoxFuture, Message, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::Registry;
use suada_tools::fake::FakeTool;
use tracing::instrument::WithSubscriber as _;
use tracing_subscriber::layer::SubscriberExt as _;

#[derive(Default)]
struct Kept(Mutex<Vec<Record>>);

impl Sink for Kept {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        self.0.lock().unwrap().extend_from_slice(records);
        Box::pin(std::future::ready(Ok(())))
    }
}

#[tokio::test]
async fn a_record_names_the_span_of_its_call() {
    let spans = InMemorySpanExporter::default();
    let tracer = SdkTracerProvider::builder()
        .with_simple_exporter(spans.clone())
        .build();
    let layer = tracing_opentelemetry::layer().with_tracer(tracer.tracer("test"));
    let kept = Arc::new(Kept::default());
    let log = AuditLog::builder(Arc::clone(&kept)).build().unwrap();
    let audit = Audit::builder(log.clone(), Actor::tenant("t")).build();
    let llm = ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c", "read", "{}")]),
        Turn::text("ok"),
    ]);
    let mut tools = Registry::builder();
    tools.register(FakeTool::new("read")).unwrap();
    let builder = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()));
    let agent = audit
        .instrument(builder.tools(tools.build().unwrap()))
        .build();
    async { agent.answer("s", Message::user("go")).await.unwrap() }
        .with_subscriber(tracing_subscriber::registry().with(layer))
        .await;
    log.close().await.unwrap();
    let spans = spans.get_finished_spans().unwrap();
    let span = spans
        .iter()
        .find(|s| s.name == "execute_tool read")
        .unwrap();
    let link = kept.0.lock().unwrap()[0].trace.unwrap();
    let id = u64::from_be_bytes(span.span_context.span_id().to_bytes());
    assert_eq!(link.span_id, id);
    assert_eq!(link.flags, 1);
}
