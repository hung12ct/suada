//! Traces, metrics and token counters of an agent.
//!
//! Run with `cargo run -p suada-examples --example telemetry`; set
//! `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` to send the traces
//! and metrics to a collector (Jaeger, Grafana, Langfuse, …).

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use suada::agent::{BudgetLimit, BudgetTracker, ContentCapture};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;
use suada::telemetry::Telemetry;
use suada::tools::fake::FakeTool;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let telemetry = Telemetry::builder().service_name("weather-bot").build()?;
    let console = tracing_subscriber::fmt::layer()
        .with_span_events(FmtSpan::CLOSE)
        .with_ansi(false);
    tracing_subscriber::registry()
        .with(console)
        .with(telemetry.layer())
        .init();
    if !telemetry.is_enabled() {
        println!("no OTEL_EXPORTER_OTLP_ENDPOINT: spans go to the console only\n");
    }

    let mut tools = Registry::builder();
    tools.register(FakeTool::new("weather").with_result("21°C, clear"))?;
    let llm = ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "weather", r#"{"city":"Hanoi"}"#)])
            .with_usage(TokenUsage::new(210, 18)),
        Turn::text("It is 21°C and clear.").with_usage(TokenUsage::new(240, 9)),
    ])
    .with_target("anthropic", "claude-opus-5-6");
    let budget = Arc::new(BudgetTracker::new(BudgetLimit::Tokens(100_000)));
    let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
        .name("weather-bot")
        .tools(tools.build()?)
        // Prompts and answers go on the spans only when asked for.
        .capture_content(ContentCapture::default())
        .budget(Arc::clone(&budget))
        .build();
    agent
        .answer("s1", Message::user("Weather in Hanoi?"))
        .await?;

    // What a Prometheus scrape of `/metrics` would read.
    println!("\n{}", budget.openmetrics());
    telemetry.shutdown().await?;
    Ok(())
}
