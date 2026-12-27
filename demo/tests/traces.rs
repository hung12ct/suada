//! The trace of a run. Alone in its binary: `tracing` caches per process
//! which spans anyone wants, and tests without a subscriber spoil it.

#[expect(dead_code, reason = "the other tests use the rest")]
mod common;

use common::*;
use serde_json::{Value, json};
use suada_demo::traces::Traces;
use tracing_subscriber::layer::SubscriberExt as _;

#[tokio::test]
async fn a_trace_nests_the_workers_spans_under_the_call() {
    let traces = Traces::default();
    let subscriber = tracing_subscriber::registry().with(traces.layer());
    let _guard = tracing::subscriber::set_default(subscriber);
    let app = app(&traces);
    let asked = Chat::start(&app, ALICE, "compare runtimes", false);
    asked.await.rest().await;

    let spans = get(&app, &format!("/api/traces?session_id={ALICE}")).await;
    let spans = spans.as_array().unwrap();
    let find = |name: &str| {
        spans
            .iter()
            .find(|s| s["fields"]["otel.name"] == name)
            .unwrap_or_else(|| panic!("no span {name}: {spans:#?}"))
    };
    let root = find("invoke_agent research_assistant");
    assert_eq!(root["parent"], Value::Null);
    let call = find("execute_tool fact_checker");
    assert_eq!(call["parent"], root["id"]);
    let worker = find("invoke_agent fact_checker");
    assert_eq!(worker["parent"], call["id"]);
    assert!(root["duration_ms"].as_f64() >= call["duration_ms"].as_f64());
    let of_bob = get(&app, &format!("/api/traces?session_id={BOB}")).await;
    assert_eq!(of_bob, json!([]));
}
