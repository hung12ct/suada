//! Loop overhead per streamed chunk and per tool round trip, against a
//! scripted provider and an in-memory store, so only the loop is measured.
//! Run with `cargo bench -p suada-agent`.

// Bench helpers are not `#[test]` fns, so clippy's test exemption misses them.
#![expect(clippy::unwrap_used)]

use std::sync::Arc;

use divan::{AllocProfiler, Bencher};
use futures_executor::block_on;
use futures_util::StreamExt as _;
use suada_agent::Agent;
use suada_core::{Delta, Message, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::Registry;
use suada_tools::fake::FakeTool;

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// An agent whose every reply streams `chunks` text deltas.
fn chunked(chunks: usize) -> Agent {
    let deltas: Vec<Delta> = (0..chunks)
        .map(|i| Delta::Text(format!("token {i} ")))
        .collect();
    let llm = Arc::new(ScriptedProvider::new([]).with_default(Turn::deltas(deltas)));
    Agent::builder(llm, Arc::new(InMemorySessions::new())).build()
}

/// One final answer of `chunks` deltas, consumed as a stream.
#[divan::bench(args = [1, 100, 1000])]
fn stream_answer(bencher: Bencher<'_, '_>, chunks: usize) {
    bencher
        .with_inputs(|| chunked(chunks))
        .bench_local_values(|agent| block_on(agent.run("s", Message::user("hi")).count()));
}

/// The same answer through `answer`, which skips the event stream.
#[divan::bench(args = [1, 100, 1000])]
fn blocking_answer(bencher: Bencher<'_, '_>, chunks: usize) {
    bencher
        .with_inputs(|| chunked(chunks))
        .bench_local_values(|agent| block_on(agent.answer("s", Message::user("hi"))).unwrap());
}

/// One tool round trip: a call, its result, then the answer.
#[divan::bench]
fn tool_round_trip(bencher: Bencher<'_, '_>) {
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("lookup").with_result("42"))
        .unwrap();
    let tools = tools.build().unwrap();
    bencher
        .with_inputs(|| {
            let llm = Arc::new(ScriptedProvider::new([
                Turn::tool_calls([ToolCall::new("c1", "lookup", r#"{"q":"x"}"#)]),
                Turn::text("It is 42."),
            ]));
            Agent::builder(llm, Arc::new(InMemorySessions::new()))
                .tools(tools.clone())
                .build()
        })
        .bench_local_values(|agent| block_on(agent.run("s", Message::user("what is x?")).count()));
}
