//! Loop overhead per streamed chunk and per tool round trip, against a
//! scripted provider and an in-memory store, so only the loop is measured.
//! Run with `cargo bench -p suada-agent`.

// Bench helpers are not `#[test]` fns, so clippy's test exemption misses them.
#![expect(clippy::unwrap_used)]

use std::num::NonZeroUsize;
use std::sync::Arc;

use divan::{AllocProfiler, Bencher};
use futures_executor::block_on;
use futures_util::StreamExt as _;
use suada_agent::{Agent, LlmCall, RunStart, ToolCallInfo};
use suada_core::SessionManager as _;
use suada_core::event::Event;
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

/// An agent whose model calls `lookup` once, then answers.
fn round_trip_agent(tools: &Registry, hooked: bool) -> Agent {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "lookup", r#"{"q":"x"}"#)]),
        Turn::text("It is 42."),
    ]));
    let builder = Agent::builder(llm, Arc::new(InMemorySessions::new())).tools(tools.clone());
    if !hooked {
        return builder.build();
    }
    builder
        .before_run(|_: RunStart<'_>| std::future::ready(Ok(())))
        .before_llm(|_: LlmCall<'_>| std::future::ready(Ok(())))
        .on_event(|_: &str, ev: &Event| {
            divan::black_box(ev);
        })
        .on_tool_result(|_: &ToolCallInfo<'_>, result| result)
        .build()
}

fn lookup_tool() -> Registry {
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("lookup").with_result("42"))
        .unwrap();
    tools.build().unwrap()
}

/// One tool round trip: a call, its result, then the answer. The Go
/// harness's `BenchmarkToolRoundTrip` measures the same loop.
#[divan::bench]
fn tool_round_trip(bencher: Bencher<'_, '_>) {
    let tools = lookup_tool();
    bencher
        .with_inputs(|| round_trip_agent(&tools, false))
        .bench_local_values(|agent| block_on(agent.run("s", Message::user("what is x?")).count()));
}

/// The same round trip with a run hook, a model-call hook, an event hook
/// and a tool-result hook, each doing nothing: the cost of the hook points.
#[divan::bench]
fn tool_round_trip_hooked(bencher: Bencher<'_, '_>) {
    let tools = lookup_tool();
    bencher
        .with_inputs(|| round_trip_agent(&tools, true))
        .bench_local_values(|agent| block_on(agent.run("s", Message::user("what is x?")).count()));
}

/// A stored session of `n` messages: user turns and tool round trips
/// whose results are long enough to trim (5000 characters).
fn long_session(n: usize) -> Vec<Message> {
    let mut history = vec![Message::system("You are terse.")];
    let result = "r".repeat(5000);
    while history.len() < n {
        let i = history.len();
        history.push(Message::user(format!("question {i}")));
        history.push(Message::assistant_tool_calls(
            "",
            vec![ToolCall::new(format!("c{i}"), "lookup", r#"{"q":"x"}"#)],
        ));
        history.push(Message::tool_result(format!("c{i}"), result.clone()));
        history.push(Message::assistant(format!("answer {i}")));
    }
    history
}

/// One answer on a 400-message session: every request is derived from
/// the whole history (old tool results trimmed), with and without a
/// 40-message window.
#[divan::bench(args = [false, true])]
fn long_session_answer(bencher: Bencher<'_, '_>, windowed: bool) {
    let stored = long_session(400);
    bencher
        .with_inputs(|| {
            let sessions = Arc::new(InMemorySessions::new());
            block_on(sessions.save_history("s", &stored)).unwrap();
            let llm = Arc::new(ScriptedProvider::new([Turn::text("Done.")]));
            let mut builder = Agent::builder(llm, sessions);
            if windowed {
                builder = builder.history_window(NonZeroUsize::new(40).unwrap());
            }
            builder.build()
        })
        .bench_local_values(|agent| block_on(agent.answer("s", Message::user("next"))).unwrap());
}
