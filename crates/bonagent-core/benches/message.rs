//! (De)serialization cost of history and events, the per-turn work of every
//! storage backend and SSE relay. Run with `cargo bench -p bonagent-core`;
//! the allocation columns come from divan's counting allocator.

// Benches are not library code: a panic here is a failed run, nothing more.
#![expect(clippy::unwrap_used)]

use bonagent_core::event::{ContentEvent, Event, ToolCallEvent};
use bonagent_core::{ContentPart, Message, Session, ToolCall};
use divan::{AllocProfiler, Bencher, black_box};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// A 40-message session: a system prompt, then user / tool-calling
/// assistant / tool / final assistant rounds, one with an image.
fn session() -> Session {
    let mut s = Session::new("bench");
    s.messages
        .push(Message::system("You are a research assistant. ".repeat(20)));
    for i in 0..13 {
        let mut user = Message::user(format!("Question {i}: what changed in the report?"));
        if i == 0 {
            user.parts = vec![
                ContentPart::text("See chart"),
                ContentPart::image_bytes("image/png", vec![7u8; 4096]),
            ];
        }
        s.messages.push(user);
        s.messages.push(Message::assistant_tool_calls(
            "",
            vec![ToolCall::new(
                format!("call_{i}"),
                "search",
                r#"{"q":"report changes","k":5}"#,
            )],
        ));
        s.messages.push(Message::tool_result(
            format!("call_{i}"),
            "result line\n".repeat(40),
        ));
    }
    s.messages.push(Message::assistant("Summary of findings."));
    s
}

#[divan::bench]
fn session_serialize(bencher: Bencher<'_, '_>) {
    let s = session();
    bencher.bench_local(|| serde_json::to_vec(black_box(&s)).unwrap());
}

#[divan::bench]
fn session_deserialize(bencher: Bencher<'_, '_>) {
    let bytes = serde_json::to_vec(&session()).unwrap();
    bencher.bench_local(|| serde_json::from_slice::<Session>(black_box(&bytes)).unwrap());
}

#[divan::bench]
fn event_encode_content(bencher: Bencher<'_, '_>) {
    let ev = Event::from(ContentEvent {
        text: "Hello, world".into(),
    });
    bencher.bench_local(|| serde_json::to_vec(black_box(&ev)).unwrap());
}

#[divan::bench]
fn event_decode_tool_call(bencher: Bencher<'_, '_>) {
    let ev = Event::from(ToolCallEvent {
        id: "corr-1".into(),
        name: "search".into(),
        args: r#"{"q":"x"}"#.into(),
        ..ToolCallEvent::default()
    });
    let bytes = serde_json::to_vec(&ev).unwrap();
    bencher.bench_local(|| serde_json::from_slice::<Event>(black_box(&bytes)).unwrap());
}
