//! Hooks and long-term memory, driven by a scripted model so it runs
//! offline: a policy hook refuses an empty question, an event hook counts
//! the tokens every run spends, the agent's memory notes join its system
//! prompt, and a consolidator curates the notes after the run.
//!
//! Run with `cargo run -p suada --example hooks_memory --features fake`.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use suada::agent::{Consolidator, HookError, MemoryConfig, RunStart};
use suada::event::{Event, EventKind};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::memory::{Note, NoteQuery, NoteStore as _};
use suada::notes::InMemoryNotes;
use suada::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let llm = Arc::new(ScriptedProvider::new([Turn::text(
        "21°C and clear in Hanoi.",
    )
    .with_usage(TokenUsage::new(120, 9))]));
    // The consolidator's own model: it answers with the curated notes.
    let curator = Arc::new(ScriptedProvider::new([Turn::text(
        r#"{"notes":[
            {"key":"city","content":"user lives in Hanoi","tags":[]},
            {"key":"units","content":"user prefers metric units","tags":["preference"]}
        ]}"#,
    )]));

    let notes = Arc::new(InMemoryNotes::new());
    notes
        .put("user:42", Note::new("city", "user lives in Hanoi"))
        .await?;

    let spent = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&spent);
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
    let agent = Agent::builder(llm, sessions)
        .before_run(|run: RunStart<'_>| {
            let empty = run.input.is_some_and(|m| m.content.trim().is_empty());
            std::future::ready(if empty {
                Err(HookError::msg("empty question"))
            } else {
                Ok(())
            })
        })
        .on_event(move |_: &str, event: &Event| {
            if let EventKind::Usage(usage) = &event.kind {
                counter.fetch_add(usage.usage.total_tokens, Ordering::Relaxed);
            }
        })
        .memory(notes.clone(), MemoryConfig::new())
        // Every session of this user shares one set of notes.
        .memory_scope(|_: &str| Some("user:42".to_owned()))
        .memory_consolidator(
            Consolidator::new(curator, notes.clone()).with_min_messages(NonZeroUsize::MIN),
        )
        .build();

    if let Err(err) = agent.answer("chat-1", Message::user("  ")).await {
        // The hook's reason is the error's source.
        let reason = std::error::Error::source(&err).map(ToString::to_string);
        println!("refused: {err}: {}", reason.unwrap_or_default());
    }

    let answer = agent.answer("chat-1", Message::user("Weather?")).await?;
    println!("answer: {answer}");

    // Consolidation runs in the background; wait for it before exiting.
    agent.shutdown().await;
    println!("tokens spent: {}", spent.load(Ordering::Relaxed));
    for note in notes.list("user:42", &NoteQuery::default()).await? {
        println!("note {}: {}", note.key, note.content);
    }
    Ok(())
}
