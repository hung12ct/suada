//! An agent that hands work to others: a researcher it calls as a tool,
//! whose events show up on its own stream, and a writer that works in the
//! background while the conversation goes on. Scripted models, so it runs
//! offline:
//!
//! `cargo run -p suada-examples --example subagents`

// A program that talks to its user prints.
#![expect(clippy::print_stdout)]

use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt as _;
use suada::agent::{AsyncTasks, SubAgent};
use suada::event::EventKind;
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

/// A worker: an agent with its own model and system prompt.
fn worker(prompt: &str, reply: &str) -> Agent {
    let model = Arc::new(ScriptedProvider::new([Turn::text(reply)]));
    let sessions = InMemorySessions::new().with_system_prompt(prompt);
    Agent::builder(model, Arc::new(sessions)).build()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let researcher = worker("You research facts.", "Rust 1.0 came out in May 2015.");
    let writer = worker("You write reports.", "Rust turned ten in 2025. It began...");

    let sessions = Arc::new(InMemorySessions::new());
    let tasks = AsyncTasks::builder(sessions.clone())
        .worker("writer", "Writes long reports.", writer)
        .build();

    let mut tools = Registry::builder();
    tools.register(SubAgent::new(
        "researcher",
        "Researches one question.",
        researcher,
    )?)?;
    tasks.register(&mut tools)?;

    let ask = r#"{"task_description":"When did Rust 1.0 come out?"}"#;
    let start = r#"{"agent_name":"writer","task_description":"Write about ten years of Rust."}"#;
    let model = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "researcher", ask)]),
        Turn::tool_calls([ToolCall::new("c2", "start_async_task", start)]),
        Turn::text("It came out in May 2015. The report is on its way."),
    ]));
    let agent = Agent::builder(model, sessions)
        .tools(tools.build()?)
        .build();

    let mut run = agent.run(
        "s",
        Message::user("Write me a report on ten years of Rust."),
    );
    while let Some(event) = run.next().await {
        // A worker's events carry its name.
        let who = event.source.as_deref().unwrap_or("agent").to_owned();
        match event.kind {
            EventKind::Content(text) => println!("[{who}] {}", text.text),
            EventKind::ToolCall(call) => println!("[{who}] calls {}", call.name),
            EventKind::Error(err) => println!("[{who}] failed: {}", err.message),
            _ => {}
        }
    }

    for task in tasks.list("s").await? {
        let task = tasks
            .wait("s", &task.task_id, Duration::from_secs(10))
            .await?;
        println!("[{}] {:?}: {}", task.agent_name, task.status, task.result);
    }
    Ok(())
}
