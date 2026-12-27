//! A question to the user that can wait for hours: the model calls
//! `ask_user`, the run ends, and the answer, whenever it comes, resumes the
//! session from another agent over the same store. Driven by a scripted
//! model so it runs offline.
//!
//! Run with `cargo run -p suada-examples --example ask_user`.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::collections::HashMap;
use std::sync::Arc;

use futures_util::StreamExt as _;
use suada::agent::Decision;
use suada::event::EventKind;
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Ask {
    /// What to ask.
    question: String,
}

/// An agent of one process: nothing is shared with another but `store`.
fn agent(store: Arc<InMemorySessions>, script: Turn) -> Result<Agent, Box<dyn std::error::Error>> {
    // The answer takes the tool's place, so its body runs only if someone
    // approves the call instead of answering it.
    let ask = FnTool::new(
        "ask_user",
        "Asks the user",
        |ask: Ask, _: ToolCx| async move {
            Err::<ToolOutput, _>(ToolError::user(format!("not answered: {}", ask.question)))
        },
    )?
    .with_confirmation(true);
    let mut tools = Registry::builder();
    tools.register(ask)?;
    Ok(
        Agent::builder(Arc::new(ScriptedProvider::new([script])), store)
            .tools(tools.build()?)
            .defer_approvals(true)
            .build(),
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(InMemorySessions::new());
    let question = r#"{"question":"Which city are you in?"}"#;
    let first = agent(
        Arc::clone(&store),
        Turn::tool_calls([ToolCall::new("call_1", "ask_user", question)]),
    )?;
    // Ends with `AgentError::ApprovalPending`: the question is stored.
    if let Err(waiting) = first.answer("chat", Message::user("Weather?")).await {
        println!("{waiting}");
    }
    drop(first);

    // Hours later, in another process.
    let second = agent(store, Turn::text("It is 21°C in Hanoi."))?;
    let mut answers = HashMap::new();
    for asked in second.pending_approvals("chat").await? {
        println!("{}: {}", asked.tool, asked.arguments);
        answers.insert(asked.id, Decision::Answer("Hanoi".to_owned()));
    }
    let mut run = second.resume("chat", answers);
    while let Some(event) = run.next().await {
        if let EventKind::Content(content) = event.kind {
            println!("{}", content.text);
        }
    }
    Ok(())
}
