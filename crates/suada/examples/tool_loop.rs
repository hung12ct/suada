//! An agent with one tool, driven by a scripted model so it runs offline:
//! the model calls `weather`, reads the result, then answers. Every event
//! of the run is printed as it streams.
//!
//! Run with `cargo run -p suada --example tool_loop --features fake`.
//! Swap the `ScriptedProvider` for `suada::anthropic::Anthropic` (feature
//! `anthropic`) to talk to a real model.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use futures_util::StreamExt as _;
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WeatherArgs {
    /// The city to look up.
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weather = FnTool::new(
        "weather",
        "Current weather for a city",
        |args: WeatherArgs, _: ToolCx| async move {
            Ok::<_, ToolError>(ToolOutput::text(format!("{}: 21°C, clear", args.city)))
        },
    )?;
    let mut tools = Registry::builder();
    tools.register(weather)?;

    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("call_1", "weather", r#"{"city":"Hanoi"}"#)]),
        Turn::text("It is 21°C and clear in Hanoi."),
    ]));
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
    let agent = Agent::builder(llm, sessions).tools(tools.build()?).build();

    let mut run = agent.run("demo", Message::user("Weather in Hanoi?"));
    while let Some(event) = run.next().await {
        println!("{}", serde_json::to_string(&event)?);
    }
    Ok(())
}
