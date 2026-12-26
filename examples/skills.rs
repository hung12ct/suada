//! Skills and a tool cache: the system prompt names what the agent knows
//! how to do, the model reads the instructions when it needs them, and the
//! same lookup twice runs once.
//!
//! ```sh
//! cargo run -p suada-examples --example skills
//! ```

#![expect(clippy::print_stdout, reason = "the example's output")]

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;
use suada::skills::{MemoryFiles, SkillSet, Trust};
use suada::tools::ToolCache;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct OrderArgs {
    /// The order ID.
    id: u64,
}

const REFUNDS: &str = "---
name: refunds
description: How to handle a refund request. Use when a customer wants money back.
---
1. Look the order up.
2. Read policy.md and check the order against it.
3. Say how much is refunded, and when it arrives.
";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `Directory::new("skills")` loads a directory instead.
    let files = MemoryFiles::new([
        ("refunds/SKILL.md", REFUNDS),
        ("refunds/policy.md", "Full refund within 30 days."),
    ]);
    let skills = SkillSet::builder()
        .source(files, Trust::Trusted)
        .load()
        .await?;
    for skipped in skills.skipped() {
        println!("skill skipped: {skipped}");
    }

    let lookups = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&lookups);
    let find_order = FnTool::new(
        "find_order",
        "Looks an order up",
        move |args: OrderArgs, _: ToolCx| {
            counted.fetch_add(1, Ordering::Relaxed);
            async move {
                Ok::<_, ToolError>(ToolOutput::text(format!(
                    "order {}: 40 USD, 5 days ago",
                    args.id
                )))
            }
        },
    )?
    .with_cacheable(true);
    let mut tools = Registry::builder();
    tools.register(find_order)?;
    skills.register_into(&mut tools)?;

    // The model finds the skill in its prompt, then reads what it needs.
    let call = |id: &str, tool: &str, args: &str| Turn::tool_calls([ToolCall::new(id, tool, args)]);
    let llm = Arc::new(ScriptedProvider::new([
        call("1", "read_skill", r#"{"name":"refunds"}"#),
        call("2", "find_order", r#"{"id":1001}"#),
        call(
            "3",
            "read_skill",
            r#"{"name":"refunds","path":"policy.md"}"#,
        ),
        Turn::text("You get 40 USD back within 5 days."),
        call("4", "find_order", r#"{ "id": 1001 }"#),
        Turn::text("Order 1001 was 40 USD."),
    ]));
    let prompt = skills.extend_prompt("You are a support agent.");
    println!("{prompt}\n");
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt(prompt));
    let cache = ToolCache::new(
        NonZeroUsize::MIN.saturating_add(99),
        Duration::from_secs(60),
    );
    let agent = Agent::builder(llm, sessions)
        .tools(tools.build()?)
        .tool_layer(cache)
        .build();

    for question in ["I want my money back for order 1001.", "What did it cost?"] {
        let answer = agent.answer("customer-1", Message::user(question)).await?;
        println!("> {question}\n{answer}");
    }
    println!("lookups run: {}", lookups.load(Ordering::Relaxed));
    Ok(())
}
