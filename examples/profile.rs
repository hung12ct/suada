//! A behavior profile: after each run that saved enough new messages, a
//! cheap model merges what it learned about the user into one paragraph,
//! in the background; the next runs carry it in their system prompt.
//!
//! Run with `cargo run -p suada-examples --example profile`.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::num::NonZeroUsize;
use std::sync::Arc;

use suada::agent::ProfileSummarizer;
use suada::history::InMemorySessions;
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are helpful."));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("`cargo new app`, then `cargo run`."),
        Turn::text("Use `Arc<Mutex<T>>`."),
    ]));
    let cheap = Arc::new(ScriptedProvider::new([Turn::text(
        "Expert Rust user; wants short answers with commands, no prose.",
    )]));
    // Go's schedule is 20 messages, then every 10; two keep the demo short.
    let two = NonZeroUsize::new(2).ok_or("two is not zero")?;
    let store: Arc<dyn SessionManager> = sessions.clone();
    let agent = Agent::builder(llm, store)
        .profile_summarizer(ProfileSummarizer::new(cheap).with_schedule(two, two))
        .build();

    agent
        .answer(
            "user-1",
            Message::user("New Rust project? Just the commands."),
        )
        .await?;
    // The summary runs in the background; wait for it as a server would
    // before it exits.
    agent.shutdown().await;
    if let Some(profile) = sessions.profile("user-1").await? {
        println!(
            "learned after {} messages: {}",
            profile.covered, profile.text
        );
    }

    let reply = agent
        .answer("user-1", Message::user("Share state across threads?"))
        .await?;
    println!("next answer, with the profile in its prompt: {reply}");
    agent.shutdown().await;
    Ok(())
}
