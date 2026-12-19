//! Conversations kept as files: two turns with a scripted model, a branch
//! that redoes the last turn, and the sidebar view of the sessions (titles,
//! soft deletion, restore). The files use the format of Go's
//! `FileSessionManager`, so gopheragent reads them too.
//!
//! Run with `cargo run -p suada-examples --example sessions`.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use suada::history::{FileSessions, SessionCatalog, SessionQuery};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("suada-sessions-{}", std::process::id()));
    let sessions = Arc::new(FileSessions::new(&dir).with_system_prompt("You are terse."));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("Hanoi."),
        Turn::text("About 8.5 million."),
        Turn::text("Pho."),
    ]));
    let store: Arc<dyn SessionManager> = sessions.clone();
    let agent = Agent::builder(llm, store).build();

    agent
        .answer("user-1:trip", Message::user("Capital of Vietnam?"))
        .await?;
    agent
        .answer("user-1:trip", Message::user("Population?"))
        .await?;
    sessions
        .set_title("user-1:trip", Some("Vietnam trip"))
        .await?;

    // Redo the last turn on a branch: the original keeps its answer.
    let branch = agent.fork_at_last_user("user-1:trip").await?;
    let answer = agent.answer(&branch, Message::user("Famous dish?")).await?;
    println!("branch {branch} answered: {answer}");

    for meta in sessions.query("user-1:", &SessionQuery::default()).await? {
        let title = meta.title.as_deref().unwrap_or("(untitled)");
        println!("{} — {title}, {} messages", meta.key, meta.message_count);
    }

    sessions.soft_delete(&branch).await?;
    let listed = sessions.query("user-1:", &SessionQuery::default()).await?;
    println!("after deleting the branch: {} session listed", listed.len());
    sessions.restore(&branch).await?;

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
