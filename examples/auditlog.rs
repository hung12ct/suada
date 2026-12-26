//! An audit trail: every tool call, approval and policy ruling of an agent
//! as a numbered, signed record in a file, and a check that none was
//! changed or removed.
//!
//! Run with `cargo run -p suada-examples --example auditlog`.

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use suada::agent::{ApprovalRequest, Decision, PermissionRules};
use suada::auditlog::{Actor, Audit, AuditLog, JsonLines, Record, SigningKey, verify};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;
use suada::tools::fake::FakeTool;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!("suada-audit-{}.jsonl", std::process::id()));
    // In production the key comes from a secret store, and `OtlpSink`
    // (feature `auditlog-http`) sends the records to a collector.
    let key = SigningKey::new("an example key, not a secret")?;
    let log = AuditLog::builder(JsonLines::open(&path)?)
        .signing_key(key.clone())
        .build()?;
    // Sessions here are named `tenant/user`.
    let audit = Audit::builder(log.clone(), |session: &str| {
        let (tenant, user) = session.split_once('/').unwrap_or((session, "unknown"));
        Actor::tenant(tenant).with_actor(user)
    })
    .build();

    let mut tools = Registry::builder();
    tools.register(FakeTool::new("search").with_result("order 7: 40 EUR"))?;
    tools.register(FakeTool::new("refund").with_result("refunded"))?;
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "search", r#"{"order":7}"#)]),
        Turn::tool_calls([ToolCall::new("c2", "refund", r#"{"order":7}"#)]),
        Turn::text("Your 40 EUR are on their way."),
    ]));
    let agent = audit
        .instrument(Agent::builder(llm, Arc::new(InMemorySessions::new())))
        .tools(tools.build()?)
        .permissions(PermissionRules::new().confirm(["refund"])?)
        .approver(|_: ApprovalRequest| async { Decision::Approve })
        .build();
    let answer = agent
        .answer("acme/alice", Message::user("Refund order 7, please."))
        .await?;
    println!("{answer}\n");
    log.close().await?;

    let stored = std::fs::read_to_string(&path)?;
    std::fs::remove_file(&path)?;
    let mut records = Vec::new();
    for line in stored.lines() {
        let record: Record = serde_json::from_str(line)?;
        println!("{} {}", record.sequence, record.body);
        records.push(record);
    }
    let whole = verify(&key, records.clone());
    println!("\nuntouched: clean = {}", whole.is_clean());
    // Someone removes the approval.
    records.remove(2);
    let cut = verify(&key, records);
    println!(
        "one removed: clean = {}, gaps = {:?}",
        cut.is_clean(),
        cut.gaps
    );
    Ok(())
}
