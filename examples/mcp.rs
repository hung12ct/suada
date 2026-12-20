//! An agent using the tools of a Model Context Protocol server. The server
//! runs in this process and the model is scripted, so it works offline: the
//! model calls `calc_add`, the approver lets it through, the server answers.
//!
//! Run with `cargo run -p suada-examples --example mcp`.
//!
//! For a server started as a program, enable `mcp-stdio` and connect a
//! `TokioChildProcess`; for a remote one, `mcp-http` and a
//! `StreamableHttpClientTransport` (both in `suada::mcp::rmcp::transport`).

// An example's output is its point.
#![expect(clippy::print_stdout)]

use std::sync::Arc;

use rmcp::handler::server::wrapper::Parameters;
use rmcp::{ServerHandler, ServiceExt as _, tool, tool_handler, tool_router};
use suada::agent::{ApprovalRequest, Decision};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::mcp;
use suada::prelude::*;

/// The server.
struct Calculator;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Add {
    /// First addend.
    a: i64,
    /// Second addend.
    b: i64,
}

#[tool_router]
impl Calculator {
    #[tool(description = "Add two integers.")]
    fn add(Parameters(Add { a, b }): Parameters<Add>) -> String {
        a.saturating_add(b).to_string()
    }
}

#[tool_handler]
#[expect(clippy::unused_async_trait_impl, reason = "written by the macro")]
impl ServerHandler for Calculator {}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (client_end, server_end) = tokio::io::duplex(4096);
    let server = tokio::spawn(async move {
        let running = Calculator.serve(server_end).await?;
        running.waiting().await?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    });

    let session = mcp::Client::new()
        .with_prefix("calc_")
        .connect(client_end)
        .await?;
    let mut tools = Registry::builder();
    for skipped in session.register_into(&mut tools).await? {
        println!("{skipped}");
    }
    let tools = tools.build()?;
    for tool in &tools {
        let d = tool.descriptor();
        println!("{}: {} {:?}", d.name, d.description, d.parameters);
    }

    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("call_1", "calc_add", r#"{"a":2,"b":40}"#)]),
        Turn::text("2 + 40 is 42."),
    ]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(tools)
        // Remote tools ask before every call; a real host shows a person.
        .approver(|request: ApprovalRequest| {
            println!("approving {} {}", request.tool, request.arguments);
            async { Decision::Approve }
        })
        .build();
    println!("{}", agent.answer("demo", Message::user("2 + 40?")).await?);

    session.close().await?;
    server.await?.map_err(|e| e.to_string())?;
    Ok(())
}
