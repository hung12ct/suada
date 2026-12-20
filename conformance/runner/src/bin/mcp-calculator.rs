//! The [`Calculator`] MCP server over stdio.

use rmcp::ServiceExt as _;
use suada_conformance::mcp_server::Calculator;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let running = Calculator.serve(rmcp::transport::stdio()).await?;
    running.waiting().await?;
    Ok(())
}
