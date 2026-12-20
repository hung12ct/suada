//! A small MCP server built on the official SDK, for the tests that need a
//! real one: `tests/mcp.rs` runs it over stdio and over HTTP.

use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{ServerCapabilities, ServerConfig};
use rmcp::{ServerHandler, tool, tool_handler, tool_router};

/// Adds numbers and reports where it runs.
#[derive(Debug, Clone, Copy, Default)]
pub struct Calculator;

/// Arguments of `add`.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct Add {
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

    #[tool(
        description = "The server's process ID.",
        annotations(read_only_hint = true)
    )]
    fn pid() -> String {
        std::process::id().to_string()
    }
}

#[tool_handler]
#[expect(clippy::unused_async_trait_impl, reason = "written by the macro")]
impl ServerHandler for Calculator {
    fn get_info(&self) -> ServerConfig {
        let capabilities = ServerCapabilities::builder().enable_tools().build();
        ServerConfig::new(capabilities).with_instructions("Use add for sums.")
    }
}
