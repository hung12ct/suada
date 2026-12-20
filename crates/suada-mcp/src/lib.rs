//! A [Model Context Protocol](https://modelcontextprotocol.io) client for
//! suada agents: connects to a server and turns its tools into
//! [`Tool`](suada_tools::Tool)s. Built on [`rmcp`], the official SDK,
//! re-exported for its transports.
//!
//! ```no_run
//! # #[cfg(feature = "stdio")]
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! use suada_mcp::Client;
//! use suada_mcp::rmcp::transport::TokioChildProcess;
//! use suada_tools::Registry;
//!
//! let server = TokioChildProcess::new(tokio::process::Command::new("my-mcp-server"))?;
//! let session = Client::new().with_prefix("fs_").connect(server).await?;
//!
//! let mut tools = Registry::builder();
//! for skipped in session.register_into(&mut tools).await? {
//!     eprintln!("{skipped}");
//! }
//! let registry = tools.build()?;
//! // … run agents with `registry`, then:
//! session.close().await?;
//! # Ok(())
//! # }
//! ```
//!
//! Any `rmcp` transport connects. The `stdio` feature adds the child-process
//! one, `http` the streamable HTTP one (over rustls).
//!
//! # Approval
//!
//! Every remote tool [requires confirmation] unless
//! [`Client::with_confirmation`] turns that off: the agent asks its approver,
//! or a permission policy allows the call, before anything reaches the
//! server. Tool descriptions and results are written by the server and read
//! by the model, so a hostile server can attempt prompt injection; the gate
//! keeps a person or an explicit policy in between. What a server says about
//! its own tools never opens the gate. Its `readOnlyHint` does set
//! [`read_only`], so a tool that may run without asking can start early when
//! the agent speculates; a server that lies about the hint then runs a call
//! the model went on to abandon.
//!
//! Give a server you do not control a [prefix](Client::with_prefix), so its
//! tools cannot take the names of yours.
//!
//! # Bounds
//!
//! [`Limits`] caps what a server can put in front of the model: the number
//! of tools, the size of each definition, the text of each result. Listing
//! also refuses a server that pages without end, and the handshake and each
//! listing have a [time limit](Client::with_setup_timeout). A call fails
//! after [10 minutes](Client::with_call_timeout) without an answer or
//! progress; that also ends one whose answer `rmcp` drops because it is not
//! valid JSON-RPC. The transport bounds a single message (16 MiB by default
//! in `rmcp`).
//!
//! # Schemas
//!
//! Input schemas go to the model provider as the server wrote them (keys
//! sorted), and one schema a provider refuses fails the whole request. So a
//! tool is skipped, with a [`SkipReason`], when its schema has a shape some
//! provider is known to refuse. The only rewrites keep the meaning: an
//! array without `items` gets `"items": {}`, and an object root without
//! `type` or `properties` gets them.
//!
//! # Results
//!
//! Text blocks are joined. Images, audio and binary resources become short
//! placeholders (`[image image/png, 12.0 KB]`): base64 never reaches the
//! model. A result with no text shows its structured content as JSON. When
//! there is more than text, [`ToolOutput::structured`] holds the whole
//! [`CallToolResult`](rmcp::model::CallToolResult) for result hooks. A result
//! the server flags as an error is a [`ToolError`](suada_tools::ToolError)
//! with that text. Progress the server reports for a call goes to
//! [`ToolCx::report_progress`].
//!
//! Pass credentials to an HTTP server in headers, not in its URL: errors
//! for your logs, and `rmcp`'s own logs, can quote the URL. The model never
//! reads it.
//!
//! # Lifetime
//!
//! A [`Session`] and the tools it listed share one connection, which closes
//! when the last of them is dropped, or at [`Session::close`]. A dropped call
//! tells the server to cancel it. Once the connection ends, calls fail with
//! [`Permanent`](suada_tools::ToolErrorKind::Permanent) errors; nothing
//! connects again. Over HTTP, where a session outlives its connections,
//! `rmcp` resumes cut streams and opens an expired session again
//! (`reinit_on_expired_session` in its transport config). A listing is
//! a snapshot; [`Session::tools_changed`] says when to take another.
//!
//! [requires confirmation]: suada_tools::ToolDescriptor::requires_confirmation
//! [`read_only`]: suada_tools::ToolDescriptor::read_only
//! [`ToolOutput::structured`]: suada_tools::ToolOutput::structured()
//! [`ToolCx::report_progress`]: suada_tools::ToolCx::report_progress

mod client;
mod content;
mod error;
mod schema;
mod session;
mod tool;

pub use rmcp;

pub use client::{Client, Limits};
pub use error::{Error, SdkError, SkipReason, SkippedTool};
pub use session::{Listing, Session};

#[cfg(test)]
mod tests {
    #[test]
    fn shared_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Client>();
        check::<crate::Session>();
        check::<crate::Error>();
        check::<crate::Listing>();
    }
}
