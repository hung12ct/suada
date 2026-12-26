//! `suada` is an LLM agent library: a deterministic `ReAct` loop with
//! parallel tool execution, typed event streaming, human-in-the-loop
//! approvals, and token-budget-aware context management.
//!
//! This facade crate re-exports the workspace crates: the core types at the
//! root, the loop as [`agent`], session stores as [`history`] (the file
//! and SQL stores behind the `file`, `mysql`, `postgres` and `sqlite`
//! features), memory-note stores as [`notes`], the tool layer as [`tools`],
//! provider-neutral LLM plumbing (router, SSE) as [`llm`], each provider
//! behind its cargo feature (`anthropic`, `openai`, `gemini`), and tools of Model
//! Context Protocol servers as `mcp` (features `mcp`, `mcp-stdio` and
//! `mcp-http`). OpenTelemetry export is `telemetry` (features `telemetry`,
//! `telemetry-http`, `telemetry-grpc`), and a signed audit trail `auditlog`
//! (features `auditlog`, `auditlog-http`, `auditlog-grpc`). Instructions a
//! model loads on demand are `skills` (feature `skills`), and test suites
//! for agents `eval` (features `eval`, `eval-yaml`). Ready-made tools are
//! `builtin` (features `http-request`, `read-url`, `file-read`, `web-search`).
//!
//! The types most programs name are in [`prelude`]. See `PLAN.md` in the
//! repository for the roadmap, and `examples/` for runnable programs.
//!
#![cfg_attr(feature = "fake", doc = "```")]
#![cfg_attr(not(feature = "fake"), doc = "```ignore")]
//! # futures_executor::block_on(async {
//! use std::sync::Arc;
//!
//! use suada::llm::fake::{ScriptedProvider, Turn};
//! use suada::prelude::*;
//!
//! let llm = Arc::new(ScriptedProvider::new([Turn::text("Hello!")]));
//! let sessions = Arc::new(InMemorySessions::new());
//! let agent = Agent::builder(llm, sessions).build();
//! assert_eq!(agent.answer("s1", Message::user("hi")).await?, "Hello!");
//! # Ok::<(), AgentError>(())
//! # }).unwrap();
//! ```

// The README's example compiles as a doctest, so it tracks the API; it
// drives the scripted model.
#[cfg(all(doctest, feature = "fake"))]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

pub use suada_agent as agent;
pub use suada_core::*;
pub use suada_history as history;
pub use suada_llm as llm;
pub use suada_memory as notes;
pub use suada_tools as tools;

#[cfg(feature = "anthropic")]
pub use suada_anthropic as anthropic;
#[cfg(feature = "auditlog")]
pub use suada_auditlog as auditlog;
#[cfg(any(
    feature = "file-read",
    feature = "http-request",
    feature = "read-url",
    feature = "web-search"
))]
pub use suada_builtin_tools as builtin;
#[cfg(feature = "eval")]
pub use suada_eval as eval;
#[cfg(feature = "gemini")]
pub use suada_gemini as gemini;
#[cfg(feature = "mcp")]
pub use suada_mcp as mcp;
#[cfg(feature = "openai")]
pub use suada_openai as openai;
#[cfg(feature = "skills")]
pub use suada_skills as skills;
#[cfg(feature = "telemetry")]
pub use suada_telemetry as telemetry;

/// The types most programs name: `use suada::prelude::*;`.
///
/// Only names unlikely to clash with an application's own: an agent and
/// its policies, messages, the session store, and the tool layer. Event
/// payloads stay in [`event`].
pub mod prelude {
    pub use suada_agent::{
        Agent, AgentBuilder, AgentError, LoopPolicy, PromptCache, RetryPolicy, SubAgent,
    };
    pub use suada_core::{
        GenerateRequest, LlmError, LlmProvider, Message, Role, SessionManager, TokenUsage, ToolCall,
    };
    pub use suada_history::InMemorySessions;
    pub use suada_tools::{FnTool, Registry, Tool, ToolCx, ToolError, ToolOutput};

    #[cfg(feature = "anthropic")]
    pub use suada_anthropic::Anthropic;
    #[cfg(feature = "gemini")]
    pub use suada_gemini::Gemini;
    #[cfg(feature = "openai")]
    pub use suada_openai::OpenAi;
}
