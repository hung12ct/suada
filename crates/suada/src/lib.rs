//! `suada` is an LLM agent library: a deterministic `ReAct` loop with
//! parallel tool execution, typed event streaming, human-in-the-loop
//! approvals, and token-budget-aware context management.
//!
//! This facade crate re-exports the workspace crates. Always there are the
//! core types at the root, the loop as [`agent`], session stores as
//! [`history`], memory-note stores as [`notes`], the tool layer as
//! [`tools`], and provider-neutral LLM plumbing as [`llm`]. The rest is
//! behind cargo features, all off by default:
//!
//! | Feature | What it adds |
//! |---|---|
//! | `anthropic`, `openai`, `gemini` | A model provider, as the module of that name |
//! | `gemini-adc` | Application Default Credentials for Vertex AI |
//! | `file`, `mysql`, `postgres`, `sqlite` | A session store in `history` |
//! | `mcp-stdio`, `mcp-http` | Tools of Model Context Protocol servers over that transport, as `mcp`; `mcp` alone has neither |
//! | `http-request`, `read-url`, `file-read`, `web-search` | A ready-made tool, in `builtin` |
//! | `skills` | Instructions a model loads on demand, as `skills` |
//! | `eval` | Test suites for agents, as `eval`; `eval-yaml` reads them from YAML |
//! | `telemetry-http`, `telemetry-grpc` | OpenTelemetry export over OTLP, as `telemetry`; `telemetry` alone has the layers without the exporter |
//! | `auditlog` | An audit trail, signed when given a key, as `auditlog`; `auditlog-http` and `auditlog-grpc` send it to an OTLP collector |
//! | `fake` | Scripted models and tools for tests: `llm::fake`, `tools::fake` |
//!
//! The types most programs name are in [`prelude`]; `examples/`
//! in the repository has runnable programs.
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
