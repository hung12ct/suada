//! `suada` is an LLM agent library: a deterministic `ReAct` loop with
//! parallel tool execution, typed event streaming, sub-agents, human-in-the-loop
//! approvals, and token-budget-aware context management.
//!
//! This facade crate re-exports the workspace crates: the core types at the
//! root, the loop as [`agent`], session stores as [`history`], the tool
//! layer as [`tools`], provider-neutral LLM plumbing (router, SSE) as
//! [`llm`], and each provider behind its cargo feature (`anthropic`). See
//! `PLAN.md` in the repository for the roadmap.

pub use suada_agent as agent;
pub use suada_core::*;
pub use suada_history as history;
pub use suada_llm as llm;
pub use suada_tools as tools;

#[cfg(feature = "anthropic")]
pub use suada_anthropic as anthropic;
