//! `bonagent` is an LLM agent library: a deterministic `ReAct` loop with
//! parallel tool execution, typed event streaming, sub-agents, human-in-the-loop
//! approvals, and token-budget-aware context management.
//!
//! This facade crate re-exports the workspace crates. Only the core types
//! exist so far; see `PLAN.md` in the repository for the roadmap.

pub use bonagent_core::*;
