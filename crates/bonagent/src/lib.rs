//! `bonagent` is an LLM agent library: a deterministic `ReAct` loop with
//! parallel tool execution, typed event streaming, sub-agents, human-in-the-loop
//! approvals, and token-budget-aware context management.
//!
//! This facade crate re-exports the workspace crates: the core types at the
//! root and the tool layer as [`tools`]. See `PLAN.md` in the repository
//! for the roadmap.

pub use bonagent_core::*;
pub use bonagent_tools as tools;
