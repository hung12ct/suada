//! Text the loop writes for the model or the consumer. Kept word for word
//! with the Go reference, whose wording is tuned for model behavior.

use std::fmt::Display;

/// How many iterations before the cap the soft landing starts.
pub(crate) const SOFT_LANDING_MARGIN: u32 = 2;

/// Marks the soft-landing system message, so it is added at most once.
const SOFT_LANDING_SENTINEL: &str = "[soft-landing]";

/// Appended, as a system message, to the requests of the last
/// [`SOFT_LANDING_MARGIN`] iterations. Never stored.
pub(crate) const SOFT_LANDING_HINT: &str = "[soft-landing] You are approaching the iteration limit for this run. Stop calling tools and produce the final answer to the user now.";

/// Thought announcing the soft landing.
pub(crate) const SOFT_LANDING_NOTICE: &str =
    "System: Nudging Agent for a soft landing before MaxIters limit is reached.";

/// Appended, as a system message, to the request of the closing call after
/// the per-run tool-call cap, which may not use tools. Never stored. Its
/// job is an honest answer: from the results at hand, naming what is left
/// undone, with nothing invented.
pub(crate) const TOOL_BUDGET_HINT: &str = "[tool-budget] The tool-call budget for this run is used up, so no more tools can run. Write the final answer to the user now, using only the conversation and the tool results above. If part of the request is unfinished, say so plainly and say what is missing. Do not claim work that did not happen, do not invent results, and do not ask to call a tool.";

/// Thought announcing the closing call after the per-run tool-call cap.
pub(crate) const TOOL_BUDGET_NOTICE: &str = "System: Tool-call budget for this run is used up; asking the agent for a final answer without tools.";

/// Thought announcing a confirmation gate.
pub(crate) const CONFIRMATION_NOTICE: &str = "CRITICAL: Tool requires human confirmation.";

/// Whether `content` is the soft-landing hint (or one like it).
pub(crate) fn is_soft_landing(content: &str) -> bool {
    content.contains(SOFT_LANDING_SENTINEL)
}

/// The result for a call to a tool that is not registered.
pub(crate) fn tool_not_found(tool: &str) -> String {
    format!("agent: tool {tool:?} not found in registry")
}

/// The result for a call that needs approval when nothing can grant it.
pub(crate) fn confirmation_unconfigured(tool: &str) -> String {
    format!(
        "agent: tool {tool:?} requires confirmation but no ConfirmHITL handler or PermissionAllow rule resolved the gate. This is a host-side configuration bug, not a user denial — do not tell the user they refused. Tell them the tool needs operator approval that has not been wired up, and ask whether you should proceed with an alternative the tool gate does not cover."
    )
}

/// The result for a failed call: the error plus a recovery hint, which
/// measurably improves first-retry success over the bare error.
pub(crate) fn tool_error_hint(tool: &str, error: impl Display) -> String {
    format!(
        "[TOOL_ERROR] The tool `{tool}` failed:\n{error}\n\nThis was a tool-side failure, not a model error. Analyze the error message, correct the arguments, and retry. If the error indicates the request is impossible or the tool is unavailable, stop calling this tool and report the limitation to the user."
    )
}

/// Thought announcing that the per-turn cap dropped calls.
pub(crate) fn turn_budget_exceeded(limit: usize, total: usize) -> String {
    format!(
        "Tool-call budget exceeded: executing first {limit} of {total}; dropping {}.",
        total.saturating_sub(limit)
    )
}

/// The result for a call dropped by the per-turn cap.
pub(crate) fn dropped_by_turn_budget(limit: usize) -> String {
    format!(
        "tools: dropped by per-turn tool-call budget (max={limit}); retry fewer calls next turn."
    )
}

/// Thought announcing that a call's result comes from its speculative run.
pub(crate) fn reusing_speculative(tool: &str) -> String {
    format!("Reusing speculative result for {tool}.")
}
