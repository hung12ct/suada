//! Text the loop writes for the model or the consumer. Kept word for word
//! with the Go reference, whose wording is tuned for model behavior.

use std::fmt::{Display, Write as _};
use std::time::Duration;

use suada_tools::Degradation;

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

/// Merged into the request's first system message when the agent has two
/// or more tools, so the model can chain calls within one turn. Never
/// stored.
pub(crate) const TOOL_CHAINING_HINT: &str = "When one tool's output is needed as an argument to another tool in the same turn, embed a reference of the form <output_of:<tool_call_id>.<field>> directly in the dependent tool's arguments instead of waiting for a second round-trip. The system runs dependencies first, substitutes the JSON value in place, and then runs the dependent call. Example: [{\"id\":\"t1\",\"name\":\"fetch_user\",\"args\":{\"id\":1}},{\"id\":\"t2\",\"name\":\"fetch_orders\",\"args\":{\"user_id\":<output_of:t1.user_id>}}]. Use the exact tool_call_id you assigned (e.g. \"t1\"). Omit the field suffix (<output_of:t1>) to inject the full output object. If a call has no dependencies, emit it normally — calls in the same wave still run in parallel.";

/// A system prompt holding this already explains chaining.
pub(crate) const CHAINING_MARKER: &str = "<output_of:";

/// Thought when a turn's calls cannot be ordered by their references.
pub(crate) fn schedule_failed(error: impl Display) -> String {
    format!("Tool scheduler: {error} — running all calls in one wave.")
}

/// Thought when a call's references cannot be resolved.
pub(crate) fn substitution_failed_notice(tool: &str, error: impl Display) -> String {
    format!("Tool scheduler: substitution for {tool:?} failed: {error} — skipping execution.")
}

/// The result of a call whose references cannot be resolved: a JSON
/// object, encoded as Go encodes it (`<`, `>` and `&` escaped).
pub(crate) fn substitution_failed(tool: &str, error: impl Display) -> String {
    let message = format!(
        "tool scheduler: failed to resolve <output_of:...> reference for {tool:?}: {error}. Verify the referenced tool call ID exists and completed without error before re-issuing."
    );
    let body = serde_json::json!({ "error": message }).to_string();
    let mut out = String::with_capacity(body.len() + 16);
    for c in body.chars() {
        match c {
            '<' => out.push_str(r"\u003c"),
            '>' => out.push_str(r"\u003e"),
            '&' => out.push_str(r"\u0026"),
            c => out.push(c),
        }
    }
    out
}

/// Appended to the result of a call that half-succeeded.
pub(crate) fn degradation_note(degradation: &Degradation) -> String {
    let reason = if degradation.reason.is_empty() {
        "the tool reported that part of its work did not complete"
    } else {
        &degradation.reason
    };
    let mut note = format!("\n\n[System: partial success] {reason}");
    if !degradation.artifacts.is_empty() {
        note.push_str("\nLanded and must NOT be retried or discarded: ");
        note.push_str(&degradation.artifacts.join(", "));
    }
    if !degradation.unreliable.is_empty() {
        note.push_str("\nNow unreliable — treat as suspect and repair before relying on it: ");
        note.push_str(&degradation.unreliable.join(", "));
    }
    note
}

/// Thought before a retried model call.
pub(crate) fn retrying(error: &str, delay: Duration, attempt: u32, max: u32) -> String {
    format!(
        "LLM error ({error}). Retrying in {} (attempt {attempt}/{max})...",
        go_duration(delay)
    )
}

/// `delay` as Go's `time.Duration` prints it: `1.5ms`, `2s`, `1m30s`.
fn go_duration(delay: Duration) -> String {
    let nanos = delay.as_nanos();
    if nanos == 0 {
        return "0s".to_owned();
    }
    if nanos < 1_000 {
        return format!("{nanos}ns");
    }
    if nanos < 1_000_000 {
        return decimal(nanos, 1_000, "µs");
    }
    if nanos < 1_000_000_000 {
        return decimal(nanos, 1_000_000, "ms");
    }
    let secs = delay.as_secs();
    let (hours, minutes) = (secs / 3600, secs / 60 % 60);
    let seconds = decimal(
        u128::from(secs % 60) * 1_000_000_000 + u128::from(delay.subsec_nanos()),
        1_000_000_000,
        "s",
    );
    let mut out = String::new();
    // Writing to a `String` cannot fail.
    if hours > 0 {
        let _ = write!(out, "{hours}h{minutes}m");
    } else if minutes > 0 {
        let _ = write!(out, "{minutes}m");
    }
    out.push_str(&seconds);
    out
}

/// `value / unit` (a power of ten) with its fraction, trailing zeros
/// dropped.
fn decimal(value: u128, unit: u128, suffix: &str) -> String {
    let (whole, frac) = (value / unit, value % unit);
    if frac == 0 {
        return format!("{whole}{suffix}");
    }
    let width = unit.ilog10() as usize;
    let digits = format!("{frac:0width$}");
    format!("{whole}.{}{suffix}", digits.trim_end_matches('0'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_print_as_go_prints_them() {
        let cases = [
            (Duration::ZERO, "0s"),
            (Duration::from_nanos(5), "5ns"),
            (Duration::from_nanos(1_500), "1.5µs"),
            (Duration::from_micros(1500), "1.5ms"),
            (Duration::from_millis(1), "1ms"),
            (Duration::from_millis(500), "500ms"),
            (Duration::from_millis(1500), "1.5s"),
            (Duration::from_secs(30), "30s"),
            (Duration::from_secs(60), "1m0s"),
            (Duration::from_secs(3725), "1h2m5s"),
        ];
        for (d, want) in cases {
            assert_eq!(go_duration(d), want, "{d:?}");
        }
    }

    #[test]
    fn substitution_failures_are_json_escaped_like_go() {
        let text = substitution_failed("f", "boom");
        assert_eq!(
            text,
            r#"{"error":"tool scheduler: failed to resolve \u003coutput_of:...\u003e reference for \"f\": boom. Verify the referenced tool call ID exists and completed without error before re-issuing."}"#
        );
    }

    #[test]
    fn a_degradation_note_lists_what_landed_and_what_is_suspect() {
        let mut d = Degradation::new("");
        assert_eq!(
            degradation_note(&d),
            "\n\n[System: partial success] the tool reported that part of its work did not complete"
        );
        d.artifacts = vec!["a".into(), "b".into()];
        assert!(degradation_note(&d).ends_with("discarded: a, b"));
    }
}
