//! The `tracing` spans of the agent: one per run, per model call (each
//! attempt), per tool call and per memory consolidation. Without a
//! subscriber (or with the level filtered out) a span is disabled: its
//! fields are never evaluated, recording into it does nothing, and nothing
//! is allocated (P5). OpenTelemetry names come later; these are the stable
//! baseline.

use suada_core::TokenUsage;
use suada_core::event::ErrorEvent;
use suada_tools::{ToolError, ToolOutput};
use tracing::Span;
use tracing::field::Empty;

use crate::error::AgentError;
use crate::hooks::RunKind;

/// The span of one run on `session_key`.
pub(crate) fn run(session_key: &str, kind: RunKind) -> Span {
    tracing::info_span!(
        "agent.run",
        session_key,
        kind = kind_name(kind),
        last_iteration = Empty,
        outcome = Empty,
        error = Empty,
    )
}

/// Records how a run ended, and its last iteration (from 0, as the model
/// call spans count).
pub(crate) fn end_run(span: &Span, last_iteration: u32, result: &Result<(), AgentError>) {
    if span.is_disabled() {
        return;
    }
    span.record("last_iteration", last_iteration);
    match result {
        Ok(()) => span.record("outcome", "done"),
        // A pause the host asked for, not a failure to alert on.
        Err(AgentError::ApprovalPending { .. }) => span.record("outcome", "approval_pending"),
        Err(err) => {
            span.record("outcome", "error");
            span.record("error", ErrorEvent::message_for(err).as_str())
        }
    };
}

/// The span of one model-call attempt.
pub(crate) fn llm_call(
    parent: &Span,
    iteration: u32,
    attempt: u32,
    source: Option<&str>,
    model: Option<&str>,
) -> Span {
    tracing::info_span!(
        parent: parent,
        "agent.llm_call",
        iteration,
        attempt,
        source,
        model,
        input_tokens = Empty,
        output_tokens = Empty,
        cache_read_tokens = Empty,
        outcome = Empty,
        error = Empty,
    )
}

/// The span of a structured-output call, made outside a run's loop: a
/// child of whatever span the caller is in. `attempt` counts the replies
/// asked for again, from 0.
pub(crate) fn structured_call(attempt: u32) -> Span {
    tracing::info_span!(
        "agent.llm_call",
        attempt,
        input_tokens = Empty,
        output_tokens = Empty,
        cache_read_tokens = Empty,
        outcome = Empty,
        error = Empty,
    )
}

/// Records what a model call billed and how it ended; `error` is called
/// only when the span is recorded.
pub(crate) fn end_llm_call(span: &Span, usage: TokenUsage, error: Option<impl FnOnce() -> String>) {
    if span.is_disabled() {
        return;
    }
    span.record("input_tokens", usage.prompt_tokens);
    span.record("output_tokens", usage.completion_tokens);
    span.record("cache_read_tokens", usage.cache_read_tokens);
    match error {
        None => {
            span.record("outcome", "ok");
        }
        Some(error) => fail(span, error),
    }
}

/// Records that a span's work failed, and why.
pub(crate) fn fail(span: &Span, error: impl FnOnce() -> String) {
    if span.is_disabled() {
        return;
    }
    span.record("outcome", "error");
    span.record("error", error().as_str());
}

/// The span of a consolidation the host asked for: a child of whatever
/// span the caller is in.
pub(crate) fn consolidation(scope: &str) -> Span {
    tracing::info_span!(
        "agent.consolidation",
        scope,
        before = Empty,
        after = Empty,
        outcome = Empty,
        error = Empty,
    )
}

/// The span of a consolidation started after `run`. It outlives the run,
/// so it is a root that follows from it, not its child.
pub(crate) fn background_consolidation(run: &Span, session_key: &str, scope: &str) -> Span {
    let span = tracing::info_span!(
        parent: None,
        "agent.consolidation",
        session_key,
        scope,
        before = Empty,
        after = Empty,
        outcome = Empty,
        error = Empty,
    );
    span.follows_from(run);
    span
}

/// Records how a consolidation that did not fail ended (`ok`, or `skipped`
/// when the transcript was too short), and the scope's note counts.
pub(crate) fn end_consolidation(span: &Span, outcome: &'static str, before: usize, after: usize) {
    span.record("before", before);
    span.record("after", after);
    span.record("outcome", outcome);
}

/// The span of one tool call; `speculative` when it started while the
/// model was still streaming.
pub(crate) fn tool_call(parent: &Span, tool: &str, call_id: &str, speculative: bool) -> Span {
    tracing::info_span!(
        parent: parent,
        "agent.tool_call",
        tool,
        call_id,
        speculative,
        outcome = Empty,
        error = Empty,
    )
}

/// Records how a tool call ended: `ok`, `degraded` or `error`.
pub(crate) fn end_tool_call(span: &Span, outcome: &Result<ToolOutput, ToolError>) {
    if span.is_disabled() {
        return;
    }
    match outcome {
        Ok(out) if out.degraded.is_some() => span.record("outcome", "degraded"),
        Ok(_) => span.record("outcome", "ok"),
        Err(err) => {
            span.record("outcome", "error");
            span.record("error", err.message())
        }
    };
}

const fn kind_name(kind: RunKind) -> &'static str {
    match kind {
        RunKind::Input => "input",
        RunKind::Resume => "resume",
        RunKind::Continue => "continue",
        RunKind::Regenerate => "regenerate",
    }
}
