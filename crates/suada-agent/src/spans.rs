//! The `tracing` spans of a run: one per run, per model-call attempt and
//! per tool call, each a child of its run. Without a subscriber (or with
//! the level filtered out) a span is disabled: its fields are never
//! evaluated, recording into it does nothing, and nothing is allocated
//! (P5). OpenTelemetry names come later; these are the stable baseline.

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

/// Records what a model call billed and how it ended.
pub(crate) fn end_llm_call(span: &Span, usage: TokenUsage, error: Option<&suada_core::LlmError>) {
    if span.is_disabled() {
        return;
    }
    span.record("input_tokens", usage.prompt_tokens);
    span.record("output_tokens", usage.completion_tokens);
    span.record("cache_read_tokens", usage.cache_read_tokens);
    match error {
        None => span.record("outcome", "ok"),
        Some(err) => {
            span.record("outcome", "error");
            span.record("error", ErrorEvent::message_for(err).as_str())
        }
    };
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
