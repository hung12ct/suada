//! The `tracing` spans of the agent: one per run, per model call (each
//! attempt), per tool call started, per approval prompt and per memory
//! consolidation. Without a subscriber (or with the level filtered out) a
//! span is disabled: its fields are never evaluated, recording into it
//! does nothing, and nothing is allocated (P5). The names and outcome
//! values are a stable baseline; OpenTelemetry's come later.

use suada_core::TokenUsage;
use suada_core::event::ErrorEvent;
use suada_tools::{ToolError, ToolOutput};
use tracing::Span;
use tracing::field::Empty;

use crate::approval::Decision;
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

/// Records how a run ended, and the iteration of its last model call
/// (`None` when it made none).
pub(crate) fn end_run(span: &Span, last_iteration: Option<u32>, error: Option<&AgentError>) {
    if span.is_disabled() {
        return;
    }
    if let Some(iteration) = last_iteration {
        span.record("last_iteration", iteration);
    }
    span.record("outcome", error.map_or("done", run_outcome));
    match error {
        // A pause the host asked for, not a failure to alert on.
        None | Some(AgentError::ApprovalPending { .. }) => {}
        Some(err) => {
            span.record("error", describe(err).as_str());
        }
    }
}

/// The closed set of ways a run fails, so a dashboard groups by value and
/// not by message.
const fn run_outcome(error: &AgentError) -> &'static str {
    match error {
        AgentError::ApprovalPending { .. } => "approval_pending",
        AgentError::MaxIterations { .. } => "max_iterations",
        AgentError::ToolCallsExhausted { .. } => "tool_call_cap",
        AgentError::LoopDetected { .. } => "loop_detected",
        AgentError::BudgetExhausted { .. } => "budget_exhausted",
        AgentError::HookRejected(_) => "hook_rejected",
        AgentError::Llm(_) => "llm_error",
        _ => "error",
    }
}

/// The text of `error` for traces and logs: its whole chain, except that a
/// reply that does not decode is placed, not quoted (`serde_json` repeats
/// the offending value, which is what the model wrote about the user).
pub(crate) fn describe(error: &AgentError) -> String {
    match error {
        AgentError::Decode { source, .. } => format!(
            "{error}: {:?} error at line {} column {}",
            source.classify(),
            source.line(),
            source.column()
        ),
        _ => ErrorEvent::message_for(error),
    }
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
        cache_write_tokens = Empty,
        cost_usd = Empty,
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
        cache_write_tokens = Empty,
        cost_usd = Empty,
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
    // Zero means "not reported" (see `TokenUsage`): left out, not a 0.
    for (field, tokens) in [
        ("input_tokens", usage.prompt_tokens),
        ("output_tokens", usage.completion_tokens),
        ("cache_read_tokens", usage.cache_read_tokens),
        ("cache_write_tokens", usage.cache_write_tokens),
    ] {
        if tokens > 0 {
            span.record(field, tokens);
        }
    }
    if usage.cost_usd > 0.0 {
        span.record("cost_usd", usage.cost_usd);
    }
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

/// The span of a behavior-profile summary started after `run`: a root
/// that follows from it, as a consolidation's.
pub(crate) fn background_profile(run: &Span, session_key: &str) -> Span {
    let span = tracing::info_span!(parent: None, "agent.profile", session_key);
    span.follows_from(run);
    span
}

/// The span of a background task, started from the current one: a root
/// that follows from it.
pub(crate) fn async_task(session_key: &str, worker: &str, task_id: &str) -> Span {
    let span = tracing::info_span!(
        parent: None,
        "agent.async_task",
        session_key,
        worker,
        task_id,
        outcome = Empty,
    );
    span.follows_from(Span::current());
    span
}

/// Records how the background task of the current span ended.
pub(crate) fn end_async_task(outcome: &'static str) {
    Span::current().record("outcome", outcome);
}

/// Records how many notes a consolidation's scope held before it.
pub(crate) fn notes_before(span: &Span, before: usize) {
    span.record("before", before);
}

/// Records how a consolidation that did not fail ended (`ok`, or `skipped`
/// when the transcript was too short), and how many notes it left.
pub(crate) fn end_consolidation(span: &Span, outcome: &'static str, after: usize) {
    span.record("after", after);
    span.record("outcome", outcome);
}

/// The span of one started tool call; `speculative` when it started while
/// the model was still streaming.
pub(crate) fn tool_call(
    parent: &Span,
    iteration: u32,
    tool: &str,
    call_id: &str,
    speculative: bool,
) -> Span {
    tracing::info_span!(
        parent: parent,
        "agent.tool_call",
        iteration,
        tool,
        call_id,
        speculative,
        outcome = Empty,
        error = Empty,
    )
}

/// The span of one open approval prompt: the time a person takes, kept
/// apart from the model's and the tools'.
pub(crate) fn approval(parent: &Span, iteration: u32, tool: &str, call_id: &str) -> Span {
    tracing::info_span!(
        parent: parent,
        "agent.approval",
        iteration,
        tool,
        call_id,
        outcome = Empty,
    )
}

/// Records the answer to a prompt; `None` when it timed out.
pub(crate) fn end_approval(span: &Span, decision: Option<Decision>) {
    span.record(
        "outcome",
        match decision {
            Some(Decision::Approve) => "approved",
            Some(Decision::Deny) => "denied",
            None => "timed_out",
        },
    );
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
