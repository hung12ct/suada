//! The `tracing` spans of the agent: one per run, per model call (each
//! attempt), per tool call started, per approval prompt and per memory
//! consolidation. Without a subscriber (or with the level filtered out) a
//! span is disabled: its fields are never evaluated, recording into it
//! does nothing, and nothing is allocated (P5).
//!
//! Fields carry the OpenTelemetry `GenAI` names, and `otel.*` the ones the
//! `tracing-opentelemetry` layer turns into a span's name, kind and
//! status, so that layer alone exports conforming traces. What the
//! convention has no name for is under `suada.`.

use std::borrow::Cow;
use std::ops::Deref;

use suada_core::event::ErrorEvent;
use suada_core::{GenerateRequest, IncompleteKind, LlmError, LlmProvider, TokenUsage, ToolCall};
use suada_tools::{ToolError, ToolErrorKind, ToolOutput};
use tracing::Span;
use tracing::field::{Empty, display};

use crate::approval::Decision;
use crate::content::ContentCapture;
use crate::cost::{ModelPricing, Spend};
use crate::error::AgentError;
use crate::hooks::RunKind;

/// `error.type` for a failure of no known class, as the convention spells
/// it.
const OTHER: &str = "_OTHER";

/// Whose work a span is: what the spans of a run have in common.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Actor<'a> {
    /// The session the user is on.
    pub(crate) session: &'a str,
    /// The agent's name, or the worker's.
    pub(crate) agent: Option<&'a str>,
}

/// The span of work under way, which says `cancelled` if it is dropped
/// before the work ends: a run cut off, a speculation thrown away.
pub(crate) struct OpenSpan {
    span: Span,
    ended: bool,
}

impl OpenSpan {
    pub(crate) const fn new(span: Span) -> Self {
        Self { span, ended: false }
    }

    /// The work ended, and its outcome is recorded.
    fn end(mut self) {
        self.ended = true;
    }
}

impl Deref for OpenSpan {
    type Target = Span;

    fn deref(&self) -> &Span {
        &self.span
    }
}

impl Drop for OpenSpan {
    fn drop(&mut self) {
        if !self.ended {
            self.span.record("suada.outcome", "cancelled");
        }
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RunEnd<'a> {
    Done,
    Failed(&'a AgentError),
    /// Dropped midway.
    Cancelled,
}

/// The span of one run; `root` when no other agent asked for it.
pub(crate) fn run(actor: Actor<'_>, root: bool, kind: RunKind) -> Span {
    let span = tracing::info_span!(
        "agent.run",
        otel.name = Empty,
        gen_ai.operation.name = "invoke_agent",
        gen_ai.agent.name = actor.agent,
        gen_ai.agent.invocation.root = root.then_some(true),
        gen_ai.conversation.id = actor.session,
        gen_ai.usage.input_tokens = Empty,
        gen_ai.usage.output_tokens = Empty,
        suada.cost_usd = Empty,
        suada.run.kind = kind_name(kind),
        suada.run.last_iteration = Empty,
        suada.outcome = Empty,
        error.type = Empty,
        otel.status_description = Empty,
    );
    name(&span, "invoke_agent", actor.agent);
    span
}

/// Names a span as the convention does: the operation, then its target.
fn name(span: &Span, operation: &str, target: Option<&str>) {
    match target {
        Some(target) => span.record("otel.name", display(format_args!("{operation} {target}"))),
        None => span.record("otel.name", operation),
    };
}

/// Records how a run ended, what its own calls used, and the iteration of
/// its last model call (`None` when it made none).
pub(crate) fn end_run(span: &Span, last_iteration: Option<u32>, spent: &Spend, end: RunEnd<'_>) {
    if span.is_disabled() {
        return;
    }
    if let Some(iteration) = last_iteration {
        span.record("suada.run.last_iteration", int(iteration));
    }
    record_tokens(span, "gen_ai.usage.input_tokens", spent.usage.prompt_tokens);
    record_tokens(
        span,
        "gen_ai.usage.output_tokens",
        spent.usage.completion_tokens,
    );
    if spent.usd > 0.0 {
        span.record("suada.cost_usd", spent.usd);
    }
    let outcome = match end {
        RunEnd::Done => "done",
        RunEnd::Cancelled => "cancelled",
        RunEnd::Failed(err) => {
            // A pause the host asked for is not a failure to alert on.
            if !matches!(err, AgentError::ApprovalPending { .. }) {
                span.record("error.type", &*error_type(err));
                span.record("otel.status_description", describe(err).as_str());
            }
            run_outcome(err)
        }
    };
    span.record("suada.outcome", outcome);
}

/// A count as the signed integer OpenTelemetry has: the layer would export
/// an unsigned one as text.
fn int(count: impl TryInto<i64>) -> i64 {
    count.try_into().unwrap_or(i64::MAX)
}

/// Records a token count, unless it was not reported (zero, see
/// [`TokenUsage`]).
fn record_tokens(span: &Span, field: &'static str, tokens: u64) {
    if tokens > 0 {
        span.record(field, int(tokens));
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

/// The class of `error`, for `error.type`: the failed model call's, or
/// how the run ended.
fn error_type(error: &AgentError) -> Cow<'static, str> {
    match error {
        AgentError::Llm(err) => llm_error_type(err),
        AgentError::Decode { .. } => "decode".into(),
        AgentError::EmptyReply { .. } => "empty_reply".into(),
        AgentError::LoadHistory(_) | AgentError::SaveHistory(_) => "session_store".into(),
        AgentError::Memory(_) => "memory_store".into(),
        _ => match run_outcome(error) {
            "error" => OTHER.into(),
            outcome => outcome.into(),
        },
    }
}

/// The class of a model call's error: the HTTP status, or its kind.
fn llm_error_type(error: &LlmError) -> Cow<'static, str> {
    match error {
        LlmError::Status { status, .. } => status.to_string().into(),
        LlmError::Auth { .. } => "auth".into(),
        LlmError::Incomplete { kind, .. } => match kind {
            IncompleteKind::Truncated => "truncated",
            IncompleteKind::ContextWindow => "context_window",
            IncompleteKind::Blocked => "blocked",
            _ => "incomplete",
        }
        .into(),
        LlmError::UnrenderablePart { .. } => "unrenderable_part".into(),
        LlmError::InvalidRequest { .. } => "invalid_request".into(),
        LlmError::Protocol { .. } => "protocol".into(),
        LlmError::Transport { .. } => "transport".into(),
        _ => OTHER.into(),
    }
}

/// Why a span's work failed: the class it is counted under, and the text.
pub(crate) struct Failure {
    kind: Cow<'static, str>,
    text: String,
}

impl Failure {
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn new(kind: &'static str, text: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            text: text.into(),
        }
    }

    pub(crate) fn of_run(error: &AgentError) -> Self {
        Self {
            kind: error_type(error),
            text: describe(error),
        }
    }

    pub(crate) fn of_call(error: &LlmError) -> Self {
        Self {
            kind: llm_error_type(error),
            text: ErrorEvent::message_for(error),
        }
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

/// One model-call attempt about to be made.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ModelCall<'a> {
    pub(crate) actor: Option<Actor<'a>>,
    pub(crate) iteration: Option<u32>,
    pub(crate) attempt: u32,
    /// What the call is for, when it is not the run's own step.
    pub(crate) source: Option<&'a str>,
    /// The model the host prices, for a provider that does not say.
    pub(crate) model: Option<&'a str>,
    pub(crate) pricing: Option<&'a ModelPricing>,
    pub(crate) capture: Option<ContentCapture>,
}

impl ModelCall<'_> {
    /// Its span, under `parent`, for `request` going to `llm`.
    pub(crate) fn open(
        &self,
        parent: &Span,
        llm: &dyn LlmProvider,
        request: &GenerateRequest<'_>,
    ) -> OpenSpan {
        let span = tracing::info_span!(
            parent: parent,
            "agent.llm_call",
            otel.name = Empty,
            otel.kind = "client",
            gen_ai.operation.name = "chat",
            gen_ai.provider.name = Empty,
            gen_ai.request.model = Empty,
            gen_ai.request.stream = true,
            gen_ai.request.max_tokens = request.max_tokens.map(|max| int(max.get())),
            gen_ai.output.type = request.structured_output.map(|_| "json"),
            gen_ai.conversation.id = self.actor.map(|a| a.session),
            gen_ai.agent.name = self.actor.and_then(|a| a.agent),
            gen_ai.system_instructions = Empty,
            gen_ai.input.messages = Empty,
            gen_ai.output.messages = Empty,
            gen_ai.usage.input_tokens = Empty,
            gen_ai.usage.output_tokens = Empty,
            gen_ai.usage.cache_read.input_tokens = Empty,
            gen_ai.usage.cache_write.input_tokens = Empty,
            suada.iteration = self.iteration.map(int),
            suada.attempt = int(self.attempt),
            suada.source = self.source,
            suada.cost_usd = Empty,
            suada.outcome = Empty,
            error.type = Empty,
            otel.status_description = Empty,
        );
        if span.is_disabled() {
            return OpenSpan::new(span);
        }
        let target = llm.target(request);
        let model = target.map(|t| t.model).or(self.model);
        name(&span, "chat", model);
        if let Some(model) = model {
            span.record("gen_ai.request.model", model);
        }
        if let Some(target) = target {
            span.record("gen_ai.provider.name", target.provider);
        }
        if let Some(capture) = self.capture {
            capture.request(&span, request.messages);
        }
        OpenSpan::new(span)
    }

    /// Records the reply on `span`, if content is captured.
    pub(crate) fn reply(&self, span: &Span, content: &str, calls: &[ToolCall], failed: bool) {
        if let Some(capture) = self.capture
            && !span.is_disabled()
        {
            capture.reply(span, content, calls, failed);
        }
    }

    /// Records what the call used, its dollars (billed, or estimated) and
    /// how it ended; `error` is called only when the span is recorded.
    pub(crate) fn end(
        &self,
        span: OpenSpan,
        usage: TokenUsage,
        error: Option<impl FnOnce() -> Failure>,
    ) {
        if span.is_disabled() {
            return;
        }
        for (field, tokens) in [
            ("gen_ai.usage.input_tokens", usage.prompt_tokens),
            ("gen_ai.usage.output_tokens", usage.completion_tokens),
            (
                "gen_ai.usage.cache_read.input_tokens",
                usage.cache_read_tokens,
            ),
            (
                "gen_ai.usage.cache_write.input_tokens",
                usage.cache_write_tokens,
            ),
        ] {
            record_tokens(&span, field, tokens);
        }
        let usd = Spend::of_call(usage, self.pricing).usd;
        if usd > 0.0 {
            span.record("suada.cost_usd", usd);
        }
        match error {
            None => {
                span.record("suada.outcome", "ok");
            }
            Some(error) => fail(&span, error),
        }
        span.end();
    }
}

/// Records that a span's work failed, and why.
pub(crate) fn fail(span: &Span, error: impl FnOnce() -> Failure) {
    if span.is_disabled() {
        return;
    }
    let Failure { kind, text } = error();
    span.record("error.type", &*kind);
    span.record("otel.status_description", text.as_str());
    span.record("suada.outcome", "error");
}

/// The span of a consolidation the host asked for: a child of whatever
/// span the caller is in.
pub(crate) fn consolidation(scope: &str) -> Span {
    tracing::info_span!(
        "agent.consolidation",
        suada.memory.scope = scope,
        suada.memory.notes_before = Empty,
        suada.memory.notes_after = Empty,
        suada.outcome = Empty,
        error.type = Empty,
        otel.status_description = Empty,
    )
}

/// The span of a consolidation started after `run`. It outlives the run,
/// so it is a root that follows from it, not its child.
pub(crate) fn background_consolidation(run: &Span, session_key: &str, scope: &str) -> Span {
    let span = tracing::info_span!(
        parent: None,
        "agent.consolidation",
        gen_ai.conversation.id = session_key,
        suada.memory.scope = scope,
        suada.memory.notes_before = Empty,
        suada.memory.notes_after = Empty,
        suada.outcome = Empty,
        error.type = Empty,
        otel.status_description = Empty,
    );
    span.follows_from(run);
    span
}

/// The span of a behavior-profile summary started after `run`: a root
/// that follows from it, as a consolidation's.
pub(crate) fn background_profile(run: &Span, session_key: &str) -> Span {
    let span =
        tracing::info_span!(parent: None, "agent.profile", gen_ai.conversation.id = session_key);
    span.follows_from(run);
    span
}

/// The span of a background task, started from the current one: a root
/// that follows from it.
pub(crate) fn async_task(session_key: &str, worker: &str, task_id: &str) -> Span {
    let span = tracing::info_span!(
        parent: None,
        "agent.async_task",
        gen_ai.conversation.id = session_key,
        suada.worker = worker,
        suada.task.id = task_id,
        suada.outcome = Empty,
    );
    span.follows_from(Span::current());
    span
}

/// Records how the background task of the current span ended.
pub(crate) fn end_async_task(outcome: &'static str) {
    Span::current().record("suada.outcome", outcome);
}

/// Records how many notes a consolidation's scope held before it.
pub(crate) fn notes_before(span: &Span, before: usize) {
    span.record("suada.memory.notes_before", int(before));
}

/// Records how a consolidation that did not fail ended (`ok`, or `skipped`
/// when the transcript was too short), and how many notes it left.
pub(crate) fn end_consolidation(span: &Span, outcome: &'static str, after: usize) {
    span.record("suada.memory.notes_after", int(after));
    span.record("suada.outcome", outcome);
}

/// The span of one started tool call; `speculative` when it started while
/// the model was still streaming.
pub(crate) fn tool_call(
    parent: &Span,
    actor: Actor<'_>,
    iteration: u32,
    call: &ToolCall,
    speculative: bool,
) -> Span {
    let span = tracing::info_span!(
        parent: parent,
        "agent.tool_call",
        otel.name = Empty,
        gen_ai.operation.name = "execute_tool",
        gen_ai.tool.name = call.name,
        gen_ai.tool.type = "function",
        gen_ai.tool.call.id = call.id,
        gen_ai.tool.call.arguments = Empty,
        gen_ai.tool.call.result = Empty,
        gen_ai.conversation.id = actor.session,
        gen_ai.agent.name = actor.agent,
        suada.iteration = int(iteration),
        suada.tool.speculative = speculative,
        suada.outcome = Empty,
        error.type = Empty,
        otel.status_description = Empty,
    );
    name(&span, "execute_tool", Some(&call.name));
    span
}

/// The span of one open approval prompt: the time a person takes, kept
/// apart from the model's and the tools'.
pub(crate) fn approval(
    parent: &Span,
    actor: Actor<'_>,
    iteration: u32,
    tool: &str,
    call_id: &str,
) -> OpenSpan {
    OpenSpan::new(tracing::info_span!(
        parent: parent,
        "agent.approval",
        gen_ai.tool.name = tool,
        gen_ai.tool.call.id = call_id,
        gen_ai.conversation.id = actor.session,
        gen_ai.agent.name = actor.agent,
        suada.iteration = int(iteration),
        suada.outcome = Empty,
    ))
}

/// Records the answer to a prompt; `None` when it timed out.
pub(crate) fn end_approval(span: OpenSpan, decision: Option<&Decision>) {
    span.record(
        "suada.outcome",
        match decision {
            Some(Decision::Approve) => "approved",
            Some(Decision::Deny) => "denied",
            Some(Decision::Answer(_)) => "answered",
            None => "timed_out",
        },
    );
    span.end();
}

/// Records how a tool call ended: `ok`, `degraded` or `error`.
pub(crate) fn end_tool_call(
    span: OpenSpan,
    outcome: &Result<ToolOutput, ToolError>,
    capture: Option<ContentCapture>,
) {
    if span.is_disabled() {
        return;
    }
    if let Some(capture) = capture {
        capture.result(&span, outcome);
    }
    match outcome {
        Ok(out) if out.degraded.is_some() => {
            span.record("suada.outcome", "degraded");
        }
        Ok(_) => {
            span.record("suada.outcome", "ok");
        }
        Err(err) => fail(&span, || {
            Failure::new(tool_error_type(err.kind()), err.message())
        }),
    }
    span.end();
}

const fn tool_error_type(kind: ToolErrorKind) -> &'static str {
    match kind {
        ToolErrorKind::User => "user",
        ToolErrorKind::Transient => "transient",
        ToolErrorKind::Permanent => "permanent",
        ToolErrorKind::Timeout => "timeout",
        ToolErrorKind::Cancelled => "cancelled",
        _ => OTHER,
    }
}

const fn kind_name(kind: RunKind) -> &'static str {
    match kind {
        RunKind::Input => "input",
        RunKind::Resume => "resume",
        RunKind::Continue => "continue",
        RunKind::Regenerate => "regenerate",
    }
}
