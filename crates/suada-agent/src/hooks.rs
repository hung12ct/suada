//! Hooks: code a host runs at fixed points of every run. Gates
//! ([`RunHook`], [`LlmCallHook`]) may stop the run; observers
//! ([`EventHook`], [`RetryHook`]) only watch; [`ToolResultHook`] may
//! rewrite what a tool returned.
//!
//! Each is a small trait with an impl for closures, so a hook is usually
//! one line on the [`AgentBuilder`](crate::AgentBuilder). A builder method
//! may be called more than once: hooks of one kind run in the order they
//! were added. An agent without hooks pays nothing for them.

use std::error::Error as StdError;
use std::fmt;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use suada_core::event::Event;
use suada_core::{BoxFuture, LlmError, Message};
use suada_tools::{ToolError, ToolOutput};

/// Why a hook stopped a run; the run ends with
/// [`AgentError::HookRejected`](crate::AgentError::HookRejected) carrying
/// it as its source.
#[derive(Debug)]
pub struct HookError(Box<dyn StdError + Send + Sync>);

impl HookError {
    /// A rejection caused by `source`.
    pub fn new(source: impl Into<Box<dyn StdError + Send + Sync>>) -> Self {
        Self(source.into())
    }

    /// A rejection with only a message.
    pub fn msg(message: impl fmt::Display) -> Self {
        Self(message.to_string().into())
    }

    /// The error the hook rejected with.
    pub fn get_ref(&self) -> &(dyn StdError + Send + Sync + 'static) {
        &*self.0
    }

    /// The error the hook rejected with, if it is an `E`: route on a
    /// typed rejection (a quota with its retry time) instead of its text.
    pub fn downcast_ref<E: StdError + 'static>(&self) -> Option<&E> {
        self.0.downcast_ref()
    }

    /// The error the hook rejected with, owned.
    pub fn into_inner(self) -> Box<dyn StdError + Send + Sync> {
        self.0
    }
}

impl fmt::Display for HookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl StdError for HookError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.0.source()
    }
}

/// How a run starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RunKind {
    /// [`Agent::run`](crate::Agent::run) or
    /// [`Agent::answer`](crate::Agent::answer), with a new message.
    Input,
    /// [`Agent::resume`](crate::Agent::resume).
    Resume,
    /// [`Agent::continue_run`](crate::Agent::continue_run).
    Continue,
    /// [`Agent::regenerate`](crate::Agent::regenerate).
    Regenerate,
}

/// A run about to start, as a [`RunHook`] sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RunStart<'a> {
    /// The session the run is on.
    pub session_key: &'a str,
    /// How it starts.
    pub kind: RunKind,
    /// The message it answers: the new input, or for a regenerate the user
    /// message it answers again. `None` for a resume or a continue.
    pub input: Option<&'a Message>,
}

/// Decides whether a run may start: authentication, quotas, input
/// policy. Set with [`AgentBuilder::before_run`](crate::AgentBuilder::before_run).
///
/// It runs once per run, while the run holds its session: before anything
/// is loaded or stored, except that a regenerate first reads the history
/// to find the message it answers. An `Err` ends the run with
/// [`AgentError::HookRejected`](crate::AgentError::HookRejected) and
/// nothing stored (a regenerate keeps the answer it would have replaced).
///
/// Implemented for closures returning a future. The future may not borrow
/// the [`RunStart`]: copy out what it needs first.
///
/// ```
/// use suada_agent::{HookError, RunStart};
///
/// let hook = |run: RunStart<'_>| {
///     let allowed = run.session_key.starts_with("user:");
///     async move {
///         if allowed { Ok(()) } else { Err(HookError::msg("not signed in")) }
///     }
/// };
/// # let _: &dyn suada_agent::RunHook = &hook;
/// ```
pub trait RunHook: Send + Sync {
    /// `Ok` lets the run start.
    fn before_run<'a>(&'a self, run: RunStart<'a>) -> BoxFuture<'a, Result<(), HookError>>;
}

impl<F, Fut> RunHook for F
where
    F: Fn(RunStart<'_>) -> Fut + Send + Sync,
    Fut: Future<Output = Result<(), HookError>> + Send + 'static,
{
    fn before_run<'a>(&'a self, run: RunStart<'a>) -> BoxFuture<'a, Result<(), HookError>> {
        Box::pin(self(run))
    }
}

impl<T: RunHook + ?Sized> RunHook for Arc<T> {
    fn before_run<'a>(&'a self, run: RunStart<'a>) -> BoxFuture<'a, Result<(), HookError>> {
        (**self).before_run(run)
    }
}

/// A model call about to be made, as an [`LlmCallHook`] sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LlmCall<'a> {
    /// The session the run is on.
    pub session_key: &'a str,
    /// The run's iteration, from 0.
    pub iteration: u32,
    /// The attempt: 0 for the call, 1 and up for its retries.
    pub attempt: u32,
    /// The request's estimated size in tokens (four bytes of text a token,
    /// 1600 an image; tool definitions not counted).
    pub estimated_tokens: u64,
    /// `None` for the run's own calls; the event source for others (a
    /// self-critique round's `reflect:<round>`).
    pub source: Option<&'a str>,
}

/// Decides whether a model call may go out: rate limits, spend policy.
/// Set with [`AgentBuilder::before_llm`](crate::AgentBuilder::before_llm).
///
/// It runs before each attempt the run makes at the agent's model (each
/// iteration, each retry, each self-critique round), after the request is
/// derived and before anything of the call is streamed; the compactor's
/// and consolidator's calls do not pass it. An `Err` ends the run with
/// [`AgentError::HookRejected`](crate::AgentError::HookRejected); it is
/// never retried. Before a self-critique round, where the answer is
/// already stored and shown, an `Err` ends the critique instead (its
/// thought says why) and the answer stands, as a spent budget does. Implemented for closures returning a future, like
/// [`RunHook`].
pub trait LlmCallHook: Send + Sync {
    /// `Ok` lets the call go out.
    fn before_llm<'a>(&'a self, call: LlmCall<'a>) -> BoxFuture<'a, Result<(), HookError>>;
}

impl<F, Fut> LlmCallHook for F
where
    F: Fn(LlmCall<'_>) -> Fut + Send + Sync,
    Fut: Future<Output = Result<(), HookError>> + Send + 'static,
{
    fn before_llm<'a>(&'a self, call: LlmCall<'a>) -> BoxFuture<'a, Result<(), HookError>> {
        Box::pin(self(call))
    }
}

impl<T: LlmCallHook + ?Sized> LlmCallHook for Arc<T> {
    fn before_llm<'a>(&'a self, call: LlmCall<'a>) -> BoxFuture<'a, Result<(), HookError>> {
        (**self).before_llm(call)
    }
}

/// Watches every event of every run: metrics, logs, audit. Set with
/// [`AgentBuilder::on_event`](crate::AgentBuilder::on_event).
///
/// It sees each event as it is emitted, before the consumer does, with
/// the run's session key; thoughts too when
/// [`emit_thoughts`](crate::AgentBuilder::emit_thoughts) keeps them off
/// the stream, and the events of [`Agent::answer`](crate::Agent::answer),
/// which streams nothing. Tool progress arrives from the tool's own task,
/// so the hook can be called from several threads at once. Events of
/// background work after a run (a memory consolidation) reach only this
/// hook. The terminal error of [`Agent::answer`](crate::Agent::answer)
/// carries its message only: the error itself is what `answer` returns.
///
/// It runs on the loop's task: keep it quick and never block. Hand slow
/// work to a channel. Any `Fn(&str, &Event)` is an event hook.
pub trait EventHook: Send + Sync {
    /// Called with the run's session key and the event.
    fn on_event(&self, session_key: &str, event: &Event);
}

impl<F> EventHook for F
where
    F: Fn(&str, &Event) + Send + Sync,
{
    fn on_event(&self, session_key: &str, event: &Event) {
        self(session_key, event);
    }
}

impl<T: EventHook + ?Sized> EventHook for Arc<T> {
    fn on_event(&self, session_key: &str, event: &Event) {
        (**self).on_event(session_key, event);
    }
}

/// A finished tool call, as a [`ToolResultHook`] sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ToolCallInfo<'a> {
    /// The session the run is on.
    pub session_key: &'a str,
    /// The call's ID, as the model gave it.
    pub call_id: &'a str,
    /// The dispatch's correlation ID, as on its
    /// [`ToolCallEvent`](suada_core::event::ToolCallEvent).
    pub correlation_id: &'a str,
    /// The tool's name.
    pub tool: &'a str,
    /// The arguments the call ran with, references resolved.
    pub arguments: &'a str,
    /// The run's iteration, from 0.
    pub iteration: u32,
}

/// Sees, and may rewrite, what each tool call returned before the model,
/// the history or the loop detector see it: redact secrets, rewrite
/// URLs, validate a result, recover a failure, audit every call. Set with
/// [`AgentBuilder::on_tool_result`](crate::AgentBuilder::on_tool_result).
///
/// It gets the outcome and returns the one that counts: return it as it
/// came to change nothing, an `Err` to turn a success into a failed call
/// (the model reads the tool-error hint), or an `Ok` to recover a
/// failure. When the outcome kept is a success, the tool's degradation is
/// reported even if the hook dropped it (what half-landed did land); a
/// hook can replace it by returning its own. Calls that never ran (unknown tool, refused, not
/// approved) do not pass it.
///
/// It runs on the loop's task, synchronously: keep it quick and never
/// block. Hooks added more than once chain, each given the last one's
/// return. Any
/// `Fn(&ToolCallInfo, Result<ToolOutput, ToolError>) -> Result<ToolOutput, ToolError>`
/// is a hook:
///
/// ```
/// use suada_agent::ToolCallInfo;
/// use suada_tools::{ToolError, ToolOutput};
///
/// let redact = |_: &ToolCallInfo<'_>, result: Result<ToolOutput, ToolError>| {
///     result.map(|mut out| {
///         out.text = out.text.replace("sk-secret", "[redacted]");
///         out
///     })
/// };
/// # let _: &dyn suada_agent::ToolResultHook = &redact;
/// ```
pub trait ToolResultHook: Send + Sync {
    /// The outcome the run keeps for `call`.
    fn on_tool_result(
        &self,
        call: &ToolCallInfo<'_>,
        result: Result<ToolOutput, ToolError>,
    ) -> Result<ToolOutput, ToolError>;
}

impl<F> ToolResultHook for F
where
    F: Fn(&ToolCallInfo<'_>, Result<ToolOutput, ToolError>) -> Result<ToolOutput, ToolError>
        + Send
        + Sync,
{
    fn on_tool_result(
        &self,
        call: &ToolCallInfo<'_>,
        result: Result<ToolOutput, ToolError>,
    ) -> Result<ToolOutput, ToolError> {
        self(call, result)
    }
}

impl<T: ToolResultHook + ?Sized> ToolResultHook for Arc<T> {
    fn on_tool_result(
        &self,
        call: &ToolCallInfo<'_>,
        result: Result<ToolOutput, ToolError>,
    ) -> Result<ToolOutput, ToolError> {
        (**self).on_tool_result(call, result)
    }
}

/// A model call about to be retried, as a [`RetryHook`] sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RetryAttempt<'a> {
    /// The session the run is on.
    pub session_key: &'a str,
    /// The retry about to start, from 1.
    pub attempt: u32,
    /// The retries the policy allows.
    pub max_retries: u32,
    /// What failed.
    pub error: &'a LlmError,
    /// How long the run waits before retrying.
    pub delay: Duration,
}

/// Watches model-call retries: a span event, a metric. Set with
/// [`AgentBuilder::on_retry`](crate::AgentBuilder::on_retry); called once
/// per retry, after its thought is emitted and before the wait. Any
/// `Fn(&RetryAttempt)` is a retry hook.
pub trait RetryHook: Send + Sync {
    /// Called before the run waits to retry.
    fn on_retry(&self, attempt: &RetryAttempt<'_>);
}

impl<F> RetryHook for F
where
    F: Fn(&RetryAttempt<'_>) + Send + Sync,
{
    fn on_retry(&self, attempt: &RetryAttempt<'_>) {
        self(attempt);
    }
}

impl<T: RetryHook + ?Sized> RetryHook for Arc<T> {
    fn on_retry(&self, attempt: &RetryAttempt<'_>) {
        (**self).on_retry(attempt);
    }
}

/// The hooks an agent runs; each list in the order the hooks were added.
#[derive(Default)]
pub(crate) struct Hooks {
    pub(crate) before_run: Vec<Box<dyn RunHook>>,
    pub(crate) before_llm: Vec<Box<dyn LlmCallHook>>,
    /// Shared with progress relays and background work, which outlive a
    /// borrow of the agent.
    pub(crate) on_event: Arc<[Box<dyn EventHook>]>,
    pub(crate) on_tool_result: Vec<Box<dyn ToolResultHook>>,
    pub(crate) on_retry: Vec<Box<dyn RetryHook>>,
}

impl Hooks {
    /// Calls every event hook with `event`.
    pub(crate) fn observe(&self, session_key: &str, event: &Event) {
        observe(&self.on_event, session_key, event);
    }
}

/// Calls each of `hooks` with `event`.
pub(crate) fn observe(hooks: &[Box<dyn EventHook>], session_key: &str, event: &Event) {
    for hook in hooks {
        hook.on_event(session_key, event);
    }
}

impl fmt::Debug for Hooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: hooks are trait objects; their count is what shows.
        f.debug_struct("Hooks")
            .field("before_run", &self.before_run.len())
            .field("before_llm", &self.before_llm.len())
            .field("on_event", &self.on_event.len())
            .field("on_tool_result", &self.on_tool_result.len())
            .field("on_retry", &self.on_retry.len())
            .finish()
    }
}

/// Accumulates hooks while the agent is built; `on_event` becomes shared
/// at build.
#[derive(Default)]
pub(crate) struct HooksBuilder {
    pub(crate) before_run: Vec<Box<dyn RunHook>>,
    pub(crate) before_llm: Vec<Box<dyn LlmCallHook>>,
    pub(crate) on_event: Vec<Box<dyn EventHook>>,
    pub(crate) on_tool_result: Vec<Box<dyn ToolResultHook>>,
    pub(crate) on_retry: Vec<Box<dyn RetryHook>>,
}

impl HooksBuilder {
    pub(crate) fn build(self) -> Hooks {
        Hooks {
            before_run: self.before_run,
            before_llm: self.before_llm,
            on_event: self.on_event.into(),
            on_tool_result: self.on_tool_result,
            on_retry: self.on_retry,
        }
    }
}

impl fmt::Debug for HooksBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HooksBuilder")
            .field("before_run", &self.before_run.len())
            .field("before_llm", &self.before_llm.len())
            .field("on_event", &self.on_event.len())
            .field("on_tool_result", &self.on_tool_result.len())
            .field("on_retry", &self.on_retry.len())
            .finish()
    }
}
