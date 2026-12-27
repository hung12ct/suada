//! The suada agent loop.
//!
//! An [`Agent`] answers a user message by alternating model calls and tool
//! calls (`ReAct`) until the model gives a final answer or the iteration
//! cap is reached. It saves the session after every step.
//!
//! The tool calls of one model turn run concurrently, up to
//! [`AgentBuilder::max_parallel_tool_calls`] at a time, inside the run's own
//! future: a run spawns nothing, so dropping it cancels its calls (only a
//! configured memory consolidator or profile summarizer, and tasks started
//! on purpose, see [`AsyncTasks`], work in the background after it). Results
//! are stored in call order as each one finishes. With
//! [`AgentBuilder::speculative_tools`], safe calls start while the model is
//! still streaming. A call may take another call's output as an argument
//! (`<output_of:ID.field>`); such calls run in a later wave, once what they
//! reference has finished.
//!
//! A failed model call can be retried ([`AgentBuilder::retry`]), and a tool
//! that half-succeeds is reported on a `DegradedEvent` before the run
//! ends.
//!
//! A model that keeps calling one tool to no effect is warned in the tool
//! result after three such calls and stopped after five
//! ([`AgentError::LoopDetected`]), thresholds set with [`LoopPolicy`]; the
//! count starts over at each user message.
//! An answer can be reviewed in self-critique rounds before it is stored
//! ([`AgentBuilder::reflect`]).
//!
//! Requests are derived from the stored history, which they never change:
//! long tool and assistant messages are trimmed, a history window
//! ([`AgentBuilder::history_window`]) and a token budget
//! ([`AgentBuilder::max_token_budget`]) bound their size, a [`Compactor`]
//! folds the turns the window drops into a running summary, and
//! [`DynamicContext`] adds text computed at call time. Each rewrite is
//! reported on a `ContextTraceEvent`.
//!
//! What a run's model calls cost is reported on a `RunCostEvent` before
//! the run ends: what providers billed, or else an estimate at the
//! agent's [`ModelPricing`] ([`AgentBuilder::pricing`]). A
//! [`BudgetTracker`] ([`AgentBuilder::budget`]) adds each session's spend
//! up, stops its runs at a token or dollar limit, and renders them for a
//! Prometheus scrape ([`BudgetTracker::openmetrics`]).
//!
//! Tool calls can be gated: a [`PermissionPolicy`] (such as
//! [`PermissionRules`]) lets a call run, refuses it or asks first; an
//! [`Approver`] answers while the run waits (with a timeout), or
//! [`AgentBuilder::defer_approvals`] ends the run and [`Agent::resume`]
//! carries it on once a human decides, from any process. A human can also
//! give the call's result in the tool's place ([`Decision::Answer`]), which
//! is how an agent asks the user something. In plan mode
//! ([`Agent::set_plan_mode`]) the model must have a plan approved by the
//! [`PlanApprover`] before any tool runs. [`Agent::continue_run`] carries
//! on a stopped run, [`Agent::regenerate`] answers the last message again,
//! and [`Agent::fork_at_last_user`] branches a session before its last
//! message.
//!
//! Hooks see a run without forking the loop: a [`RunHook`] can refuse a
//! run before it starts and an [`LlmCallHook`] each model call
//! ([`AgentError::HookRejected`]), an [`EventHook`] sees every event
//! (those a stream filters out too), a [`ToolResultHook`] can rewrite,
//! veto or recover a tool's outcome, and a [`RetryHook`] sees each retry.
//! A [`VerdictHook`] hears who allowed or refused what: rulings of the
//! policy, of humans, and of the hooks, workers' included; it is what the
//! `suada-auditlog` crate records an audit trail with.
//! Long-term memory notes from a [`NoteStore`](suada_core::memory::NoteStore)
//! join the system prompt ([`AgentBuilder::memory`]), and a
//! [`Consolidator`] curates them after a run in the background
//! ([`Agent::shutdown`] waits for it). A [`ProfileSummarizer`] keeps, the
//! same way, a behavior profile of each session's user
//! ([`AgentBuilder::profile_summarizer`]). A tool
//! [`Selector`](suada_tools::Selector) offers each run only the tools that
//! fit its question. [`generate_json`] and [`generate_typed`] ask a model
//! for structured output, the latter decoded into a Rust type.
//!
//! An agent can hand work to others: a [`SubAgent`] is an agent called as
//! a tool, whose events reach the caller's stream tagged with its name,
//! and [`AsyncTasks`] runs agents in the background of a session, with
//! tools to start, check, steer and cancel them.
//!
//! Work is traced with [`tracing`](https://docs.rs/tracing) spans, at the
//! `INFO` level, which allocate nothing without a subscriber. Their fields
//! are the OpenTelemetry `GenAI` attributes, with suada's own under
//! `suada.`; `otel.name`, `otel.kind` and `otel.status_description` tell
//! the `tracing-opentelemetry` layer the exported span's name, kind and
//! error. A field without a value is absent.
//!
//! - Every span has `gen_ai.conversation.id`, the session the user is on,
//!   and those of a run `gen_ai.agent.name`
//!   ([`AgentBuilder::name`], or the worker's name). One whose work ended
//!   has `suada.outcome`, and one that failed `error.type` too.
//! - `agent.run` (`invoke_agent {agent}`): `gen_ai.agent.invocation.root`
//!   unless it is a worker's, `suada.run.kind`,
//!   `suada.run.last_iteration` (of its last model call),
//!   `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` and
//!   `suada.cost_usd` (its own calls', without its workers'). The outcome
//!   is `done`, `approval_pending` (stopped for a deferred approval, not
//!   an error), `max_iterations`, `tool_call_cap`, `loop_detected`,
//!   `budget_exhausted`, `hook_rejected`, `llm_error` or `error`. A run is
//!   a child of the span it was asked in, wherever its stream is polled.
//! - `agent.llm_call` (`chat {model}`), one per attempt the agent makes (a
//!   provider's own HTTP retries are inside it): `gen_ai.provider.name`,
//!   `gen_ai.request.model`, `gen_ai.request.max_tokens`,
//!   `gen_ai.output.type`, `suada.iteration`, `suada.attempt`,
//!   `suada.source` (a critique round, `compaction` or `profile`), then
//!   what the provider reported of `gen_ai.usage.input_tokens`,
//!   `.output_tokens`, `.cache_read.input_tokens` and
//!   `.cache_write.input_tokens`, and `suada.cost_usd` when billed or
//!   priced. The outcome is `ok` or `error`; `error.type` is the HTTP
//!   status or a kind such as `transport`. A run's are its children, its
//!   compactor's included; those of [`generate_json`] and
//!   [`generate_typed`] are under the caller's span and have no agent or
//!   conversation, and a reply that does not decode is an `error`. In a
//!   stream, the time the consumer takes over an event counts in the call
//!   it came from.
//! - `agent.tool_call` (`execute_tool {tool}`), under the run, one per
//!   call started: `gen_ai.tool.name`, `gen_ai.tool.call.id`,
//!   `suada.iteration`, `suada.tool.speculative`. The outcome is `ok`,
//!   `degraded` or `error`, before any result hook (arguments that are not
//!   JSON are an `error`); `error.type` is the
//!   [`ToolErrorKind`](suada_tools::ToolErrorKind). A call refused, denied,
//!   answered by a person, deferred or dropped before it starts has none.
//! - `agent.approval`, under the run, open while an approver or a plan
//!   approver decides: `gen_ai.tool.name`, `gen_ai.tool.call.id`,
//!   `suada.iteration`; outcome `approved`, `denied`, `answered` or
//!   `timed_out`.
//! - `agent.consolidation`, around the [`Consolidator`]'s model calls:
//!   `suada.memory.scope`, `suada.memory.notes_before`,
//!   `suada.memory.notes_after`; outcome `ok`, `skipped` or `error`. One
//!   started after a run outlives it, so it is a root span that follows
//!   from the run; one the host asked for has no conversation.
//! - `agent.profile`, around a background behavior-profile summary: a root
//!   span that follows from the run.
//! - `agent.async_task`, around a background task: `suada.worker`,
//!   `suada.task.id`; its outcome is its final status. A root span that
//!   follows from the tool call (or the caller's span) that started it;
//!   the worker's `agent.run` is its child.
//!
//! Work dropped midway has the outcome `cancelled`; a consolidation has
//! none then. No prompt, reply,
//! argument or result is recorded unless
//! [`AgentBuilder::capture_content`] asks for it, but the conversation ID
//! and the memory scope are the host's own, often user IDs, and
//! `otel.status_description` carries what a tool or a provider said, which
//! may quote its input: filter those fields where traces must not hold
//! user data.
//!
//! - [`Agent::run`] streams every [`Event`](suada_core::event::Event) as
//!   a [`RunStream`]; dropping the stream cancels the run.
//! - [`Agent::answer`] runs to completion and returns the answer text.

mod agent;
mod anti_loop;
mod approval;
mod async_tasks;
mod budget;
mod compaction;
mod content;
mod context;
mod cost;
mod dynamic;
mod error;
mod gate;
mod hint;
mod hooks;
mod inbox;
mod lineage;
mod memory;
mod openmetrics;
mod permission;
mod profile;
mod reflect;
mod retry;
mod session_lock;
mod sink;
mod spans;
mod structured;
mod sub_agent;
mod text;
mod turn;
mod verdict;

pub use agent::{Agent, AgentBuilder};
pub use anti_loop::LoopPolicy;
pub use approval::{ApprovalRequest, Approver, Decision, PlanApprover, PlanProposal};
pub use async_tasks::{AsyncTaskError, AsyncTasks, AsyncTasksBuilder};
pub use budget::{BudgetLimit, BudgetTracker};
pub use compaction::Compactor;
pub use content::ContentCapture;
pub use context::PromptCache;
pub use cost::{ModelPricing, Spend};
pub use dynamic::DynamicContext;
pub use error::{AgentError, LoopKind};
pub use hint::{ToolErrorContext, ToolErrorFormatter};
pub use hooks::{
    EventHook, HookError, LlmCall, LlmCallHook, RetryAttempt, RetryHook, RunHook, RunKind,
    RunStart, ToolCallInfo, ToolResultHook,
};
pub use lineage::calling_agent;
pub use memory::{
    ConsolidateError, Consolidation, Consolidator, FirePolicy, MemoryConfig, MemoryScope,
};
pub use permission::{Permission, PermissionPolicy, PermissionRules};
pub use profile::ProfileSummarizer;
pub use reflect::{Candidate, Reflection, ScoreError, Scorer};
pub use retry::RetryPolicy;
pub use sink::RunStream;
pub use structured::{JsonReply, Typed, TypedRequest, generate_json, generate_typed};
pub use sub_agent::SubAgent;
pub use verdict::{ApprovalOutcome, JudgedCall, Verdict, VerdictHook, VerdictKind};

#[cfg(test)]
mod tests {
    #[test]
    fn public_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        fn check_send<T: Send>() {}
        check::<crate::Agent>();
        check::<crate::AgentError>();
        check::<crate::ConsolidateError>();
        check::<crate::TypedRequest<'_>>();
        check::<crate::RetryPolicy>();
        check::<crate::BudgetTracker>();
        check::<crate::ModelPricing>();
        check::<crate::Spend>();
        check::<crate::Reflection>();
        check::<crate::Compactor>();
        check::<Box<dyn crate::DynamicContext>>();
        check::<crate::ScoreError>();
        check::<crate::Candidate<'_>>();
        check::<Box<dyn crate::Scorer>>();
        check::<crate::ToolErrorContext<'_>>();
        check::<crate::PermissionRules>();
        check::<Box<dyn crate::PermissionPolicy>>();
        check::<Box<dyn crate::Approver>>();
        check::<Box<dyn crate::PlanApprover>>();
        check::<crate::ApprovalRequest>();
        check::<crate::PlanProposal>();
        check::<Box<dyn crate::ToolErrorFormatter>>();
        check::<Box<dyn crate::RunHook>>();
        check::<Box<dyn crate::VerdictHook>>();
        check::<Box<dyn crate::LlmCallHook>>();
        check::<Box<dyn crate::EventHook>>();
        check::<Box<dyn crate::ToolResultHook>>();
        check::<Box<dyn crate::RetryHook>>();
        check::<Box<dyn crate::MemoryScope>>();
        check::<crate::HookError>();
        check::<crate::Consolidator>();
        check::<crate::JsonReply>();
        check::<crate::SubAgent>();
        check::<crate::AsyncTasks>();
        check::<crate::AsyncTasksBuilder>();
        check::<crate::AsyncTaskError>();
        check_send::<crate::RunStream>();
    }

    #[test]
    fn answer_future_is_send() {
        // Compile-time: the wave's in-flight calls live in this future.
        fn check<T: Send>(_: &T) {}
        let llm = std::sync::Arc::new(suada_llm::fake::ScriptedProvider::new([]));
        let sessions = std::sync::Arc::new(suada_history::InMemorySessions::new());
        let agent = crate::Agent::builder(llm, sessions).build();
        check(&agent.answer("s", suada_core::Message::user("hi")));
    }
}
