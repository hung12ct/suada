//! One run: load the session, alternate model calls and tool calls until a
//! final answer or the iteration cap, saving after every step.
//!
//! Each step is its own `async fn` on [`Turn`]; the loop in
//! [`Turn::iterate`] sequences them, and [`wave`] runs a turn's tool calls.
//! Cancellation is a drop: the history lives in the run's future and is
//! saved whole after each step, so any await point leaves the stored
//! session at the last completed step.
//!
//! A request is derived from the history (see [`crate::context`])
//! and laid out over it by a [`Request`], hints included, which undoes it
//! on drop: the stored history is never touched by a request, on any path
//! out of the call.

mod chain;
mod gate;
mod reflect;
mod wave;

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

use suada_core::event::{
    CompactedEvent, ContentEvent, DegradedEvent, DoneEvent, ErrorEvent, EventKind,
    LimitExhaustedEvent, LimitKind, MaxItersReachedEvent, RunCostEvent, SessionCreatedEvent,
    ThoughtEvent, ToolCallReadyEvent, ToolDegradation, UsageEvent,
};
use suada_core::{
    Compaction, Delta, GenerateRequest, LlmError, LlmResult, Message, Role, TokenUsage, ToolChoice,
    ToolSpec, patch_dangling_tool_calls,
};
use suada_tools::Registry;
use tracing::{Instrument as _, Span};

use crate::agent::Inner;
use crate::anti_loop::LoopDetector;
use crate::approval::Decision;
use crate::compaction;
use crate::context::{Policy, PromptCache, Report, Request, Settled, estimate_tokens};
use crate::cost::{ModelPricing, Spend};
use crate::error::AgentError;
use crate::hooks::{HookError, LlmCall, RetryAttempt, RunKind, RunStart};
use crate::inbox::Inbox;
use crate::lineage::Lineage;
use crate::memory::Job;
use crate::profile;
use crate::sink::Sink;
use crate::spans::{self, Actor, Failure, ModelCall, OpenSpan, RunEnd};
use crate::text;
use crate::verdict::{Reporter, VerdictKind};
pub(crate) use gate::awaiting_approval;
use wave::{Dispatch, random_id};

/// How a run starts.
#[derive(Debug)]
pub(crate) enum Start {
    /// With a new message.
    Input(Message),
    /// By deciding the calls a run left waiting on deferred approvals.
    Resume(HashMap<String, Decision>),
    /// From the stored history as it is.
    Continue,
    /// By answering the last user message again.
    Regenerate,
}

impl Start {
    const fn kind(&self) -> RunKind {
        match self {
            Self::Input(_) => RunKind::Input,
            Self::Resume(_) => RunKind::Resume,
            Self::Continue => RunKind::Continue,
            Self::Regenerate => RunKind::Regenerate,
        }
    }
}

/// The state one run threads through its steps.
pub(crate) struct Turn<'a, S> {
    inner: &'a Inner,
    lineage: &'a Arc<Lineage>,
    /// The session the run works on: `lineage.key`.
    key: &'a str,
    sink: &'a mut S,
    /// Instructions for a background worker, read before each model call.
    inbox: Option<Inbox>,
    /// The iteration under way, from 0.
    iteration: u32,
    /// The iteration of the last model call started, for the run's span.
    last_call: Option<u32>,
    /// Tool calls that half-succeeded, in the order they finished.
    degraded: Vec<ToolDegradation>,
    /// The session's recent tool calls, watched for loops.
    detector: LoopDetector,
    /// What the run's model calls used and cost so far.
    spent: Spend,
    /// Decisions on calls waiting for approval, handed to a resume.
    decisions: HashMap<String, Decision>,
    /// Whether the request being sent was built in plan mode: read once
    /// per request, so its hint and its tool list agree even when plan
    /// mode changes meanwhile.
    plan_mode: bool,
    /// What the last request settled on, for depth pruning to hold still.
    settled: Option<Settled>,
    /// The memory scope, resolved once at run start when memory is set.
    scope: Option<String>,
    /// The memory notes every request merges into its system prompt;
    /// empty without any.
    notes: String,
    /// What the session's behavior profile adds to every request (empty
    /// without one), and how many messages it has read: read at run start
    /// when a profile summarizer is set, `None` when it could not be.
    profile_block: String,
    profile_covered: Option<usize>,
    /// How many messages the run's last save stored.
    saved_len: usize,
    /// The tools the selector picked for this run, if it picked.
    offered: Option<Arc<Offered>>,
    /// The run got past its start: its history loaded and its turn stored.
    started: bool,
    /// The run's `tracing` span, parent of its call spans; disabled until
    /// the run starts, and without a subscriber.
    pub(super) span: Span,
    /// Whether `span` says how the run ended.
    ended: bool,
}

impl<S> Turn<'_, S> {
    /// Records how the run ended on its span, once.
    fn end_span(&mut self, end: RunEnd<'_>) {
        if !std::mem::replace(&mut self.ended, true) {
            spans::end_run(&self.span, self.last_call, &self.spent, end);
        }
    }

    /// Starts the consolidation of this run's session, once, if the run
    /// started and a consolidator is set: just before the run's last
    /// event, since a consumer may drop the stream as soon as it has it.
    fn consolidate_later(&mut self) {
        // A worker's history is not stored, so there is nothing to read.
        if !std::mem::take(&mut self.started) || self.lineage.is_worker() {
            return;
        }
        let wiring = &self.inner.memory;
        if let (Some(summarizer), Some(covered)) = (&wiring.profiles, self.profile_covered) {
            let job = profile::Job {
                summarizer,
                sessions: &self.inner.sessions,
                session_key: self.key,
                saved: self.saved_len,
                covered,
            };
            job.fire(&wiring.background, &self.span);
        }
        let (Some(consolidator), Some(scope)) = (&wiring.consolidator, self.scope.take()) else {
            return;
        };
        let job = Job {
            consolidator: Arc::clone(consolidator),
            sessions: Arc::clone(&self.inner.sessions),
            hooks: Arc::clone(&self.inner.hooks.on_event),
            session_key: self.key.to_owned(),
            scope,
        };
        job.fire(&wiring.background, &self.span);
    }
}

/// A run dropped mid-way (its stream dropped, a client gone) still
/// consolidates what it stored, as Go does after a cancelled run; a run
/// that ended has fired already, or had nothing to fire. Its span says it
/// was cancelled.
impl<S> Drop for Turn<'_, S> {
    fn drop(&mut self) {
        self.end_span(RunEnd::Cancelled);
        self.consolidate_later();
    }
}

/// The tools a run's selector picked: a cheap registry clone, and their
/// definitions with the plan-mode tool, built the first time a request in
/// plan mode needs them.
struct Offered {
    tools: Registry,
    plan: OnceLock<Vec<ToolSpec>>,
}

/// What a compaction check may fold in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    /// Whatever the plan cuts: at run start.
    Any,
    /// Only rounds of the turn in progress: between calls of a run.
    CurrentTurn,
}

impl<'a, S: Sink> Turn<'a, S> {
    pub(crate) fn new(inner: &'a Inner, lineage: &'a Arc<Lineage>, sink: &'a mut S) -> Self {
        Self {
            inner,
            lineage,
            key: &lineage.key,
            sink,
            inbox: None,
            iteration: 0,
            last_call: None,
            degraded: Vec::new(),
            detector: LoopDetector::new(inner.loop_policy),
            spent: Spend::ZERO,
            decisions: HashMap::new(),
            plan_mode: false,
            settled: None,
            scope: None,
            notes: String::new(),
            profile_block: String::new(),
            profile_covered: None,
            saved_len: 0,
            offered: None,
            started: false,
            span: Span::none(),
            ended: false,
        }
    }

    /// Reads further instructions from `inbox` while it runs.
    pub(crate) fn with_inbox(mut self, inbox: Option<Inbox>) -> Self {
        self.inbox = inbox;
        self
    }

    /// Runs from `start` to a final answer. Before its last event (the
    /// answer's `done`, or the error) a run reports what half-succeeded,
    /// then what it cost.
    pub(crate) async fn run(&mut self, start: Start) -> Result<(), AgentError> {
        self.span = spans::run(self.actor(), !self.lineage.is_worker(), start.kind());
        let span = self.span.clone();
        let result = self.run_steps(start).instrument(span).await;
        // A success was recorded before its `done` went out (`finish`).
        if let Err(err) = &result {
            self.end_span(RunEnd::Failed(err));
        }
        result
    }

    async fn run_steps(&mut self, start: Start) -> Result<(), AgentError> {
        // Held to the end of the run, so another run on the key cannot
        // save over this one's turn, and a resume or regenerate reads the
        // history it acts on under it.
        let _session = self.inner.session_locks.lock(self.key).await;
        // A regenerate asks once it has found the message it answers, and
        // loads memory once the hook let it through (`start_regenerate`).
        let regenerate = matches!(start, Start::Regenerate);
        if !regenerate {
            let input = match &start {
                Start::Input(input) => Some(input),
                _ => None,
            };
            self.before_run(start.kind(), input).await?;
        }
        // A session already out of budget stores nothing: the input is not
        // left unanswered in its history.
        self.check_budget()?;
        if !regenerate {
            self.load_memory().await;
        }
        let started = match start {
            Start::Input(input) => self.start(input).await,
            Start::Resume(decisions) => self.start_resume(decisions).await,
            Start::Continue => self.start_continue().await,
            Start::Regenerate => self.start_regenerate().await,
        };
        let result = match started {
            Ok(mut history) => {
                self.started = true;
                self.select_tools(&history).await;
                self.iterate(&mut history).await
            }
            Err(err) => Err(err),
        };
        if result.is_err() {
            self.report_degraded().await;
            self.report_cost().await;
            self.consolidate_later();
        }
        result
    }

    /// Runs the agent's run hooks; the first `Err` stops the run.
    pub(super) async fn before_run(
        &self,
        kind: RunKind,
        input: Option<&Message>,
    ) -> Result<(), AgentError> {
        let run = RunStart {
            session_key: self.key,
            kind,
            input,
        };
        for hook in &self.inner.hooks.before_run {
            hook.before_run(run)
                .await
                .map_err(|error| self.rejected(error))?;
        }
        Ok(())
    }

    /// Reads the session's behavior profile, once per run, when a profile
    /// summarizer is set. A store that fails reads none, and the run starts
    /// no summary: one could not see what the profile has read.
    async fn load_profile(&mut self) {
        let Some(summarizer) = &self.inner.memory.profiles else {
            return;
        };
        // A profile belongs to a stored session, which a worker has not.
        if self.lineage.is_worker() {
            return;
        }
        match self.inner.sessions.profile(self.key).await {
            Ok(profile) => {
                let profile = profile.filter(|p| !p.text.is_empty());
                self.profile_covered = Some(profile.as_ref().map_or(0, |p| p.covered));
                self.profile_block = profile
                    .as_ref()
                    .map(profile::prompt_block)
                    .unwrap_or_default();
            }
            Err(err) if profile::is_unsupported(&err) => summarizer.warn_unsupported(),
            Err(err) => tracing::warn!(
                session_key = self.key,
                error = &err as &dyn std::error::Error,
                "agent: behavior profile not read"
            ),
        }
    }

    /// Resolves the memory scope and reads its notes, once per run, when
    /// memory is set; announces what loaded. A scope of `None` leaves
    /// memory alone, unannounced (Go: fail-closed).
    async fn load_memory(&mut self) {
        self.load_profile().await;
        let wiring = &self.inner.memory;
        if !wiring.is_set() {
            return;
        }
        self.scope = wiring.scope_of(&self.lineage.owner);
        let (Some(memory), Some(scope)) = (&wiring.notes, &self.scope) else {
            return;
        };
        let loaded = memory.load(scope.clone()).await;
        self.notes = loaded.block;
        self.sink.emit(loaded.event.into()).await;
    }

    /// Lets the selector pick the run's tools for the session's last user
    /// message. A failed selection is reported, and the run offers every
    /// tool.
    async fn select_tools(&mut self, history: &[Message]) {
        let Some(selector) = &self.inner.selector else {
            return;
        };
        let query = history
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map_or("", |m| m.content.as_str());
        match selector.select(query).await {
            // Every tool picked: the agent's own lists (and their caches)
            // serve.
            Ok(picked) if picked.len() == self.inner.tools.len() => {}
            Ok(picked) => {
                self.offered = Some(Arc::new(Offered {
                    tools: picked,
                    plan: OnceLock::new(),
                }));
            }
            Err(err) => {
                let message = text::selector_failed(&ErrorEvent::message_for(&err));
                self.sink.emit(ThoughtEvent { message }.into()).await;
            }
        }
    }

    /// Whether the session's budget allows another model call.
    fn budget_left(&self) -> bool {
        self.check_budget().is_ok()
    }

    /// Fails if the session's budget, or one above it, is spent: before
    /// each model call.
    pub(super) fn check_budget(&self) -> Result<(), AgentError> {
        let owner = &*self.lineage.owner;
        let budgets = &self.lineage.settings.budgets;
        match budgets.iter().find_map(|b| b.exhausted(owner)) {
            None => Ok(()),
            Some((limit, spent)) => Err(AgentError::BudgetExhausted {
                session: owner.to_owned(),
                limit,
                spent,
            }),
        }
    }

    /// Adds one model call's usage to the run's cost and the session's
    /// budget, at `pricing` unless its provider billed it.
    fn charge(&mut self, usage: TokenUsage, pricing: Option<&ModelPricing>) {
        let call = Spend::of_call(usage, pricing);
        self.spent += call;
        for budget in &self.lineage.settings.budgets {
            budget.charge(&self.lineage.owner, call);
        }
    }

    /// The agent model's name, if priced.
    fn priced_model(&self) -> Option<&'a str> {
        let pricing = self.lineage.settings.pricing.as_ref();
        pricing.map(|(model, _)| model.as_str())
    }

    /// Whose spans the run's are.
    pub(super) fn actor(&self) -> Actor<'a> {
        Actor {
            session: &self.lineage.owner,
            agent: self.lineage.agent_name(),
        }
    }

    /// Reports the run's verdicts to the hooks that listen.
    pub(super) fn verdicts(&self) -> Reporter<'a> {
        let Actor { session, agent } = self.actor();
        Reporter {
            hooks: &self.lineage.settings.verdicts,
            session_key: session,
            agent,
        }
    }

    /// A hook refused: reported, and the error that ends the run.
    fn rejected(&self, error: HookError) -> AgentError {
        self.verdicts()
            .report(VerdictKind::HookRejected { error: &error });
        AgentError::HookRejected(error)
    }

    /// A model call of the run's current step, for its span.
    fn model_call(&self) -> ModelCall<'a> {
        let settings = &self.lineage.settings;
        ModelCall {
            actor: Some(self.actor()),
            iteration: Some(self.iteration),
            capture: settings.capture,
            ..ModelCall::default()
        }
    }

    /// The agent model's rates, if set.
    fn pricing(&self) -> Option<&'a ModelPricing> {
        self.lineage.settings.pricing.as_ref().map(|(_, p)| p)
    }

    /// Emits what the run cost, just before its last event, if it used anything and either a
    /// price was set or a provider billed something: without either, the
    /// usage events already say it all.
    async fn report_cost(&mut self) {
        let spent = self.spent;
        let model = self.lineage.settings.pricing.as_ref().map(|(m, _)| m);
        if spent.is_empty() || (model.is_none() && spent.usd == 0.0) {
            return;
        }
        let event = RunCostEvent {
            model: model.cloned(),
            usage: spent.usage,
            usd: spent.usd,
        };
        self.sink.emit(event.into()).await;
    }

    /// Emits the run's degradations, if any, once.
    async fn report_degraded(&mut self) {
        if self.degraded.is_empty() {
            return;
        }
        let units = std::mem::take(&mut self.degraded);
        self.sink.emit(DegradedEvent { units }.into()).await;
    }

    /// Loads the session and starts a turn with `input`.
    async fn start(&mut self, input: Message) -> Result<Vec<Message>, AgentError> {
        let history = self.load().await?;
        self.open_turn(history, input, true).await
    }

    async fn load(&self) -> Result<Vec<Message>, AgentError> {
        self.inner
            .sessions
            .history(self.key)
            .await
            .map_err(AgentError::LoadHistory)
    }

    /// Compacts `history` if it outgrew the window, repairs an interrupted
    /// tool turn, appends `input` and saves. A history that is fresh is
    /// announced as a new session when `announce` says so.
    async fn open_turn(
        &mut self,
        mut history: Vec<Message>,
        input: Message,
        announce: bool,
    ) -> Result<Vec<Message>, AgentError> {
        check_input(&history, &input)?;
        if announce && is_fresh(&history) {
            let session_key = self.key.to_owned();
            self.sink
                .emit(SessionCreatedEvent { session_key }.into())
                .await;
        }
        let compacted = self.compact(&mut history, Scope::Any).await;
        // The summary may have spent the budget: keep the summary it paid
        // for, but not an input no call will answer.
        if let Err(err) = self.check_budget() {
            self.record_compaction(&history, compacted).await?;
            return Err(err);
        }
        history.push(input);
        patch_dangling_tool_calls(&mut history);
        // Seeded from the stored calls since the last user message, so a
        // streak a run without a new user message continues still counts.
        self.detector = LoopDetector::from_history(self.inner.loop_policy, &history);
        self.save(&history).await?;
        if let Some(event) = compacted {
            self.sink.emit(event.into()).await;
        }
        Ok(history)
    }

    /// Saves `history` if `compacted` reports a new record, then announces
    /// it: what is announced is on record.
    async fn record_compaction(
        &mut self,
        history: &[Message],
        compacted: Option<CompactedEvent>,
    ) -> Result<(), AgentError> {
        let Some(event) = compacted else {
            return Ok(());
        };
        if event.error.is_none() {
            self.save(history).await?;
        }
        self.sink.emit(event.into()).await;
        Ok(())
    }

    /// Folds the turns the window drops into the running summary, when a
    /// compactor is set and the conversation outgrew the window since the
    /// last summary: inserts the new compaction record into `history` and
    /// returns the event the caller announces once it has saved the record
    /// (with the run's input at run start; at once mid-run, since the
    /// summary was paid for and the next call may end the run). A failed
    /// summary changes nothing and is still reported; the window still
    /// bounds the request, and the next check tries again.
    async fn compact(
        &mut self,
        history: &mut Vec<Message>,
        scope: Scope,
    ) -> Option<CompactedEvent> {
        let config = &self.inner.context;
        let (Some(compactor), Some(window)) = (&config.compactor, config.policy.window) else {
            return None;
        };
        let plan = compaction::plan(history, window, self.lineage.is_worker())?;
        // Out of budget, the summary is not paid for: the next model call
        // ends the run anyway.
        if (scope == Scope::CurrentTurn && plan.task.is_none()) || !self.budget_left() {
            return None;
        }
        let (span, omitted) = compaction::bound_span(history.get(plan.span).unwrap_or_default());
        let previous = plan
            .previous
            .and_then(|r| history.get(r))
            .map(|m| m.content.as_str());
        let pricing = compactor.pricing.as_ref().or_else(|| self.pricing());
        let call = ModelCall {
            source: Some("compaction"),
            pricing,
            ..self.model_call()
        };
        let (summary, usage) = compactor.summarize(previous, span, &self.span, call).await;
        self.charge(usage, pricing);
        let summarized = span.len();
        let mut event = CompactedEvent {
            index: plan.at,
            summarized,
            omitted,
            usage,
            ..CompactedEvent::default()
        };
        match summary {
            Ok(summary) => {
                event.summary_runes = summary.chars().count();
                let mut record = Message::system(summary);
                record.compaction = Some(Compaction::new(summarized));
                // A cut inside a turn keeps the task after the record, so
                // the requests that follow still open with it.
                let task = plan.task.and_then(|t| history.get(t)).cloned();
                history.splice(plan.at..plan.at, std::iter::once(record).chain(task));
            }
            Err(error) => {
                event.index = 0;
                event.error = Some(error.message());
            }
        }
        Some(event)
    }

    /// Alternates model and tool calls until an answer or a cap. Once the
    /// run's tool calls reach the per-run cap, the next call is the last:
    /// the model must answer from what it has, without tools.
    async fn iterate(&mut self, history: &mut Vec<Message>) -> Result<(), AgentError> {
        let limit = self.inner.max_iters.get();
        let mut tool_calls: u32 = 0;
        // The per-run cap, once the run's tool calls have reached it.
        let mut spent: Option<u32> = None;
        for iteration in 0..limit {
            self.iteration = iteration;
            // Before the last call the inbox closes: what comes later would
            // go unread, so its sender is told.
            let last = spent.is_some() || iteration + 1 >= limit;
            let instructions = match &mut self.inbox {
                Some(inbox) if last => inbox.drain_and_close(),
                Some(inbox) => inbox.drain(),
                None => Vec::new(),
            };
            self.instruct(history, &instructions);
            // A long tool loop outgrows the window within one run; the
            // first call's check ran with the input. Older turns wait for
            // the next run, as in Go: the window already leaves them out.
            if iteration > 0 {
                let compacted = self.compact(history, Scope::CurrentTurn).await;
                self.record_compaction(history, compacted).await?;
            }
            let choice = if spent.is_some() {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            };
            let mut dispatch = Dispatch::default();
            let reply = self
                .call_model(history, iteration, choice, &mut dispatch)
                .await?;
            if let Some(cap) = spent {
                return self
                    .finish_without_tools(history, reply, tool_calls, cap)
                    .await;
            }
            if reply.tool_calls.is_empty() {
                let late = self.inbox.as_mut().map(Inbox::drain_or_close);
                let late = late.unwrap_or_default();
                if late.is_empty() {
                    return self.finish(history, reply).await;
                }
                // Told more while it answered: the answer stands in the
                // conversation, and the worker goes on.
                // (One without text says nothing, and a provider may refuse
                // it back.)
                if !reply.content.trim().is_empty() {
                    history.push(reply.into_message());
                }
                self.instruct(history, &late);
                self.sink.reply_superseded();
                continue;
            }
            self.sink.reply_called_tools();
            let ran = self.run_tools(history, reply, &mut dispatch).await?;
            tool_calls = tool_calls.saturating_add(u32::try_from(ran).unwrap_or(u32::MAX));
            spent = self
                .tool_budget_spent(tool_calls, iteration + 1 < limit)
                .await;
        }
        if let Some(cap) = spent {
            // The cap and the last iteration came together: no call is
            // left to answer in.
            return Err(AgentError::ToolCallsExhausted {
                used: tool_calls,
                limit: cap,
            });
        }
        self.sink.emit(MaxItersReachedEvent { limit }.into()).await;
        let used = u64::from(limit);
        let cap = LimitExhaustedEvent::new(LimitKind::MaxIters, used, used);
        self.sink.emit(cap.into()).await;
        Err(AgentError::MaxIterations { limit })
    }

    /// Adds `instructions`, sent to a background worker, to its history.
    /// The loop count starts over, as at any user message.
    fn instruct(&mut self, history: &mut Vec<Message>, instructions: &[String]) {
        if instructions.is_empty() {
            return;
        }
        self.detector = LoopDetector::new(self.inner.loop_policy);
        history.extend(
            instructions
                .iter()
                .map(|text| Message::user(text::instruction(text))),
        );
    }

    /// The per-run cap if the run's tool calls have reached it. Checked
    /// after a turn's wave, so the turn that crosses it runs whole.
    /// Announces the cap, and the closing call when one is left.
    async fn tool_budget_spent(&mut self, used: u32, call_left: bool) -> Option<u32> {
        let limit = self.inner.limits.per_run.map(NonZeroU32::get)?;
        if used < limit {
            return None;
        }
        let cap = LimitExhaustedEvent::new(
            LimitKind::MaxToolCallsPerSession,
            u64::from(limit),
            u64::from(used),
        );
        self.sink.emit(cap.into()).await;
        if call_left {
            let message = text::TOOL_BUDGET_NOTICE.to_owned();
            self.sink.emit(ThoughtEvent { message }.into()).await;
        }
        Some(limit)
    }

    /// Accepts the answer of the closing call only if it is one: text, and
    /// no tool call. A provider that ignored the no-tools request, or an
    /// empty reply, ends the run instead of storing something that is not
    /// an answer (the calls could not run, and would leave the turn open).
    async fn finish_without_tools(
        &mut self,
        history: &mut Vec<Message>,
        reply: LlmResult,
        used: u32,
        limit: u32,
    ) -> Result<(), AgentError> {
        if !reply.tool_calls.is_empty() || reply.content.trim().is_empty() {
            tracing::warn!(
                tool_calls = reply.tool_calls.len(),
                "agent: the closing call after the tool-call cap gave no usable answer"
            );
            return Err(AgentError::ToolCallsExhausted { used, limit });
        }
        self.finish(history, reply).await
    }

    /// One model call, retried per the retry policy. The request is the
    /// history's derivation (see [`crate::context`]): what it trimmed or left out
    /// is reported first. It also carries the tool-chaining hint, the
    /// soft-landing hint near the iteration cap, the tool-budget hint when
    /// it may not use tools, and the dynamic context; none of it is saved.
    async fn call_model(
        &mut self,
        history: &mut Vec<Message>,
        iteration: u32,
        choice: ToolChoice<'_>,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<LlmResult, AgentError> {
        // Before anything about the call is announced.
        self.check_budget()?;
        let (mut request, report, landing_marked) = self.open_request(history);
        self.report(report, None).await;
        let landing_from = self
            .inner
            .max_iters
            .get()
            .saturating_sub(text::SOFT_LANDING_MARGIN);
        // Announced when the landing starts. Go announces at `MaxIters-2`
        // only, so a cap of 1 sends the hint unannounced.
        if iteration == landing_from {
            let message = text::SOFT_LANDING_NOTICE.to_owned();
            self.sink.emit(ThoughtEvent { message }.into()).await;
        }
        if iteration >= landing_from && !landing_marked {
            request.append(Message::system(text::SOFT_LANDING_HINT));
        }
        if choice == ToolChoice::None {
            request.append(Message::system(text::TOOL_BUDGET_HINT));
        }
        self.close_request(&mut request);
        let result = self.call_with_retry(&request, choice, dispatch, None).await;
        if result.is_err() {
            // Cancels the speculations; any that already finished half-done
            // still did their work.
            let discarded = std::mem::take(dispatch).discard();
            self.degraded.extend(discarded);
        }
        result
    }

    /// The request `history` sends at this iteration, with the memory
    /// notes and the head hints: the first steps of every request, and
    /// whether its system messages already hold the soft-landing hint.
    /// What the derivation trimmed or left out is in the report.
    ///
    /// Every marker is looked for before the profile and the notes join:
    /// both are model-written, and one quoting a marker must not switch a
    /// hint off.
    fn open_request<'h>(&mut self, history: &'h mut Vec<Message>) -> (Request<'h>, Report, bool) {
        let policy = Policy {
            one_turn: self.lineage.is_worker(),
            settled: self.settled,
            ..self.inner.context.policy
        };
        let (mut request, report) = Request::derive(history, policy, self.iteration);
        self.settled = report.settled;
        self.plan_mode = self.inner.plan_modes.is_on(self.key);
        let chaining = self.inner.chaining_hint && !request.system_mentions(text::CHAINING_MARKER);
        let plan = self.plan_mode && !request.system_mentions(text::PLAN_MODE_SENTINEL);
        let landing_marked = request.system_mentions(text::SOFT_LANDING_SENTINEL);
        // The profile, then the notes, as Go reads the profile into the
        // stored prompt and merges the notes before the other head hints.
        // A folded compaction summary comes before the profile here (Go:
        // after), so the profile stays outside the summary's frame.
        if !self.profile_block.is_empty() {
            request.join_system(&self.profile_block);
        }
        if !self.notes.is_empty() {
            request.join_system(&self.notes);
        }
        if chaining {
            request.join_hint(text::TOOL_CHAINING_HINT);
        }
        if plan {
            request.join_hint(text::PLAN_MODE_HINT);
        }
        (request, report, landing_marked)
    }

    /// Emits a derivation's notices and trace, tagged with `source` when
    /// the request is not the run's own.
    async fn report(&mut self, report: Report, source: Option<&Arc<str>>) {
        let thoughts = report
            .notices
            .into_iter()
            .map(|message| EventKind::from(ThoughtEvent { message }));
        for kind in thoughts.chain(report.trace.map(EventKind::from)) {
            self.emit_as(source, kind).await;
        }
    }

    /// Emits `kind`, tagged with `source` when the call is not the run's
    /// own (a critique round).
    async fn emit_as(&mut self, source: Option<&Arc<str>>, kind: EventKind) {
        match source {
            Some(source) => self.sink.emit_from(source, kind).await,
            None => self.sink.emit(kind).await,
        }
    }

    /// Appends the dynamic context, after the stored turns so the cached
    /// prefix holds, and sets the cache breakpoints the [`PromptCache`]
    /// policy asks for: the last steps of every request.
    fn close_request(&self, request: &mut Request<'_>) {
        let config = &self.inner.context;
        let dynamic = self.lineage.settings.dynamic.as_ref();
        if let Some(text) = dynamic.and_then(|d| d.render(&self.lineage.owner))
            && !text.is_empty()
        {
            request.append(Message::user(text::dynamic_context(text)));
        }
        match config.prompt_cache {
            PromptCache::Off => {}
            PromptCache::SystemPrompt => request.stamp_cache(),
            PromptCache::Conversation => {
                request.stamp_cache();
                request.stamp_tail();
            }
        }
    }

    /// Streams the reply, retrying a transient failure while nothing of it
    /// has reached the consumer. Each attempt starts with a fresh
    /// [`Dispatch`]: the last attempt's speculations are cancelled. Events
    /// are tagged with `source` when the call is not the run's own. The
    /// session's budget is checked before the first attempt and before
    /// any retry is announced: a failed attempt may have spent it.
    pub(super) async fn call_with_retry(
        &mut self,
        messages: &[Message],
        choice: ToolChoice<'_>,
        dispatch: &mut Dispatch<'a>,
        source: Option<&Arc<str>>,
    ) -> Result<LlmResult, AgentError> {
        let mut attempt = 0;
        self.check_budget()?;
        self.before_llm(messages, attempt, source).await?;
        loop {
            // In a block, so the attempt's span closes with it and not
            // after the backoff below.
            let result = {
                let call = ModelCall {
                    attempt,
                    source: source.map(|s| &**s),
                    model: self.priced_model(),
                    pricing: self.pricing(),
                    ..self.model_call()
                };
                self.last_call = Some(self.iteration);
                self.stream_reply(messages, choice, dispatch, source, call)
                    .await
            };
            let failed = match result {
                Ok(reply) => return Ok(reply),
                Err(failed) => failed,
            };
            let Some((policy, delay)) = self
                .inner
                .retry
                .filter(|p| attempt < p.max_retries() && !failed.streamed)
                .filter(|_| failed.error.is_transient())
                .map(|p| (p, p.delay(attempt, failed.error.retry_after())))
            else {
                return Err(AgentError::Llm(*failed.error));
            };
            self.check_budget()?;
            attempt += 1;
            let message = text::retrying(
                &ErrorEvent::message_for(&*failed.error),
                delay,
                attempt,
                policy.max_retries(),
            );
            self.emit_as(source, ThoughtEvent { message }.into()).await;
            let retry = RetryAttempt {
                session_key: self.key,
                attempt,
                max_retries: policy.max_retries(),
                error: &failed.error,
                delay,
            };
            for hook in &self.inner.hooks.on_retry {
                hook.on_retry(&retry);
            }
            let discarded = std::mem::take(dispatch).discard();
            self.degraded.extend(discarded);
            tokio::time::sleep(delay).await;
            self.before_llm(messages, attempt, source).await?;
        }
    }

    /// Runs the agent's model-call hooks before an attempt; the first
    /// `Err` ends the run. The size estimate is computed only when a hook
    /// is set.
    async fn before_llm(
        &self,
        messages: &[Message],
        attempt: u32,
        source: Option<&Arc<str>>,
    ) -> Result<(), AgentError> {
        let hooks = &self.inner.hooks.before_llm;
        if hooks.is_empty() {
            return Ok(());
        }
        let call = LlmCall {
            session_key: self.key,
            iteration: self.iteration,
            attempt,
            estimated_tokens: estimate_tokens(messages),
            source: source.map(|s| &**s),
        };
        for hook in hooks {
            hook.before_llm(call)
                .await
                .map_err(|error| self.rejected(error))?;
        }
        Ok(())
    }

    /// Streams one response, forwarding text and thoughts as they arrive
    /// and announcing each tool call as it completes (starting it early
    /// when speculation is on). Calls the request forbade are kept for the
    /// caller to reject, never announced or started. Usage is reported even
    /// when the call fails: those tokens were billed.
    async fn stream_reply(
        &mut self,
        messages: &[Message],
        choice: ToolChoice<'_>,
        dispatch: &mut Dispatch<'a>,
        source: Option<&Arc<str>>,
        call: ModelCall<'_>,
    ) -> Result<LlmResult, Failed> {
        let inner = self.inner;
        // Shared, so the borrow outlives no `&mut self` below.
        let offered = self.offered.clone();
        let tools = match (offered.as_deref(), self.plan_mode) {
            (Some(offered), false) => offered.tools.specs(),
            (Some(offered), true) => offered
                .plan
                .get_or_init(|| crate::gate::plan_specs_of(&offered.tools))
                .as_slice(),
            (None, false) => inner.tools.specs(),
            (None, true) => inner.plan_modes.specs(&inner.tools),
        };
        let mut req = GenerateRequest::new(messages)
            .with_tools(tools)
            .with_tool_choice(choice);
        req.thinking_budget = inner.thinking_budget;
        let span = call.open(&self.span, &*inner.llm, &req);
        let traced = span.clone();
        self.read_reply(&req, dispatch, source, (call, span))
            .instrument(traced)
            .await
    }

    /// Sends `req` and reads the reply, recording it on `span`.
    async fn read_reply(
        &mut self,
        req: &GenerateRequest<'_>,
        dispatch: &mut Dispatch<'a>,
        source: Option<&Arc<str>>,
        (call, span): (ModelCall<'_>, OpenSpan),
    ) -> Result<LlmResult, Failed> {
        let mut stream = self.inner.llm.stream(req);
        let mut reply = LlmResult::default();
        let mut failure = None;
        // Whether the consumer has seen part of this reply, which a retry
        // would show twice.
        let mut streamed = false;
        while let Some(item) = dispatch.next_delta(&mut stream).await {
            match item {
                Ok(Delta::Text(text)) => {
                    streamed = true;
                    reply.content.push_str(&text);
                    self.emit_as(source, ContentEvent { text }.into()).await;
                }
                Ok(Delta::Thought(message)) => {
                    self.emit_as(source, ThoughtEvent { message }.into()).await;
                }
                Ok(Delta::ToolCall(called)) if req.tool_choice == ToolChoice::None => {
                    reply.tool_calls.push(called);
                }
                Ok(Delta::ToolCall(mut called)) => {
                    streamed = true;
                    // Results are matched to calls by ID. Renamed before
                    // anything hears of the call, so it has one ID.
                    let id = &called.id;
                    if id.is_empty() || reply.tool_calls.iter().any(|c| c.id == *id) {
                        called.id = format!("call_{}", random_id());
                    }
                    let ready = ToolCallReadyEvent {
                        id: called.id.clone(),
                        name: called.name.clone(),
                        args: called.arguments.clone(),
                    };
                    self.sink.emit(ready.into()).await;
                    self.speculate(dispatch, reply.tool_calls.len(), &called);
                    reply.tool_calls.push(called);
                }
                Ok(delta) => reply.extend([delta]),
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            }
        }
        drop(stream);
        call.reply(&span, &reply.content, &reply.tool_calls, failure.is_some());
        let error = failure.as_ref().map(|e| || Failure::of_call(e));
        call.end(span, reply.usage, error);
        self.report_usage(reply.usage).await;
        match failure {
            Some(error) => Err(Failed {
                error: Box::new(error),
                streamed,
            }),
            None => Ok(reply),
        }
    }

    /// Charges a model call's usage to the run and the session's budget,
    /// and reports it if the provider reported any. Charged first: the
    /// call was billed even if the run is dropped while reporting it.
    async fn report_usage(&mut self, usage: TokenUsage) {
        self.charge(usage, self.pricing());
        if usage.total_tokens > 0 || usage.cost_usd > 0.0 {
            self.sink.emit(UsageEvent { usage }.into()).await;
        }
    }

    /// Records the final answer, runs the self-critique rounds if any, and
    /// ends the run. The answer is saved before the critique, which takes
    /// a model call per round, and again for each kept revision: a run cut
    /// off meanwhile keeps the last answer the consumer saw.
    async fn finish(
        &mut self,
        history: &mut Vec<Message>,
        reply: LlmResult,
    ) -> Result<(), AgentError> {
        history.push(reply.into_message());
        self.save(history).await?;
        if let Some(reflection) = &self.inner.reflection {
            self.reflect(reflection, history).await?;
        }
        self.report_degraded().await;
        self.report_cost().await;
        self.consolidate_later();
        // Recorded first: a consumer may drop the stream at `done`, and
        // nothing after this emit would run.
        self.end_span(RunEnd::Done);
        self.sink.emit(DoneEvent {}.into()).await;
        Ok(())
    }

    /// Saves `history`; a worker's is kept in the run alone.
    pub(super) async fn save(&mut self, history: &[Message]) -> Result<(), AgentError> {
        if self.lineage.is_worker() {
            return Ok(());
        }
        self.inner
            .sessions
            .save_history(self.key, history)
            .await
            .map_err(AgentError::SaveHistory)?;
        self.saved_len = history.len();
        Ok(())
    }
}

/// A model call that failed.
struct Failed {
    /// Boxed to keep the `Result` every reply travels in small.
    error: Box<LlmError>,
    /// Part of the reply reached the consumer before it failed.
    streamed: bool,
}

/// A session never written to: empty, or only the system prompt a backend
/// seeds.
pub(crate) fn is_fresh(history: &[Message]) -> bool {
    match history {
        [] => true,
        [only] => only.role == Role::System,
        _ => false,
    }
}

/// Whether `input` may start a run on `history`; see
/// [`AgentError::InvalidInput`].
fn check_input(history: &[Message], input: &Message) -> Result<(), AgentError> {
    let reason = match input.role {
        Role::Assistant => "an assistant message cannot start a run",
        Role::Tool if !answers_pending_call(history, input) => {
            "a tool result must answer a pending call of the last assistant message"
        }
        _ => return Ok(()),
    };
    Err(AgentError::InvalidInput { reason })
}

/// Whether tool message `result` answers a call of the last assistant
/// message that has no result yet.
fn answers_pending_call(history: &[Message], result: &Message) -> bool {
    let Some(id) = result.tool_call_id.as_deref() else {
        return false;
    };
    let Some(at) = history.iter().rposition(|m| m.role != Role::Tool) else {
        return false;
    };
    let Some(turn) = history.get(at).filter(|m| m.role == Role::Assistant) else {
        return false;
    };
    let answered = history
        .get(at + 1..)
        .unwrap_or_default()
        .iter()
        .any(|m| m.tool_call_id.as_deref() == Some(id));
    !answered && turn.tool_calls.iter().any(|c| c.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_means_empty_or_system_only() {
        assert!(is_fresh(&[]));
        assert!(is_fresh(&[Message::system("s")]));
        assert!(!is_fresh(&[Message::user("u")]));
        assert!(!is_fresh(&[Message::system("s"), Message::user("u")]));
    }
}
