//! Tool execution: each model turn's calls run as concurrent waves. Calls
//! that reference no other call's output, the usual case, are one wave;
//! a call that does waits for a later wave, and runs with the references
//! replaced by the outputs (see [`chain`](super::chain)).
//!
//! The wave spawns nothing. Its calls are futures in a
//! [`FuturesUnordered`] that the run's own future polls, so dropping the
//! run (and with it the [`RunStream`](crate::RunStream)) cancels every call
//! in flight. A task per call (`JoinSet`) would only pay off for tools that
//! block a thread, and those belong on `spawn_blocking` inside the tool.
//!
//! Results go into history in call order, but each is saved as soon as it
//! completes (with any others that finished meanwhile, in one save): a call that finishes is placed after the finished calls
//! before it, and calls still running leave no gap the model could read as
//! an answer. A run cut off mid-wave keeps every result that came in.
//!
//! Each executed call's result goes past the loop detector in call order
//! (whatever order calls finish in), so the same turn always warns on the
//! same result: a result is checked once every call before it in the wave
//! has one. A warning is appended to the result before it is saved. When
//! the detector stops the run, no further call starts; calls already
//! running (speculations included) finish and keep their results, and the
//! rest are answered as never run.
//!
//! The wave is not polled while a save or an event is pending, so a slow
//! store delays the completion of calls running alongside it; calls are
//! slow next to a save, and the alternative (cloning history into a save
//! task per result) costs more than it buys.

use std::any::Any;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::iter::Peekable;
use std::mem;
use std::num::NonZeroUsize;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use futures_util::future::{Either, select};
use futures_util::stream::FuturesUnordered;
use futures_util::{FutureExt as _, Stream, StreamExt as _};
use serde_json::value::RawValue;
use suada_core::event::{ContentEvent, ThoughtEvent, ToolCallEvent, ToolDegradation};
use suada_core::{BoxFuture, Delta, LlmError, LlmResult, Message, ToolCall};
use suada_tools::{Tool, ToolCx, ToolError, ToolOutput};
use tracing::{Instrument as _, Span};

use super::Turn;
use super::chain;
use super::gate::{Ask, Prompt, Screened};
use crate::anti_loop::Verdict;
use crate::content::ContentCapture;
use crate::error::AgentError;
use crate::hint::ToolErrorContext;
use crate::hooks::ToolCallInfo;
use crate::permission::Permission;
use crate::sink::{Hold, Sink};
use crate::spans::{self, OpenSpan};
use crate::text;

/// How one call ended.
type Outcome = Result<ToolOutput, ToolError>;

/// One call in flight; resolves to its index in the turn and its outcome.
type Running<'a> = BoxFuture<'a, (usize, Outcome)>;

/// The tool calls of one model turn: those started early while the model
/// streamed, then the wave that runs the rest.
#[derive(Default)]
pub(crate) struct Dispatch<'a> {
    running: FuturesUnordered<Running<'a>>,
    /// What has been started for each call of the turn, by index.
    slots: Vec<Slot>,
    /// Each call's arguments with its references resolved, by index; `None`
    /// for a call that has none.
    arguments: Vec<Option<String>>,
}

#[derive(Default)]
enum Slot {
    /// Not started.
    #[default]
    Idle,
    /// Started while the model streamed and not yet announced; holds the
    /// outcome if it already finished.
    Speculated {
        tool: String,
        correlation_id: String,
        /// The ruling it started under, reported once it is announced: a
        /// policy that counts or changes would rule anew.
        permission: Permission,
        outcome: Option<Outcome>,
        /// What it emits until then, if anyone listens.
        hold: Option<Hold>,
    },
    /// Announced and running.
    Started { correlation_id: String },
}

impl<'a> Dispatch<'a> {
    fn in_flight(&self) -> usize {
        self.running.len()
    }

    fn slot_mut(&mut self, index: usize) -> Option<&mut Slot> {
        if self.slots.len() <= index {
            self.slots.resize_with(index + 1, Slot::default);
        }
        self.slots.get_mut(index)
    }

    /// Whether call `index` was started while the model streamed and has
    /// not been announced yet.
    fn is_speculated(&self, index: usize) -> bool {
        matches!(self.slots.get(index), Some(Slot::Speculated { .. }))
    }

    fn set_slot(&mut self, index: usize, slot: Slot) {
        if let Some(at) = self.slot_mut(index) {
            *at = slot;
        }
    }

    /// The arguments call `index` runs with: resolved, if it had
    /// references.
    pub(super) fn arguments<'c>(&'c self, index: usize, call: &'c ToolCall) -> &'c str {
        self.arguments
            .get(index)
            .and_then(Option::as_deref)
            .unwrap_or(&call.arguments)
    }

    fn set_arguments(&mut self, index: usize, arguments: String) {
        if self.arguments.len() <= index {
            self.arguments.resize_with(index + 1, Option::default);
        }
        if let Some(slot) = self.arguments.get_mut(index) {
            *slot = Some(arguments);
        }
    }

    /// Drops the turn's calls, cancelling those in flight. Returns the
    /// degradations of speculations that finished unannounced: their
    /// result is discarded, but their work happened.
    pub(crate) fn discard(self) -> impl Iterator<Item = ToolDegradation> {
        drop(self.running);
        self.slots.into_iter().filter_map(|slot| match slot {
            Slot::Speculated {
                tool,
                outcome: Some(Ok(output)),
                ..
            } => output.degraded.map(|d| unit(tool, d)),
            _ => None,
        })
    }

    /// Starts call `index` of the turn with its parsed arguments (see
    /// [`parse_arguments`]), copied out of the history: the call outlives
    /// this borrow of it, and history grows while the wave runs.
    fn start(
        &mut self,
        index: usize,
        tool: &'a Arc<dyn Tool>,
        args: Result<Box<RawValue>, ToolError>,
        cx: ToolCx,
        (span, capture): (Span, Option<ContentCapture>),
    ) {
        if let (Some(capture), Ok(args), false) = (capture, &args, span.is_disabled()) {
            capture.arguments(&span, args);
        }
        // Made here, so a call dropped before its first poll says so too.
        let traced = OpenSpan::new(span.clone());
        self.running.push(Box::pin(
            async move {
                let outcome = match args {
                    // A tool that panics fails its own call, not the run:
                    // the model reads an error result, the other calls of the
                    // wave carry on, and the run's state (the history, the
                    // detector) is not touched by the tool, so nothing it
                    // shares is left half-updated. Go lets the panic kill the
                    // process. The call is made inside the caught future, so
                    // a panic before the tool's first await is caught too.
                    Ok(args) => AssertUnwindSafe(async { tool.call(&args, &cx).await })
                        .catch_unwind()
                        .await
                        .unwrap_or_else(|panic| Err(panicked(&*panic))),
                    Err(err) => Err(err),
                };
                spans::end_tool_call(traced, &outcome, capture);
                (index, outcome)
            }
            .instrument(span),
        ));
    }

    /// A finished call's correlation ID, once it has been announced; a
    /// call that finished before its announcement is parked instead.
    fn finished(&mut self, index: usize, outcome: Outcome) -> Option<(String, Outcome)> {
        let slot = self.slot_mut(index)?;
        match mem::take(slot) {
            Slot::Started { correlation_id } => Some((correlation_id, outcome)),
            Slot::Speculated {
                tool,
                correlation_id,
                permission,
                hold,
                ..
            } => {
                *slot = Slot::Speculated {
                    tool,
                    correlation_id,
                    permission,
                    outcome: Some(outcome),
                    hold,
                };
                None
            }
            Slot::Idle => None,
        }
    }

    /// The next item of `stream`, polling the calls already started while
    /// waiting. Calls that finish meanwhile are parked for the wave.
    /// Both halves of the race are cancel-safe, so the loser is simply
    /// polled again on the next round.
    pub(crate) async fn next_delta<S>(&mut self, stream: &mut S) -> Option<Result<Delta, LlmError>>
    where
        S: Stream<Item = Result<Delta, LlmError>> + Unpin,
    {
        loop {
            if self.running.is_empty() {
                return stream.next().await;
            }
            match select(stream.next(), self.running.next()).await {
                Either::Left((item, _)) => return item,
                Either::Right((Some((index, outcome)), _)) => {
                    // Not announced yet, so this always parks.
                    let _ = self.finished(index, outcome);
                }
                Either::Right((None, _)) => {}
            }
        }
    }
}

impl<'a, S: Sink> Turn<'a, S> {
    /// Starts call `index` while the model is still streaming, if it is
    /// safe to run unasked. It is announced when the wave reaches it. A
    /// call that references another's output waits for it, so it is never
    /// speculated.
    pub(super) fn speculate(&self, dispatch: &mut Dispatch<'a>, index: usize, call: &ToolCall) {
        let limits = &self.inner.limits;
        if !limits.speculative
            || exceeds(limits.per_turn, index)
            || exceeds(limits.parallel, dispatch.in_flight())
            || chain::has_refs(&call.arguments)
        {
            return;
        }
        let Some(tool) = self.inner.tools.get(&call.name) else {
            return;
        };
        // A response that fails after this, or is retried, may never ask
        // for the call: only a call that changes nothing may run unasked.
        let descriptor = tool.descriptor();
        if descriptor.requires_confirmation || !descriptor.read_only {
            return;
        }
        // Nor one the gate could stop: a call the policy refuses or gates,
        // or any call in plan mode.
        let permission = self.inner.gate.permission(&call.name, &call.arguments);
        if matches!(permission, Permission::Deny | Permission::Confirm)
            || self.inner.plan_modes.is_on(self.key)
        {
            return;
        }
        let correlation_id = random_id();
        let mut cx = self.tool_cx(call, &correlation_id);
        // Nobody has been told about this call yet.
        let hold = self.sink.events().map(Hold::new);
        if let Some(hold) = &hold {
            cx = cx.with_events(hold.events());
        }
        let span = spans::tool_call(&self.span, self.actor(), self.iteration, call, true);
        let args = parse_arguments(&call.arguments);
        let capture = self.lineage.settings.capture;
        dispatch.start(index, tool, args, cx, (span, capture));
        if let Some(slot) = dispatch.slot_mut(index) {
            *slot = Slot::Speculated {
                tool: call.name.clone(),
                correlation_id,
                permission,
                outcome: None,
                hold,
            };
        }
    }

    /// Records the model's tool request, then runs the calls the per-turn
    /// cap admits, in waves ordered by their references, and answers the
    /// rest with an error result. Returns how many calls it scheduled, for
    /// the per-run cap.
    pub(super) async fn run_tools(
        &mut self,
        history: &mut Vec<Message>,
        mut reply: LlmResult,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<usize, AgentError> {
        if self.defers() && self.inner.may_gate {
            for call in &mut reply.tool_calls {
                call.approval_id = Some(random_id());
            }
        }
        let total = reply.tool_calls.len();
        let per_turn = self.inner.limits.per_turn;
        let scheduled = per_turn.map_or(total, |cap| total.min(cap.get()));
        if scheduled < total {
            let message = text::turn_budget_exceeded(scheduled, total);
            self.sink.emit(ThoughtEvent { message }.into()).await;
        }
        let request = history.len();
        history.push(reply.into_message());
        // Dropped calls come last in call order, so their answers can go
        // in now; finished calls are placed ahead of them.
        for index in scheduled..total {
            let Some(call) = call_at(history, request, index) else {
                break;
            };
            let result =
                Message::tool_error(call.id.clone(), text::dropped_by_turn_budget(scheduled));
            history.push(result);
        }
        self.save(history).await?;
        let mut answers = Answers::new(request, scheduled);
        self.run_turn(history, &mut answers, scheduled, dispatch)
            .await?;
        Ok(scheduled)
    }

    /// Runs calls `0..scheduled` of the tool turn `answers` tracks, those
    /// still without a result, and ends the run if any waits on a deferred
    /// approval ([`AgentError::ApprovalPending`]): every result is saved,
    /// and the waiting calls stay unanswered for a resume.
    pub(super) async fn run_turn(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        scheduled: usize,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<(), AgentError> {
        let result = self.run_waves(history, answers, scheduled, dispatch).await;
        if let Err(AgentError::LoopDetected { .. }) = &result {
            answers.seal(history, text::LOOP_ABORTED);
            self.save(history).await?;
            let discarded = mem::take(dispatch).discard();
            self.degraded.extend(discarded);
        }
        result?;
        match answers.deferred {
            0 => Ok(()),
            calls => Err(AgentError::ApprovalPending { calls }),
        }
    }

    /// Runs calls `0..scheduled` of the request: one wave when none
    /// references another, the usual turn, which needs no planning;
    /// otherwise the waves their references order them into.
    async fn run_waves(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        scheduled: usize,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<(), AgentError> {
        let request = answers.request;
        let chained = history
            .get(request)
            .and_then(|m| m.tool_calls.get(..scheduled))
            .is_some_and(|calls| calls.iter().any(|c| chain::has_refs(&c.arguments)));
        if !chained {
            // A resumed turn runs only the calls still without a result.
            let unanswered = (!answers.untouched()).then(|| {
                (0..scheduled)
                    .filter(|&i| answers.is_pending(i))
                    .collect::<Vec<_>>()
            });
            let folded = match &unanswered {
                Some(wave) => {
                    self.fold_duplicates(history, answers, wave.iter().copied(), dispatch)
                }
                None => self.fold_duplicates(history, answers, 0..scheduled, dispatch),
            };
            return match folded.or(unanswered) {
                Some(wave) => self.run_wave(history, answers, wave, dispatch).await,
                None => {
                    self.run_wave(history, answers, 0..scheduled, dispatch)
                        .await
                }
            };
        }
        for wave in self.plan_waves(history, request, scheduled).await {
            let wave: Vec<_> = wave
                .into_iter()
                .filter(|&i| answers.is_pending(i))
                // Behind a waiting call, one that needs its output waits
                // too, for the resume that brings it.
                .filter(|&i| {
                    answers.deferred == 0
                        || call_at(history, request, i)
                            .is_some_and(|c| resolved(history, request, c).is_ok())
                })
                .collect();
            let wave = self.resolve_refs(history, answers, wave, dispatch).await?;
            let wave = self
                .fold_duplicates(history, answers, wave.iter().copied(), dispatch)
                .unwrap_or(wave);
            self.run_wave(history, answers, wave, dispatch).await?;
        }
        Ok(())
    }

    /// The waves calls `0..len` run in. Calls whose references cannot be
    /// ordered run as one wave, where the bad references fail on their own.
    async fn plan_waves(
        &mut self,
        history: &[Message],
        request: usize,
        len: usize,
    ) -> Vec<Vec<usize>> {
        let calls = history
            .get(request)
            .and_then(|m| m.tool_calls.get(..len))
            .unwrap_or_default();
        match chain::schedule(calls) {
            Ok(waves) => waves,
            Err(err) => {
                let message = text::schedule_failed(&err);
                self.sink.emit(ThoughtEvent { message }.into()).await;
                vec![(0..len).collect()]
            }
        }
    }

    /// Resolves the references of `wave`'s calls against the results so
    /// far. A call whose reference names no successful call gets an error
    /// result and is left out of the wave.
    async fn resolve_refs(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        wave: Vec<usize>,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<Vec<usize>, AgentError> {
        let request = answers.request;
        let mut runnable = Vec::with_capacity(wave.len());
        for index in wave {
            let Some(call) = call_at(history, request, index) else {
                continue;
            };
            if !chain::has_refs(&call.arguments) {
                runnable.push(index);
                continue;
            }
            match chain::substitute(&call.arguments, |id| result_of(history, request, id)) {
                Ok(arguments) => {
                    dispatch.set_arguments(index, arguments);
                    runnable.push(index);
                }
                Err(err) => {
                    let message = text::substitution_failed_notice(&call.name, &err);
                    let result = Message::tool_error(
                        call.id.clone(),
                        text::substitution_failed(&call.name, &err),
                    );
                    self.sink.emit(ThoughtEvent { message }.into()).await;
                    answers.record(history, index, result, Answer::Refused);
                    self.save(history).await?;
                }
            }
        }
        Ok(runnable)
    }

    /// Runs `wave`'s calls of the request, at most the parallel cap at a
    /// time, saving each result as it arrives. Ends with
    /// [`AgentError::LoopDetected`] once the calls that were running when
    /// the detector stopped the run have finished.
    ///
    /// A call that waits on a human is queued while the others start; one
    /// prompt is open at a time, in call order, and the wave keeps running
    /// its calls while it waits. An approved call starts when the parallel
    /// cap has room, before the calls not yet started. Once the detector
    /// stops the run, no prompt is opened, an open one is dropped, and no
    /// approved call starts.
    async fn run_wave<W>(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        wave: W,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<(), AgentError>
    where
        W: IntoIterator<Item = usize>,
        W::IntoIter: Clone,
    {
        let request = answers.request;
        let wave = wave.into_iter();
        let mut state = WaveState {
            unchecked: wave.clone().peekable(),
            stopped: None,
        };
        let mut pending = wave.peekable();
        let mut people = People::default();
        loop {
            while state.stopped.is_none()
                && let Some(&next) = people.approved.front()
                && self.admits(dispatch, next)
            {
                people.approved.pop_front();
                self.start_approved(history, request, next, dispatch).await;
            }
            while let Some(&next) = pending.peek() {
                if state.stopped.is_some() && !dispatch.is_speculated(next) {
                    // Never started: answered as such once the wave ends.
                    pending.next();
                    continue;
                }
                if !self.admits(dispatch, next) {
                    break;
                }
                pending.next();
                // After a stop only speculations get here: they already
                // ran, so they keep their results, unchecked.
                match self.begin(history, request, next, dispatch).await {
                    Begun::Asking(ask) => people.queued.push_back((next, ask)),
                    Begun::Deferred => answers.defer(next),
                    begun => {
                        self.answer(history, answers, next, begun, &mut state)
                            .await?;
                    }
                }
            }
            if state.stopped.is_some() {
                // Never asked or never started: answered as never run once
                // the wave ends.
                people = People::default();
            }
            self.open_prompt(history, request, &mut people, dispatch)
                .await;
            match self.next_arrival(dispatch, &mut people.prompt).await {
                Arrival::Done => return state.stopped.map_or(Ok(()), Err),
                Arrival::Decided(index, ask, decision) => {
                    let begun = self
                        .decided(history, request, (index, ask), decision, dispatch)
                        .await;
                    match begun {
                        Begun::Approved => people.approved.push_back(index),
                        begun => {
                            self.answer(history, answers, index, begun, &mut state)
                                .await?;
                        }
                    }
                }
                Arrival::Finished(index, outcome) => {
                    self.record_batch(history, answers, dispatch, (index, outcome), &mut state)
                        .await?;
                }
            }
        }
    }

    /// Records the result of a call that finished, and of every call that
    /// finished while it was recorded (or while the last save ran), in one
    /// save: a slow store costs one write per batch, not one per result.
    async fn record_batch<I: Iterator<Item = usize>>(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        dispatch: &mut Dispatch<'a>,
        (index, outcome): (usize, Outcome),
        state: &mut WaveState<I>,
    ) -> Result<(), AgentError> {
        self.record_finished(history, answers, dispatch, index, outcome)
            .await;
        while let Some(Some((index, outcome))) = dispatch.running.next().now_or_never() {
            self.record_finished(history, answers, dispatch, index, outcome)
                .await;
        }
        self.settle(history, answers, &mut state.unchecked, &mut state.stopped)
            .await
    }

    /// Records `begun`, the immediate answer to call `index`, if it is one
    /// (a refusal, or a speculation that already finished), and saves it.
    async fn answer<I: Iterator<Item = usize>>(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        index: usize,
        begun: Begun,
        state: &mut WaveState<I>,
    ) -> Result<(), AgentError> {
        let (result, answer) = match begun {
            Begun::Refused(result) => (result, Answer::Refused),
            Begun::Finished(result, answer) => (result, answer),
            Begun::Running | Begun::Asking(_) | Begun::Deferred | Begun::Approved => {
                return Ok(());
            }
        };
        answers.record(history, index, result, answer);
        self.settle(history, answers, &mut state.unchecked, &mut state.stopped)
            .await
    }

    /// Opens the next queued prompt when none is open.
    async fn open_prompt(
        &mut self,
        history: &[Message],
        request: usize,
        people: &mut People<'a>,
        dispatch: &mut Dispatch<'a>,
    ) {
        while people.prompt.is_none()
            && let Some((index, ask)) = people.queued.pop_front()
        {
            let arguments = call_at(history, request, index)
                .map(|c| dispatch.arguments(index, c).to_owned())
                .unwrap_or_default();
            people.prompt = self.ask(history, request, (index, ask), arguments).await;
        }
    }

    /// Starts call `index`, which a human approved.
    async fn start_approved(
        &mut self,
        history: &[Message],
        request: usize,
        index: usize,
        dispatch: &mut Dispatch<'a>,
    ) {
        let inner = self.inner;
        let Some(call) = call_at(history, request, index) else {
            return;
        };
        if let Some(tool) = inner.tools.get(&call.name) {
            self.launch(call, index, tool, dispatch).await;
        }
    }

    /// What comes next: a call finishing, or the open prompt's answer.
    /// Both are cancel-safe, so the one that loses the race is polled
    /// again next time.
    async fn next_arrival(
        &self,
        dispatch: &mut Dispatch<'a>,
        prompt: &mut Option<Prompt<'a>>,
    ) -> Arrival {
        let Some(open) = prompt.as_mut() else {
            return match dispatch.running.next().await {
                Some((index, outcome)) => Arrival::Finished(index, outcome),
                None => Arrival::Done,
            };
        };
        let decision = if dispatch.running.is_empty() {
            (&mut open.answer).await
        } else {
            match select(&mut open.answer, dispatch.running.next()).await {
                Either::Left((decision, _)) => decision,
                Either::Right((Some((index, outcome)), _)) => {
                    return Arrival::Finished(index, outcome);
                }
                // Not empty, checked above.
                Either::Right((None, _)) => return Arrival::Done,
            }
        };
        match prompt.take() {
            Some(asked) => {
                spans::end_approval(asked.span, decision.as_ref());
                if let Some(verdict) = asked.verdict {
                    verdict.answered(decision.as_ref());
                }
                Arrival::Decided(asked.index, asked.ask, decision)
            }
            None => Arrival::Done,
        }
    }

    /// Records the result of call `index`, which has finished running.
    async fn record_finished(
        &mut self,
        history: &mut Vec<Message>,
        answers: &mut Answers,
        dispatch: &mut Dispatch<'a>,
        index: usize,
        outcome: Outcome,
    ) {
        let Some((correlation_id, outcome)) = dispatch.finished(index, outcome) else {
            return;
        };
        let Some(call) = call_at(history, answers.request, index) else {
            return;
        };
        let arguments = dispatch.arguments(index, call);
        let (result, answer) = self
            .conclude(call, arguments, correlation_id, outcome)
            .await;
        answers.record(history, index, result, answer);
    }

    /// After results are recorded: checks them (unless the run is already
    /// stopping), saves, then announces any warning. Nothing is awaited
    /// between recording and saving, so a run cut off here keeps the
    /// result, warning included.
    async fn settle(
        &mut self,
        history: &mut [Message],
        answers: &Answers,
        unchecked: &mut Peekable<impl Iterator<Item = usize>>,
        stopped: &mut Option<AgentError>,
    ) -> Result<(), AgentError> {
        let warnings = if stopped.is_none() {
            let check = self.check_loops(history, answers, unchecked);
            *stopped = check.stop;
            check.warnings
        } else {
            0
        };
        self.save(history).await?;
        for _ in 0..warnings {
            let message = text::LOOP_WARNING_NOTICE.to_owned();
            self.sink.emit(ThoughtEvent { message }.into()).await;
        }
        Ok(())
    }

    /// Passes the wave's results to the loop detector in call order, as far
    /// as every call before them has one, and appends a warning to each
    /// result that earns one.
    fn check_loops(
        &mut self,
        history: &mut [Message],
        answers: &Answers,
        unchecked: &mut Peekable<impl Iterator<Item = usize>>,
    ) -> LoopCheck {
        let mut check = LoopCheck::default();
        // Stops at the first call still waiting for its result; a call left
        // for a resume gets none in this run, so the check moves past it.
        while let Some(&index) = unchecked.peek() {
            if answers.is_deferred(index) {
                unchecked.next();
                continue;
            }
            let Some(at) = answers.position(index) else {
                break;
            };
            unchecked.next();
            if !answers.ran(index) {
                continue;
            }
            let (Some(call), Some(result)) =
                (call_at(history, answers.request, index), history.get(at))
            else {
                continue;
            };
            self.detector.record(
                answers.request,
                &call.name,
                &call.arguments,
                &result.content,
                result.answered,
            );
            match self.detector.check() {
                Verdict::Quiet => {}
                Verdict::Warn { kind, count } => {
                    let warning = text::loop_warning(&call.name, kind, count);
                    if let Some(result) = history.get_mut(at) {
                        result.content.push_str(&warning);
                    }
                    check.warnings += 1;
                }
                Verdict::Kill { kind, count } => {
                    check.stop = Some(AgentError::LoopDetected {
                        tool: call.name.clone(),
                        kind,
                        repeats: count,
                    });
                    return check;
                }
            }
        }
        check
    }

    /// Whether call `index` may start now. A speculated call is already
    /// running, so it never waits for a slot.
    fn admits(&self, dispatch: &Dispatch<'a>, index: usize) -> bool {
        dispatch.is_speculated(index) || !exceeds(self.inner.limits.parallel, dispatch.in_flight())
    }

    /// Announces and starts call `index`, or answers it at once: a
    /// refusal, or a speculation that already finished.
    async fn begin(
        &mut self,
        history: &[Message],
        request: usize,
        index: usize,
        dispatch: &mut Dispatch<'a>,
    ) -> Begun {
        let Some(call) = call_at(history, request, index) else {
            return Begun::Running;
        };
        let Some(slot) = dispatch.slot_mut(index) else {
            return Begun::Running;
        };
        if let Slot::Speculated {
            correlation_id,
            permission,
            outcome,
            hold,
            ..
        } = mem::take(slot)
        {
            self.report_policy(call, &call.arguments, permission);
            // A speculated call has no references: its arguments are final.
            self.announce(call, &call.arguments, &correlation_id, true)
                .await;
            let message = text::reusing_speculative(&call.name);
            self.sink.emit(ThoughtEvent { message }.into()).await;
            if let Some(hold) = hold {
                hold.open();
            }
            if let Some(outcome) = outcome {
                let (result, answer) = self
                    .conclude(call, &call.arguments, correlation_id, outcome)
                    .await;
                return Begun::Finished(result, answer);
            }
            dispatch.set_slot(index, Slot::Started { correlation_id });
            return Begun::Running;
        }

        let tool = match self.screen(call, dispatch.arguments(index, call)).await {
            Screened::Run(tool) => tool,
            Screened::Stop(begun) => return begun,
        };
        self.launch(call, index, tool, dispatch).await
    }

    /// Announces and starts call `index` with `tool`.
    pub(super) async fn launch(
        &mut self,
        call: &ToolCall,
        index: usize,
        tool: &'a Arc<dyn Tool>,
        dispatch: &mut Dispatch<'a>,
    ) -> Begun {
        let correlation_id = random_id();
        let arguments = dispatch.arguments(index, call);
        self.announce(call, arguments, &correlation_id, false).await;
        let args = parse_arguments(arguments);
        let mut cx = self.tool_cx(call, &correlation_id);
        if let Some(events) = self.sink.events() {
            cx = cx.with_events(events);
        }
        let span = spans::tool_call(&self.span, self.actor(), self.iteration, call, false);
        let capture = self.lineage.settings.capture;
        dispatch.start(index, tool, args, cx, (span, capture));
        dispatch.set_slot(index, Slot::Started { correlation_id });
        Begun::Running
    }

    /// The context of one dispatch of `call`, without an event sink yet.
    fn tool_cx(&self, call: &ToolCall, correlation_id: &str) -> ToolCx {
        ToolCx::new(correlation_id)
            .with_model_call_id(call.id.as_str())
            .with_tool(call.name.as_str())
            .with_session(Arc::clone(&self.lineage.owner))
            .with_host(Arc::clone(self.lineage) as Arc<dyn Any + Send + Sync>)
    }

    /// Announces `call`, running with `arguments` (its references
    /// resolved; the history keeps the model's text).
    pub(super) async fn announce(
        &mut self,
        call: &ToolCall,
        arguments: &str,
        correlation_id: &str,
        reused: bool,
    ) {
        let announce = ToolCallEvent {
            id: correlation_id.to_owned(),
            name: call.name.clone(),
            args: arguments.to_owned(),
            reused,
        };
        self.sink.emit(announce.into()).await;
    }

    /// Turns a finished call into its result message. Every failure
    /// becomes an error result the model reads; none ends the run. A
    /// half-success says so in the result and is kept for the run's
    /// `DegradedEvent`. Also tells whether the loop detector counts it.
    pub(super) async fn conclude(
        &mut self,
        call: &ToolCall,
        arguments: &str,
        correlation_id: String,
        outcome: Outcome,
    ) -> (Message, Answer) {
        let answer = match &outcome {
            Ok(out) if out.pending => Answer::Unfinished,
            _ => Answer::Ran,
        };
        // The half that landed did land: a hook can replace the tool's
        // degradation, not hide it (Go reports the tool's own).
        let landed = outcome.as_ref().ok().and_then(|out| out.degraded.clone());
        let outcome = self
            .review_result(call, arguments, &correlation_id, outcome)
            .map(|mut out| {
                if out.degraded.is_none() {
                    out.degraded = landed;
                }
                out
            });
        let inline = self
            .inner
            .tools
            .get(&call.name)
            .is_some_and(|t| t.descriptor().inline);
        let mut result = match outcome {
            Ok(output) => {
                let mut text = output.text;
                if let Some(degradation) = output.degraded {
                    text.push_str(&text::degradation_note(&degradation));
                    self.degraded.push(unit(call.name.clone(), degradation));
                }
                if inline {
                    let shown = format!("\n\n{text}\n\n");
                    self.sink.emit(ContentEvent { text: shown }.into()).await;
                }
                let mut msg = Message::tool_result(call.id.clone(), text);
                msg.is_inline_result = inline;
                msg
            }
            Err(error) => {
                let text = match &self.inner.error_formatter {
                    Some(formatter) => formatter.format(&ToolErrorContext {
                        tool: &call.name,
                        arguments,
                        iteration: self.iteration,
                        error: &error,
                    }),
                    None => text::tool_error_hint(&call.name, &error),
                };
                Message::tool_error(call.id.clone(), text)
            }
        };
        result.correlation_id = Some(correlation_id);
        (result, answer)
    }
}

impl<S: Sink> Turn<'_, S> {
    /// Passes a finished call's outcome through the agent's tool-result
    /// hooks, each given the last one's return.
    fn review_result(
        &self,
        call: &ToolCall,
        arguments: &str,
        correlation_id: &str,
        outcome: Outcome,
    ) -> Outcome {
        let hooks = &self.inner.hooks.on_tool_result;
        if hooks.is_empty() {
            return outcome;
        }
        let info = ToolCallInfo {
            session_key: self.key,
            call_id: &call.id,
            correlation_id,
            tool: &call.name,
            arguments,
            iteration: self.iteration,
        };
        hooks
            .iter()
            .fold(outcome, |outcome, hook| hook.on_tool_result(&info, outcome))
    }
}

/// What the loop detector made of the results checked after one arrival.
#[derive(Default)]
struct LoopCheck {
    /// Results that got a warning appended.
    warnings: u32,
    /// The run must stop.
    stop: Option<AgentError>,
}

/// How [`Turn::begin`] left a call.
pub(super) enum Begun {
    /// Started; its result comes later. Also returned for an index past
    /// the request's calls, which cannot happen: waves only hold indices
    /// below the scheduled count, and slots grow on demand.
    Running,
    /// Answered without running: unknown tool, refused by the gate.
    Refused(Message),
    /// Has its result: a speculation that already finished, or the words of
    /// the person asked.
    Finished(Message, Answer),
    /// Waits for a human; asked once no other prompt is open.
    Asking(Ask),
    /// Left without a result until a resume decides it.
    Deferred,
    /// A human approved it: starts when the parallel cap has room.
    Approved,
}

/// The loop check's progress through a wave, and why it stopped the run.
struct WaveState<I: Iterator<Item = usize>> {
    /// The calls not yet past the detector, in call order.
    unchecked: Peekable<I>,
    stopped: Option<AgentError>,
}

/// The calls of a wave that wait on a human.
#[derive(Default)]
struct People<'a> {
    /// Waiting for their prompt, in call order.
    queued: VecDeque<(usize, Ask)>,
    /// The prompt open now.
    prompt: Option<Prompt<'a>>,
    /// Approved, waiting for room under the parallel cap.
    approved: VecDeque<usize>,
}

/// What [`Turn::next_arrival`] brought.
enum Arrival {
    /// Nothing is running and no prompt is open.
    Done,
    /// A call finished.
    Finished(usize, Outcome),
    /// The prompt was answered; `None` when it timed out.
    Decided(usize, Ask, Option<crate::approval::Decision>),
}

/// Where the results of one turn go: right after the request, in call
/// order among the results recorded so far.
pub(super) struct Answers {
    pub(super) request: usize,
    /// Per call: whether it has a result, and whether the tool ran for it.
    done: Vec<Answer>,
    /// `(leader, follower)`: the follower repeats the leader's gated call
    /// and gets a copy of its result.
    followers: Vec<(usize, usize)>,
    /// Calls left waiting on a deferred approval.
    pub(super) deferred: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Answer {
    #[default]
    Pending,
    /// Answered without running the tool.
    Refused,
    /// Answered by the tool.
    Ran,
    /// Answered by the tool with "not yet"
    /// ([`pending`](ToolOutput::pending)): asking again is no loop.
    Unfinished,
    /// Left without a result in this run: it waits on a deferred approval,
    /// or repeats a call that does.
    Deferred,
}

impl Answer {
    const fn has_result(self) -> bool {
        matches!(self, Self::Refused | Self::Ran | Self::Unfinished)
    }
}

impl Answers {
    fn new(request: usize, len: usize) -> Self {
        Self {
            request,
            done: vec![Answer::Pending; len],
            followers: Vec::new(),
            deferred: 0,
        }
    }

    /// A turn some of whose calls already have results in `history`, which
    /// sit right after the request in call order.
    pub(super) fn seeded(history: &[Message], request: usize, len: usize) -> Self {
        let mut answers = Self::new(request, len);
        let results = history.get(request + 1..).unwrap_or_default();
        for (index, done) in answers.done.iter_mut().enumerate() {
            let answered = call_at(history, request, index).is_some_and(|c| {
                results
                    .iter()
                    .any(|m| m.tool_call_id.as_deref() == Some(&c.id))
            });
            if answered {
                *done = Answer::Refused;
            }
        }
        answers
    }

    /// Whether no call has a result yet.
    pub(super) fn untouched(&self) -> bool {
        !self.done.iter().any(|a| a.has_result())
    }

    pub(super) fn is_pending(&self, index: usize) -> bool {
        self.done.get(index) == Some(&Answer::Pending)
    }

    /// Leaves call `index`, and the calls that repeat it, waiting on a
    /// deferred approval: no result in this run.
    pub(super) fn defer(&mut self, index: usize) {
        self.deferred += 1;
        let followers = self
            .followers
            .iter()
            .filter(|&&(leader, _)| leader == index);
        for &(_, call) in followers.chain([&(index, index)]) {
            if let Some(done) = self.done.get_mut(call) {
                *done = Answer::Deferred;
            }
        }
    }

    fn is_deferred(&self, index: usize) -> bool {
        self.done.get(index) == Some(&Answer::Deferred)
    }

    /// Answers call `follower` with a copy of call `leader`'s result once
    /// it has one.
    pub(super) fn follow(&mut self, leader: usize, follower: usize) {
        self.followers.push((leader, follower));
    }

    /// Puts the result of call `index` in place, and a copy for each call
    /// that repeats it. `answer` says whether the tool produced it, which
    /// is what the loop detector watches; a copy is never checked.
    fn record(
        &mut self,
        history: &mut Vec<Message>,
        index: usize,
        result: Message,
        answer: Answer,
    ) {
        let copies: Vec<(usize, String)> = self
            .followers
            .iter()
            .filter(|&&(leader, _)| leader == index)
            .filter_map(|&(_, f)| Some((f, call_at(history, self.request, f)?.id.clone())))
            .collect();
        for (follower, id) in copies {
            let mut copy = result.clone();
            copy.tool_call_id = Some(id);
            self.put(history, follower, copy, Answer::Refused);
        }
        self.put(history, index, result, answer);
    }

    fn put(&mut self, history: &mut Vec<Message>, index: usize, result: Message, answer: Answer) {
        let at = self.slot(index).min(history.len());
        if let Some(done) = self.done.get_mut(index) {
            *done = answer;
        }
        history.insert(at, result);
    }

    /// Where call `index`'s result is (or goes): after the request and
    /// the results of the calls before it.
    fn slot(&self, index: usize) -> usize {
        let before = self
            .done
            .get(..index)
            .map_or(0, |d| d.iter().filter(|a| a.has_result()).count());
        self.request + 1 + before
    }

    /// Where call `index`'s result is, once it has one.
    fn position(&self, index: usize) -> Option<usize> {
        self.done.get(index)?.has_result().then(|| self.slot(index))
    }

    fn ran(&self, index: usize) -> bool {
        self.done.get(index) == Some(&Answer::Ran)
    }

    /// Answers every call still without a result with `reason`.
    fn seal(&mut self, history: &mut Vec<Message>, reason: &str) {
        for index in 0..self.done.len() {
            if self.done.get(index).is_some_and(|a| a.has_result()) {
                continue;
            }
            let Some(id) = call_at(history, self.request, index).map(|c| c.id.clone()) else {
                continue;
            };
            let result = Message::tool_error(id, reason);
            self.record(history, index, result, Answer::Refused);
        }
    }
}

/// The arguments `call` of the request runs with: its references replaced
/// by the results so far.
pub(super) fn resolved<'c>(
    history: &[Message],
    request: usize,
    call: &'c ToolCall,
) -> Result<Cow<'c, str>, chain::UnknownReference> {
    if !chain::has_refs(&call.arguments) {
        return Ok(Cow::Borrowed(&call.arguments));
    }
    chain::substitute(&call.arguments, |id| result_of(history, request, id)).map(Cow::Owned)
}

/// The output of the request's call `id`, if it succeeded.
pub(super) fn result_of<'h>(history: &'h [Message], request: usize, id: &str) -> Option<&'h str> {
    history
        .get(request + 1..)?
        .iter()
        .find(|m| !m.is_error && m.tool_call_id.as_deref() == Some(id))
        .map(|m| m.content.as_str())
}

fn unit(tool: String, degradation: suada_tools::Degradation) -> ToolDegradation {
    ToolDegradation {
        tool,
        reason: degradation.reason,
        artifacts: degradation.artifacts,
        unreliable: degradation.unreliable,
    }
}

/// The error a panicking tool call ends with, carrying the panic message
/// when it is a string (as `panic!` with a format makes it).
fn panicked(payload: &(dyn Any + Send)) -> ToolError {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    ToolError::other(match message {
        Some(message) => format!("tool panicked: {message}"),
        None => "tool panicked".to_owned(),
    })
}

/// Call `index` of the request at `history[request]`.
pub(super) fn call_at(history: &[Message], request: usize, index: usize) -> Option<&ToolCall> {
    history.get(request)?.tool_calls.get(index)
}

/// Whether `count` has reached `cap`; no cap is never reached.
fn exceeds(cap: Option<NonZeroUsize>, count: usize) -> bool {
    cap.is_some_and(|cap| count >= cap.get())
}

/// The arguments as a JSON value. Empty text means no arguments: some
/// providers stream `""` for a parameterless call. A parse error is shown
/// to the model in full, since it is the model's to fix.
fn parse_arguments(arguments: &str) -> Result<Box<RawValue>, ToolError> {
    let text = if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    };
    serde_json::from_str(text)
        .map_err(|err| ToolError::user(format!("arguments are not valid JSON: {err}")))
}

/// 16 hex digits: a per-dispatch correlation ID or an approval ID, unique
/// even when a provider reuses call IDs.
pub(super) fn random_id() -> String {
    format!("{:016x}", fastrand::u64(..))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_arguments_read_as_an_empty_object() {
        assert_eq!(parse_arguments(" ").unwrap().get(), "{}");
        assert_eq!(parse_arguments(r#"{"a":1}"#).unwrap().get(), r#"{"a":1}"#);
        let err = parse_arguments("{oops").unwrap_err();
        assert_eq!(
            err.to_string(),
            "arguments are not valid JSON: key must be a string at line 1 column 2"
        );
    }

    #[test]
    fn correlation_ids_are_sixteen_hex_digits() {
        let id = random_id();
        assert_eq!(id.len(), 16);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    }

    #[test]
    fn results_land_in_call_order_whatever_order_they_finish_in() {
        let mut history = vec![
            Message::user("go"),
            Message::assistant(""),
            Message::tool_error("c4", "dropped"),
        ];
        let mut answers = Answers::new(1, 3);
        let result = |id: &str| Message::tool_result(id, id);
        answers.record(&mut history, 2, result("c3"), Answer::Ran);
        answers.record(&mut history, 0, result("c1"), Answer::Refused);
        assert_eq!(answers.position(1), None);
        answers.record(&mut history, 1, result("c2"), Answer::Ran);
        assert_eq!(answers.position(1), Some(3));
        assert!(answers.ran(1) && !answers.ran(0));
        let ids: Vec<_> = history
            .iter()
            .filter_map(|m| m.tool_call_id.as_deref())
            .collect();
        assert_eq!(ids, ["c1", "c2", "c3", "c4"]);
    }

    #[test]
    fn no_cap_is_never_reached() {
        assert!(!exceeds(None, usize::MAX));
        assert!(exceeds(NonZeroUsize::new(2), 2));
        assert!(!exceeds(NonZeroUsize::new(2), 1));
    }
}
