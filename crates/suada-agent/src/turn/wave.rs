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

use super::Turn;
use super::chain;
use crate::anti_loop::Verdict;
use crate::error::AgentError;
use crate::hint::ToolErrorContext;
use crate::sink::Sink;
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
        outcome: Option<Outcome>,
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
    fn arguments<'c>(&'c self, index: usize, call: &'c ToolCall) -> &'c str {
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
    ) {
        self.running.push(Box::pin(async move {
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
            (index, outcome)
        }));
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
                ..
            } => {
                *slot = Slot::Speculated {
                    tool,
                    correlation_id,
                    outcome: Some(outcome),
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
        let correlation_id = new_correlation_id();
        // No progress sink: nobody has been told about this call yet.
        let cx = ToolCx::new(correlation_id.as_str());
        dispatch.start(index, tool, parse_arguments(&call.arguments), cx);
        if let Some(slot) = dispatch.slot_mut(index) {
            *slot = Slot::Speculated {
                tool: call.name.clone(),
                correlation_id,
                outcome: None,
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
        reply: LlmResult,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<usize, AgentError> {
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
        let result = self
            .run_waves(history, &mut answers, scheduled, dispatch)
            .await;
        if let Err(AgentError::LoopDetected { .. }) = &result {
            answers.seal(history, text::LOOP_ABORTED);
            self.save(history).await?;
            let discarded = mem::take(dispatch).discard();
            self.degraded.extend(discarded);
        }
        result.map(|()| scheduled)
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
            return self
                .run_wave(history, answers, 0..scheduled, dispatch)
                .await;
        }
        for wave in self.plan_waves(history, request, scheduled).await {
            let wave = self.resolve_refs(history, answers, wave, dispatch).await?;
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
        // The calls not yet past the detector, in call order.
        let mut unchecked = wave.clone().peekable();
        let mut pending = wave.peekable();
        let mut stopped: Option<AgentError> = None;
        loop {
            while let Some(&next) = pending.peek() {
                if stopped.is_some() && !dispatch.is_speculated(next) {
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
                let (result, answer) = match self.begin(history, request, next, dispatch).await {
                    Begun::Running => continue,
                    Begun::Refused(result) => (result, Answer::Refused),
                    Begun::Finished(result) => (result, Answer::Ran),
                };
                answers.record(history, next, result, answer);
                self.settle(history, answers, &mut unchecked, &mut stopped)
                    .await?;
            }
            let Some((index, outcome)) = dispatch.running.next().await else {
                return stopped.map_or(Ok(()), Err);
            };
            self.record_finished(history, answers, dispatch, index, outcome)
                .await;
            // Calls that finished while this one was recorded (or while the
            // last save ran) go into the same save: a slow store costs one
            // write per batch, not one per result.
            while let Some(Some((index, outcome))) = dispatch.running.next().now_or_never() {
                self.record_finished(history, answers, dispatch, index, outcome)
                    .await;
            }
            self.settle(history, answers, &mut unchecked, &mut stopped)
                .await?;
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
        let result = self
            .conclude(call, arguments, correlation_id, outcome)
            .await;
        answers.record(history, index, result, Answer::Ran);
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
        // Stops at the first call still waiting for its result.
        while let Some((index, at)) = unchecked
            .peek()
            .and_then(|&index| Some((index, answers.position(index)?)))
        {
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
            outcome,
            ..
        } = mem::take(slot)
        {
            // A speculated call has no references: its arguments are final.
            self.announce(call, &call.arguments, &correlation_id, true)
                .await;
            let message = text::reusing_speculative(&call.name);
            self.sink.emit(ThoughtEvent { message }.into()).await;
            if let Some(outcome) = outcome {
                let result = self
                    .conclude(call, &call.arguments, correlation_id, outcome)
                    .await;
                return Begun::Finished(result);
            }
            dispatch.set_slot(index, Slot::Started { correlation_id });
            return Begun::Running;
        }

        let inner = self.inner;
        let Some(tool) = inner.tools.get(&call.name) else {
            let message = text::tool_not_found(&call.name);
            let result = Message::tool_error(call.id.clone(), message.clone());
            self.sink.emit(ThoughtEvent { message }.into()).await;
            return Begun::Refused(result);
        };
        if tool.descriptor().requires_confirmation {
            return Begun::Refused(self.refuse_unconfirmed(call).await);
        }
        let correlation_id = new_correlation_id();
        let arguments = dispatch.arguments(index, call);
        self.announce(call, arguments, &correlation_id, false).await;
        let args = parse_arguments(arguments);
        let mut cx = ToolCx::new(correlation_id.as_str());
        if let Some(progress) = self.sink.progress(&call.name) {
            cx = cx.with_progress(progress);
        }
        dispatch.start(index, tool, args, cx);
        dispatch.set_slot(index, Slot::Started { correlation_id });
        Begun::Running
    }

    /// Announces `call`, running with `arguments` (its references
    /// resolved; the history keeps the model's text).
    async fn announce(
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
    /// `DegradedEvent`.
    async fn conclude(
        &mut self,
        call: &ToolCall,
        arguments: &str,
        correlation_id: String,
        outcome: Outcome,
    ) -> Message {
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
        result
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
enum Begun {
    /// Started; its result comes later. Also returned for an index past
    /// the request's calls, which cannot happen: waves only hold indices
    /// below the scheduled count, and slots grow on demand.
    Running,
    /// Answered without running: unknown tool, or no way to approve it.
    Refused(Message),
    /// A speculation that already finished.
    Finished(Message),
}

/// Where the results of one turn go: right after the request, in call
/// order among the results recorded so far.
struct Answers {
    request: usize,
    /// Per call: whether it has a result, and whether the tool ran for it.
    done: Vec<Answer>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Answer {
    #[default]
    Pending,
    /// Answered without running the tool.
    Refused,
    /// Answered by the tool.
    Ran,
}

impl Answers {
    fn new(request: usize, len: usize) -> Self {
        Self {
            request,
            done: vec![Answer::Pending; len],
        }
    }

    /// Puts the result of call `index` in place. `answer` says whether
    /// the tool produced it, which is what the loop detector watches.
    fn record(
        &mut self,
        history: &mut Vec<Message>,
        index: usize,
        result: Message,
        answer: Answer,
    ) {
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
            .map_or(0, |d| d.iter().filter(|&&a| a != Answer::Pending).count());
        self.request + 1 + before
    }

    /// Where call `index`'s result is, once it has one.
    fn position(&self, index: usize) -> Option<usize> {
        (self.done.get(index)? != &Answer::Pending).then(|| self.slot(index))
    }

    fn ran(&self, index: usize) -> bool {
        self.done.get(index) == Some(&Answer::Ran)
    }

    /// Answers every call still without a result with `reason`.
    fn seal(&mut self, history: &mut Vec<Message>, reason: &str) {
        for index in 0..self.done.len() {
            if self.done.get(index) != Some(&Answer::Pending) {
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

/// The output of the request's call `id`, if it succeeded.
fn result_of<'h>(history: &'h [Message], request: usize, id: &str) -> Option<&'h str> {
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

/// Call `index` of the request at `history[request]`.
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

fn call_at(history: &[Message], request: usize, index: usize) -> Option<&ToolCall> {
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

/// A per-dispatch correlation ID: 16 hex digits, unique even when a
/// provider reuses call IDs.
fn new_correlation_id() -> String {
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
        let id = new_correlation_id();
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
