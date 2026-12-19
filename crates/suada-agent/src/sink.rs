//! Where a run's events go: a [`RunStream`] for streaming consumers, or a
//! text buffer for [`Agent::answer`](crate::Agent::answer).
//!
//! The stream is pull-driven and spawns nothing. Polling it polls the run
//! itself; each event the run emits is parked in a queue and the run
//! yields, so the consumer receives it before the run continues. That gives
//! backpressure for free and makes dropping the stream cancel the run: the
//! run is a future the stream owns.

use std::collections::VecDeque;
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};

use futures_core::Stream;
use suada_core::BoxFuture;
use suada_core::event::{Event, EventKind, ToolProgressEvent};
use suada_tools::ProgressSink;

use crate::hooks::{EventHook, observe};

/// Progress events queued beyond this many are dropped: progress is lossy,
/// and a tool reporting faster than the consumer reads must not grow memory.
const PROGRESS_BACKLOG: usize = 64;

/// Receives what a run emits. Implemented by the stream and the answer
/// buffer; the loop is generic over it, so neither pays for the other.
pub(crate) trait Sink: Send {
    /// Delivers one event. Resolves once the consumer may have seen it.
    fn deliver(&mut self, ev: Event) -> impl Future<Output = ()> + Send;

    /// Delivers an event the run produced.
    fn emit(&mut self, kind: EventKind) -> impl Future<Output = ()> + Send {
        self.deliver(Event::new(kind))
    }

    /// Delivers one event tagged with `source`: part of the run, but not
    /// its answer (a self-critique round's draft).
    fn emit_from(&mut self, source: &Arc<str>, kind: EventKind) -> impl Future<Output = ()> + Send {
        let mut ev = Event::new(kind);
        ev.source = Some(Arc::clone(source));
        self.deliver(ev)
    }

    /// A progress sink for one dispatch of `tool`, or `None` when nobody
    /// listens.
    fn progress(&self, tool: &str) -> Option<Arc<dyn ProgressSink>>;
}

/// Shows every event to the agent's event hooks before passing it on. An
/// agent without event hooks pays one branch per event.
pub(crate) struct Observed<'a, S> {
    pub(crate) sink: S,
    hooks: &'a Arc<[Box<dyn EventHook>]>,
    session_key: &'a str,
}

impl<'a, S> Observed<'a, S> {
    pub(crate) const fn new(
        sink: S,
        hooks: &'a Arc<[Box<dyn EventHook>]>,
        session_key: &'a str,
    ) -> Self {
        Self {
            sink,
            hooks,
            session_key,
        }
    }
}

impl<S: Sink> Sink for Observed<'_, S> {
    fn deliver(&mut self, ev: Event) -> impl Future<Output = ()> + Send {
        observe(self.hooks, self.session_key, &ev);
        self.sink.deliver(ev)
    }

    fn progress(&self, tool: &str) -> Option<Arc<dyn ProgressSink>> {
        let inner = self.sink.progress(tool);
        if self.hooks.is_empty() {
            return inner;
        }
        Some(Arc::new(ObservedProgress {
            inner,
            hooks: Arc::clone(self.hooks),
            session_key: self.session_key.to_owned(),
            tool: tool.to_owned(),
        }))
    }
}

/// Shows a tool's progress to the event hooks, then passes it on (to the
/// stream, if there is one).
struct ObservedProgress {
    inner: Option<Arc<dyn ProgressSink>>,
    hooks: Arc<[Box<dyn EventHook>]>,
    session_key: String,
    tool: String,
}

impl ProgressSink for ObservedProgress {
    fn report(&self, call_id: &str, message: &str) {
        let ev = Event::new(ToolProgressEvent {
            name: self.tool.clone(),
            tool_call_id: call_id.to_owned(),
            message: message.to_owned(),
        });
        observe(&self.hooks, &self.session_key, &ev);
        if let Some(inner) = &self.inner {
            inner.report(call_id, message);
        }
    }
}

/// The events of one run, in order. Ends after
/// [`DoneEvent`](suada_core::event::DoneEvent) or
/// [`ErrorEvent`](suada_core::event::ErrorEvent).
///
/// Dropping it cancels the run at its current step. Everything up to the
/// last completed step is already saved, and the next run on the session
/// answers an interrupted tool call with an error result.
#[must_use = "a run does nothing until its stream is polled"]
pub struct RunStream {
    run: Option<BoxFuture<'static, ()>>,
    queue: Arc<Queue>,
    finished: bool,
}

impl RunStream {
    /// Wraps a run whose events go into `queue`.
    pub(crate) fn new(run: BoxFuture<'static, ()>, queue: Arc<Queue>) -> Self {
        Self {
            run: Some(run),
            queue,
            finished: false,
        }
    }
}

impl Stream for RunStream {
    type Item = Event;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Event>> {
        let this = self.get_mut();
        loop {
            if this.finished {
                return Poll::Ready(None);
            }
            if let Some(ev) = this.queue.pop_or_register(cx.waker()) {
                return Poll::Ready(Some(ev));
            }
            let Some(run) = this.run.as_mut() else {
                this.finished = true;
                continue;
            };
            if run.as_mut().poll(cx).is_ready() {
                // Drop the finished run now: it holds the history and the
                // provider until then. Closing first keeps a straggling
                // progress report from landing after the terminal event.
                this.queue.close();
                this.run = None;
                continue;
            }
            // Pending either on real I/O (queue empty, waker registered) or
            // because the run just emitted and yielded.
            return this
                .queue
                .pop()
                .map_or(Poll::Pending, |ev| Poll::Ready(Some(ev)));
        }
    }
}

impl fmt::Debug for RunStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the run is an opaque future.
        f.debug_struct("RunStream")
            .field("running", &self.run.is_some())
            .field("finished", &self.finished)
            .field("queued", &self.queue.lock().events.len())
            .finish()
    }
}

/// Events waiting for the consumer, plus the waker to call when one arrives
/// from outside the run's own poll (a tool reporting progress from another
/// task).
#[derive(Default)]
pub(crate) struct Queue {
    state: Mutex<QueueState>,
}

#[derive(Default)]
struct QueueState {
    events: VecDeque<Event>,
    waker: Option<Waker>,
    /// The run has ended; outside pushes are dropped.
    closed: bool,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        // Each critical section is one queue operation; a panic cannot leave
        // it half-done.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes the next event, or remembers `waker` for an outside push.
    fn pop_or_register(&self, waker: &Waker) -> Option<Event> {
        let mut state = self.lock();
        let ev = state.events.pop_front();
        if ev.is_none() && !state.waker.as_ref().is_some_and(|w| w.will_wake(waker)) {
            state.waker = Some(waker.clone());
        }
        ev
    }

    fn pop(&self) -> Option<Event> {
        self.lock().events.pop_front()
    }

    /// Queues an event from the run's own poll: the stream picks it up when
    /// the run yields, so nobody needs waking.
    fn push(&self, ev: Event) {
        self.lock().events.push_back(ev);
    }

    /// Stops accepting outside pushes.
    fn close(&self) {
        self.lock().closed = true;
    }

    /// Queues an event from outside the run's poll and wakes the consumer.
    /// Drops it if the backlog is full or the run has ended.
    fn push_lossy(&self, ev: Event) {
        let waker = {
            let mut state = self.lock();
            if state.closed || state.events.len() >= PROGRESS_BACKLOG {
                return;
            }
            state.events.push_back(ev);
            state.waker.clone()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// Feeds a [`RunStream`].
pub(crate) struct StreamSink {
    queue: Arc<Queue>,
    emit_thoughts: bool,
}

impl StreamSink {
    pub(crate) const fn new(queue: Arc<Queue>, emit_thoughts: bool) -> Self {
        Self {
            queue,
            emit_thoughts,
        }
    }
}

impl StreamSink {
    /// Queues `ev` unless thoughts are off and it is one. Returns whether
    /// it was queued, in which case the run must yield for the consumer.
    fn enqueue(&self, ev: Event) -> bool {
        if !self.emit_thoughts && matches!(ev.kind, EventKind::Thought(_)) {
            return false;
        }
        self.queue.push(ev);
        true
    }
}

impl Sink for StreamSink {
    async fn deliver(&mut self, ev: Event) {
        if self.enqueue(ev) {
            YieldOnce(false).await;
        }
    }

    fn progress(&self, tool: &str) -> Option<Arc<dyn ProgressSink>> {
        Some(Arc::new(ProgressRelay {
            queue: Arc::clone(&self.queue),
            tool: tool.to_owned(),
        }))
    }
}

/// Returns `Pending` once without scheduling a wake-up.
///
/// Sound only under [`RunStream::poll_next`], which checks the queue after
/// every `Pending` from the run and returns the event this yield made room
/// for; the consumer's next poll resumes the run.
struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

/// Turns a tool's progress lines into [`ToolProgressEvent`]s.
struct ProgressRelay {
    queue: Arc<Queue>,
    tool: String,
}

impl ProgressSink for ProgressRelay {
    fn report(&self, call_id: &str, message: &str) {
        self.queue.push_lossy(Event::new(ToolProgressEvent {
            name: self.tool.clone(),
            tool_call_id: call_id.to_owned(),
            message: message.to_owned(),
        }));
    }
}

/// Collects the answer text for [`Agent::answer`](crate::Agent::answer):
/// the content of the run's last model response, replaced by an adopted
/// self-critique revision. Text a response streamed before calling tools
/// ("Let me look that up.") is not the answer: the next response's text
/// replaces it.
#[derive(Default)]
pub(crate) struct AnswerSink {
    pub(crate) text: String,
    /// The text so far belongs to a response that called tools.
    stale: bool,
}

impl Sink for AnswerSink {
    fn deliver(&mut self, ev: Event) -> impl Future<Output = ()> + Send {
        // Tagged events are drafts, never the answer.
        if ev.source.is_none() {
            match ev.kind {
                EventKind::Content(c) if self.stale || self.text.is_empty() => {
                    self.text = c.text;
                    self.stale = false;
                }
                EventKind::Content(c) => self.text.push_str(&c.text),
                EventKind::ToolCall(_) => self.stale = true,
                EventKind::Reflected(r) => self.text = r.text,
                _ => {}
            }
        }
        std::future::ready(())
    }

    fn progress(&self, _: &str) -> Option<Arc<dyn ProgressSink>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::task::Wake;

    use futures_util::StreamExt as _;
    use suada_core::event::ContentEvent;

    use super::*;

    fn content(text: &str) -> EventKind {
        ContentEvent { text: text.into() }.into()
    }

    #[test]
    fn events_arrive_one_per_poll_in_order() {
        let queue = Arc::new(Queue::default());
        let mut sink = StreamSink::new(Arc::clone(&queue), true);
        let run = async move {
            sink.emit(content("a")).await;
            sink.emit(content("b")).await;
        };
        let stream = RunStream::new(Box::pin(run), queue);
        let texts: Vec<String> = futures_executor::block_on(stream.collect::<Vec<_>>())
            .into_iter()
            .map(|ev| match ev.kind {
                EventKind::Content(c) => c.text,
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(texts, ["a", "b"]);
    }

    #[test]
    fn tagged_events_carry_their_source_and_stay_out_of_the_answer() {
        let queue = Arc::new(Queue::default());
        let mut sink = StreamSink::new(Arc::clone(&queue), true);
        let source: Arc<str> = "reflect:1".into();
        let run = async move { sink.emit_from(&source, content("draft")).await };
        let events =
            futures_executor::block_on(RunStream::new(Box::pin(run), queue).collect::<Vec<_>>());
        assert_eq!(events[0].source.as_deref(), Some("reflect:1"));

        let mut answer = AnswerSink::default();
        futures_executor::block_on(async {
            answer.emit(content("draft")).await;
            answer
                .emit_from(&"reflect:1".into(), content(" ignored"))
                .await;
            let reflected = suada_core::event::ReflectedEvent {
                text: "revised".into(),
                round: 1,
                score: None,
            };
            answer.emit(reflected.into()).await;
        });
        assert_eq!(answer.text, "revised");
    }

    #[test]
    fn thoughts_are_filtered_when_disabled() {
        let queue = Arc::new(Queue::default());
        let mut sink = StreamSink::new(Arc::clone(&queue), false);
        let run = async move {
            sink.emit(suada_core::event::ThoughtEvent::default().into())
                .await;
            sink.emit(content("a")).await;
        };
        let events =
            futures_executor::block_on(RunStream::new(Box::pin(run), queue).collect::<Vec<_>>());
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn outside_push_wakes_the_consumer_and_respects_the_backlog() {
        struct Flag(std::sync::atomic::AtomicBool);
        impl Wake for Flag {
            fn wake(self: Arc<Self>) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let flag = Arc::new(Flag(false.into()));
        let waker = Waker::from(Arc::clone(&flag));
        let queue = Queue::default();
        assert!(queue.pop_or_register(&waker).is_none());
        let relay = ProgressRelay {
            queue: Arc::new(queue),
            tool: "t".into(),
        };
        for _ in 0..PROGRESS_BACKLOG + 5 {
            relay.report("c1", "50%");
        }
        assert!(flag.0.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(relay.queue.lock().events.len(), PROGRESS_BACKLOG);
    }

    #[test]
    fn progress_after_the_run_ends_is_dropped() {
        let queue = Arc::new(Queue::default());
        let relay = ProgressRelay {
            queue: Arc::clone(&queue),
            tool: "t".into(),
        };
        let mut sink = StreamSink::new(Arc::clone(&queue), true);
        let run = async move {
            sink.emit(content("done")).await;
        };
        let mut stream = RunStream::new(Box::pin(run), queue);
        let first = futures_executor::block_on(stream.next());
        assert!(first.is_some());
        assert!(futures_executor::block_on(stream.next()).is_none());
        relay.report("c1", "late");
        assert!(futures_executor::block_on(stream.next()).is_none());
        assert!(relay.queue.lock().events.is_empty());
    }
}
