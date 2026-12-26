//! Where a run's events go: a [`RunStream`] for streaming consumers, or a
//! text buffer for [`Agent::answer`](crate::Agent::answer).
//!
//! The stream is pull-driven and spawns nothing. Polling it polls the run
//! itself; each event the run emits is parked in a queue and the run
//! yields, so the consumer receives it before the run continues. That gives
//! backpressure for free and makes dropping the stream cancel the run: the
//! run is a future the stream owns.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::{fmt, mem};

use futures_core::Stream;
use suada_core::BoxFuture;
use suada_core::event::{Event, EventKind};
use suada_tools::EventSink;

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

    /// Where running tools put their own events, or `None` when nobody
    /// listens.
    fn events(&self) -> Option<Arc<dyn EventSink>>;

    /// The reply so far was not the last after all: the run goes on.
    fn reply_superseded(&mut self) {}

    /// The reply just received calls tools, whether or not any will run.
    fn reply_called_tools(&mut self) {}
}

/// Shows every event to the agent's event hooks before passing it on. An
/// agent without event hooks pays one branch per event.
pub(crate) struct Observed<'a, S> {
    pub(crate) sink: S,
    hooks: &'a Arc<[Box<dyn EventHook>]>,
    session_key: &'a Arc<str>,
}

impl<'a, S> Observed<'a, S> {
    pub(crate) const fn new(
        sink: S,
        hooks: &'a Arc<[Box<dyn EventHook>]>,
        session_key: &'a Arc<str>,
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

    fn events(&self) -> Option<Arc<dyn EventSink>> {
        let inner = self.sink.events();
        if self.hooks.is_empty() {
            return inner;
        }
        Some(Arc::new(ObservedEvents {
            inner,
            hooks: Arc::clone(self.hooks),
            session_key: Arc::clone(self.session_key),
        }))
    }

    fn reply_superseded(&mut self) {
        self.sink.reply_superseded();
    }

    fn reply_called_tools(&mut self) {
        self.sink.reply_called_tools();
    }
}

/// Shows a tool's events to the event hooks, then passes them on (to the
/// stream, if there is one).
struct ObservedEvents {
    inner: Option<Arc<dyn EventSink>>,
    hooks: Arc<[Box<dyn EventHook>]>,
    session_key: Arc<str>,
}

impl EventSink for ObservedEvents {
    fn offer(&self, ev: Event) {
        observe(&self.hooks, &self.session_key, &ev);
        if let Some(inner) = &self.inner {
            inner.offer(ev);
        }
    }

    fn push(&self, ev: Event) -> Option<u64> {
        observe(&self.hooks, &self.session_key, &ev);
        self.inner.as_ref()?.push(ev)
    }

    fn poll_taken(&self, ticket: u64, cx: &mut Context<'_>) -> Poll<()> {
        self.inner
            .as_ref()
            .map_or(Poll::Ready(()), |inner| inner.poll_taken(ticket, cx))
    }
}

/// Keeps back the events of a call started before it was announced.
///
/// It does not make the call wait, which would hold a parallel slot the
/// calls announced before it may need. So the events are unbounded, save by
/// what a read-only call emits while one reply streams.
pub(crate) struct Held {
    up: Arc<dyn EventSink>,
    state: Mutex<HeldState>,
}

enum HeldState {
    Holding(Vec<Event>),
    Open,
    /// The call was discarded: nobody will hear of it.
    Discarded,
}

impl Held {
    fn lock(&self) -> MutexGuard<'_, HeldState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl EventSink for Held {
    fn offer(&self, ev: Event) {
        if matches!(*self.lock(), HeldState::Open) {
            self.up.offer(ev);
        }
    }

    fn push(&self, ev: Event) -> Option<u64> {
        match &mut *self.lock() {
            HeldState::Holding(events) => {
                events.push(ev);
                return None;
            }
            HeldState::Discarded => return None,
            HeldState::Open => {}
        }
        self.up.push(ev)
    }

    fn poll_taken(&self, ticket: u64, cx: &mut Context<'_>) -> Poll<()> {
        self.up.poll_taken(ticket, cx)
    }
}

/// The loop's end of [`Held`]. Dropped unopened, it discards the events.
pub(crate) struct Hold(Arc<Held>);

impl Hold {
    pub(crate) fn new(up: Arc<dyn EventSink>) -> Self {
        Self(Arc::new(Held {
            up,
            state: Mutex::new(HeldState::Holding(Vec::new())),
        }))
    }

    pub(crate) fn events(&self) -> Arc<dyn EventSink> {
        Arc::clone(&self.0) as Arc<dyn EventSink>
    }

    /// The call is announced: passes on what it emitted, and from now on
    /// everything at once.
    pub(crate) fn open(self) {
        loop {
            let events = match &mut *self.0.lock() {
                HeldState::Holding(events) if !events.is_empty() => mem::take(events),
                state => {
                    *state = HeldState::Open;
                    return;
                }
            };
            // Unlocked: an event hook may run anything. One pushed meanwhile
            // is held, so it goes after these.
            for ev in events {
                self.0.up.push(ev);
            }
        }
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        if let HeldState::Holding(_) = *state {
            *state = HeldState::Discarded;
        }
    }
}

/// The events of one run, in order. Ends after the run's own
/// [`DoneEvent`](suada_core::event::DoneEvent) or
/// [`ErrorEvent`](suada_core::event::ErrorEvent): one whose
/// [`source`](suada_core::event::Event::source) is `None`. A
/// [`SubAgent`](crate::SubAgent)'s arrive tagged, in the middle of the run.
///
/// Dropping it cancels the run at its current step. Everything up to the
/// last completed step is already saved, and the next run on the session
/// answers an interrupted tool call with an error result.
#[must_use = "a run does nothing until its stream is polled"]
pub struct RunStream {
    run: Option<BoxFuture<'static, ()>>,
    queue: Arc<Queue>,
    /// Events still to take of those queued when the run was last polled.
    batch: usize,
}

impl RunStream {
    /// Wraps a run whose events go into `queue`.
    pub(crate) fn new(run: BoxFuture<'static, ()>, queue: Arc<Queue>) -> Self {
        Self {
            run: Some(run),
            queue,
            batch: 0,
        }
    }
}

/// Releases tools that run on tasks of their own and wait for this
/// consumer to take an event.
impl Drop for RunStream {
    fn drop(&mut self) {
        self.queue.close();
    }
}

impl Stream for RunStream {
    type Item = Event;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Event>> {
        let this = self.get_mut();
        loop {
            let Some(run) = this.run.as_mut() else {
                // Closed: what is left, then the end.
                return Poll::Ready(this.queue.pop());
            };
            // All that was there when the run yielded, before it goes on;
            // but not what came since, or a tool reporting from a task of
            // its own as fast as the consumer reads would stop the run.
            if this.batch > 0 {
                this.batch -= 1;
                if let Some(ev) = this.queue.pop() {
                    return Poll::Ready(Some(ev));
                }
            }
            this.queue.caught_up(cx.waker());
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
            let (ev, left) = this.queue.pop_batch();
            this.batch = left;
            return ev.map_or(Poll::Pending, |ev| Poll::Ready(Some(ev)));
        }
    }
}

impl fmt::Debug for RunStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the run is an opaque future.
        f.debug_struct("RunStream")
            .field("running", &self.run.is_some())
            .field("batch", &self.batch)
            .field("queued", &self.queue.lock().events.len())
            .finish()
    }
}

/// Events waiting for the consumer, plus the waker to call when one arrives
/// from outside the run's own poll (a tool working on another task). Tools
/// write into it directly, as the run's [`EventSink`].
pub(crate) struct Queue {
    /// Whether thoughts are delivered; they are dropped otherwise.
    emit_thoughts: bool,
    state: Mutex<QueueState>,
}

#[derive(Default)]
struct QueueState {
    events: VecDeque<Event>,
    waker: Option<Waker>,
    /// How many events the consumer has taken. The ticket of an event is
    /// its count.
    taken: u64,
    /// Tools waiting for the consumer to take the event under a ticket.
    waiting: Vec<(u64, Waker)>,
    /// The run has ended; outside pushes are dropped.
    closed: bool,
}

impl QueueState {
    fn pop(&mut self) -> Option<Event> {
        let ev = self.events.pop_front()?;
        self.taken += 1;
        Some(ev)
    }
}

impl Queue {
    pub(crate) fn new(emit_thoughts: bool) -> Self {
        Self {
            emit_thoughts,
            state: Mutex::default(),
        }
    }

    /// Whether the consumer wants `ev`.
    fn wants(&self, ev: &Event) -> bool {
        self.emit_thoughts || !matches!(ev.kind, EventKind::Thought(_))
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        // Each critical section is one queue operation; a panic cannot leave
        // it half-done.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn pop(&self) -> Option<Event> {
        self.lock().pop()
    }

    /// Takes the next event, and tells how many are left.
    fn pop_batch(&self) -> (Option<Event>, usize) {
        let mut state = self.lock();
        (state.pop(), state.events.len())
    }

    /// The consumer has come back for more: remembers `waker` for an
    /// outside push, and lets the tools go on whose event it has taken.
    fn caught_up(&self, waker: &Waker) {
        let mut state = self.lock();
        if !state.waker.as_ref().is_some_and(|w| w.will_wake(waker)) {
            state.waker = Some(waker.clone());
        }
        if !state.waiting.is_empty() {
            Self::release(state);
        }
    }

    /// Out of line, as it runs only after a tool emitted.
    #[cold]
    fn release(mut state: MutexGuard<'_, QueueState>) {
        let taken = state.taken;
        let ready: Vec<_> = state.waiting.extract_if(.., |(t, _)| *t <= taken).collect();
        // After unlocking: a waker may run anything.
        drop(state);
        for (_, waker) in ready {
            waker.wake();
        }
    }

    /// Queues an event from the run's own poll: the stream picks it up when
    /// the run yields, so nobody needs waking.
    fn push_own(&self, ev: Event) {
        self.lock().events.push_back(ev);
    }

    /// Stops accepting outside pushes and releases who waits on one.
    fn close(&self) {
        let released = {
            let mut state = self.lock();
            state.closed = true;
            mem::take(&mut state.waiting)
        };
        for (_, waker) in released {
            waker.wake();
        }
    }

    /// Queues an event from outside the run's poll and wakes the consumer.
    /// Drops it if the run has ended or `backlog` events are queued;
    /// returns its ticket otherwise.
    fn push_outside(&self, ev: Event, backlog: usize) -> Option<u64> {
        if !self.wants(&ev) {
            return None;
        }
        let (ticket, waker) = {
            let mut state = self.lock();
            if state.closed || state.events.len() >= backlog {
                return None;
            }
            state.events.push_back(ev);
            let queued = u64::try_from(state.events.len()).unwrap_or(u64::MAX);
            (state.taken.saturating_add(queued), state.waker.take())
        };
        if let Some(waker) = waker {
            waker.wake();
        }
        Some(ticket)
    }
}

impl EventSink for Queue {
    fn offer(&self, ev: Event) {
        // Lossy: nobody waits for it.
        let _ = self.push_outside(ev, PROGRESS_BACKLOG);
    }

    /// Never refused: each caller waits for its event to be taken before
    /// its next one, so the queue holds at most one per caller.
    fn push(&self, ev: Event) -> Option<u64> {
        self.push_outside(ev, usize::MAX)
    }

    fn poll_taken(&self, ticket: u64, cx: &mut Context<'_>) -> Poll<()> {
        let mut state = self.lock();
        if state.closed || state.taken >= ticket {
            return Poll::Ready(());
        }
        match state.waiting.iter_mut().find(|(t, _)| *t == ticket) {
            Some((_, waker)) => waker.clone_from(cx.waker()),
            None => state.waiting.push((ticket, cx.waker().clone())),
        }
        Poll::Pending
    }
}

/// Feeds a [`RunStream`].
pub(crate) struct StreamSink {
    queue: Arc<Queue>,
}

impl StreamSink {
    pub(crate) const fn new(queue: Arc<Queue>) -> Self {
        Self { queue }
    }
}

impl StreamSink {
    /// Queues `ev` unless thoughts are off and it is one. Returns whether
    /// it was queued, in which case the run must yield for the consumer.
    fn enqueue(&self, ev: Event) -> bool {
        let wanted = self.queue.wants(&ev);
        if wanted {
            self.queue.push_own(ev);
        }
        wanted
    }
}

impl Sink for StreamSink {
    async fn deliver(&mut self, ev: Event) {
        if self.enqueue(ev) {
            YieldOnce(false).await;
        }
    }

    fn events(&self) -> Option<Arc<dyn EventSink>> {
        Some(Arc::clone(&self.queue) as Arc<dyn EventSink>)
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
    /// The last whole answer the run went on after, told more.
    pub(crate) superseded: Option<String>,
}

impl AnswerSink {
    /// Takes in one event of the run's own (untagged).
    pub(crate) fn absorb(&mut self, kind: EventKind) {
        match kind {
            EventKind::Content(c) if self.stale || self.text.is_empty() => {
                self.text = c.text;
                self.stale = false;
            }
            EventKind::Content(c) => self.append(&c.text),
            EventKind::Reflected(r) => self.text = r.text,
            _ => {}
        }
    }

    /// Adds a piece of the response under way.
    pub(crate) fn append(&mut self, text: &str) {
        if std::mem::take(&mut self.stale) {
            self.text.clear();
        }
        self.text.push_str(text);
    }
}

impl Sink for AnswerSink {
    fn deliver(&mut self, ev: Event) -> impl Future<Output = ()> + Send {
        // Tagged events are drafts, never the answer.
        if ev.source.is_none() {
            self.absorb(ev.kind);
        }
        std::future::ready(())
    }

    fn events(&self) -> Option<Arc<dyn EventSink>> {
        None
    }

    fn reply_superseded(&mut self) {
        let answer = std::mem::take(&mut self.text);
        if !answer.is_empty() {
            self.superseded = Some(answer);
        }
    }

    /// Its text was not the answer. Not told by the `ToolCall` event: a
    /// call that is denied, or of a tool that does not exist, has none.
    fn reply_called_tools(&mut self) {
        self.stale = true;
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
        let queue = Arc::new(Queue::new(true));
        let mut sink = StreamSink::new(Arc::clone(&queue));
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
        let queue = Arc::new(Queue::new(true));
        let mut sink = StreamSink::new(Arc::clone(&queue));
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
        let queue = Arc::new(Queue::new(false));
        let mut sink = StreamSink::new(Arc::clone(&queue));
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
        let queue = Queue::new(true);
        queue.caught_up(&waker);
        for _ in 0..PROGRESS_BACKLOG + 5 {
            queue.offer(content("50%").into());
        }
        assert!(flag.0.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(queue.lock().events.len(), PROGRESS_BACKLOG);
    }

    #[test]
    fn progress_after_the_run_ends_is_dropped() {
        let queue = Arc::new(Queue::new(true));
        let outside = Arc::clone(&queue);
        let mut sink = StreamSink::new(Arc::clone(&queue));
        let run = async move {
            sink.emit(content("done")).await;
        };
        let mut stream = RunStream::new(Box::pin(run), queue);
        let first = futures_executor::block_on(stream.next());
        assert!(first.is_some());
        assert!(futures_executor::block_on(stream.next()).is_none());
        outside.offer(content("late").into());
        outside.push(content("late").into());
        assert!(futures_executor::block_on(stream.next()).is_none());
        assert!(outside.lock().events.is_empty());
    }

    /// A tool on a task of its own, reporting as fast as the consumer
    /// reads: neither the run nor another tool's event may wait for it to
    /// stop.
    #[test]
    fn a_flood_of_progress_stops_neither_the_run_nor_an_emit() {
        let queue = Arc::new(Queue::new(true));
        let flood = Arc::clone(&queue);
        let cx = suada_tools::ToolCx::new("c").with_events(Arc::clone(&queue) as _);
        let run = async move {
            for _ in 0..3 {
                cx.emit(content("mine")).await;
            }
        };
        let mut stream = RunStream::new(Box::pin(run), queue);
        let mut reads = 0;
        loop {
            flood.offer(content("50%").into());
            flood.offer(content("51%").into());
            if futures_executor::block_on(stream.next()).is_none() {
                break;
            }
            reads += 1;
            assert!(reads < 1000, "the run is not polled");
        }
    }

    #[test]
    fn held_events_pass_in_order_once_opened_and_go_nowhere_if_dropped() {
        let queue = Arc::new(Queue::new(true));
        let hold = Hold::new(Arc::clone(&queue) as _);
        let events = hold.events();
        assert_eq!(
            events.push(content("a").into()),
            None,
            "nothing to wait for"
        );
        events.push(content("b").into());
        assert!(queue.lock().events.is_empty());
        hold.open();
        assert_eq!(events.push(content("c").into()), Some(3));
        let texts: Vec<_> = std::iter::from_fn(|| queue.pop()).map(|e| e.kind).collect();
        assert_eq!(texts, ["a", "b", "c"].map(content));

        let hold = Hold::new(Arc::clone(&queue) as _);
        let events = hold.events();
        events.push(content("a").into());
        drop(hold);
        assert_eq!(events.push(content("b").into()), None);
        assert!(queue.lock().events.is_empty());
    }

    #[tokio::test]
    async fn a_pushed_event_waits_for_the_consumer_and_a_dropped_stream_releases_it() {
        let queue = Arc::new(Queue::new(true));
        let outside = Arc::clone(&queue);
        let mut stream = RunStream::new(Box::pin(std::future::pending()), queue);
        let cx = suada_tools::ToolCx::new("c").with_events(outside);
        let tool = tokio::spawn(async move {
            cx.emit(content("a")).await;
            cx.emit(content("b")).await;
        });
        for _ in 0..3 {
            tokio::task::yield_now().await;
        }
        assert_eq!(stream.queue.lock().events.len(), 1, "one at a time");
        assert!(stream.next().await.is_some());
        tokio::task::yield_now().await;
        assert!(!tool.is_finished(), "the second is not taken");
        drop(stream);
        tool.await.unwrap();
    }
}
