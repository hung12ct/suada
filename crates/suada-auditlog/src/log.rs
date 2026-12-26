//! [`AuditLog`]: the queue in front of a [`Sink`], and the task that
//! numbers, signs and writes what is in it.

use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use futures_util::FutureExt as _;
use opentelemetry::KeyValue;
use opentelemetry::metrics::{Counter, Histogram, Meter};
use tokio::sync::{Mutex, Semaphore, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::error::{Chain, Error, SinkError};
use crate::event::Event;
use crate::record::{Record, SigningKey, TraceLink, hex_into};
use crate::sink::Sink;

/// Records a write holds at most, and the bytes after which it takes no
/// more: collectors refuse messages over 4 MiB by default.
pub(crate) const MAX_BATCH: usize = 400;
pub(crate) const MAX_BATCH_BYTES: usize = 1024 * 1024;

/// An audit trail: events go in, and are numbered, signed and written to a
/// [`Sink`] in the order they came. Cheap to clone; clones share the trail.
///
/// [`record`](Self::record) returns once the event is stored;
/// [`offer`](Self::offer) only queues it. Both go through one queue, so
/// events recorded at the same time share a write.
///
/// [`close`](Self::close) it before the program ends, or what is still
/// queued may be lost.
#[derive(Clone)]
pub struct AuditLog {
    inner: Arc<Inner>,
}

struct Inner {
    queue: mpsc::Sender<Message>,
    key: Option<SigningKey>,
    health: Option<Health>,
    /// Ends with what [`AuditLog::flush`] was not told. A tokio mutex: it is
    /// held while the writer finishes, so that every `close` waits for it.
    writer: Mutex<Option<JoinHandle<Result<(), SinkError>>>>,
}

impl AuditLog {
    /// Starts configuring a log that writes to `sink`.
    pub fn builder(sink: impl Sink + 'static) -> AuditLogBuilder {
        AuditLogBuilder {
            sink: Box::new(sink),
            key: None,
            meter: None,
            capacity: 10_000,
            linger: Duration::from_secs(1),
        }
    }

    /// Stores `event`, returning once the sink has it. While the queue is
    /// full it waits for room.
    ///
    /// Dropped, it may or may not have been stored; a failure is then
    /// reported as for [`offer`](Self::offer).
    ///
    /// # Errors
    ///
    /// The event is invalid, the log is closed, or the sink failed.
    pub async fn record(&self, event: &Event) -> Result<(), Error> {
        let (stored, wait) = oneshot::channel();
        let pending = self.encode(event, Some(stored))?;
        self.inner
            .queue
            .send(Message::Write(pending))
            .await
            .map_err(|_| Error::Closed)?;
        // A writer that is gone was closed under it.
        wait.await.map_err(|_| Error::Closed)?.map_err(Error::Write)
    }

    /// Queues `event` without waiting. It is written within the
    /// [`linger`](AuditLogBuilder::linger); should that fail, the failure is
    /// logged through [`tracing`] and returned by the next
    /// [`flush`](Self::flush).
    ///
    /// # Errors
    ///
    /// The event is invalid, the log is closed, or the queue is full:
    /// then it is lost.
    pub fn offer(&self, event: &Event) -> Result<(), Error> {
        let pending = self.encode(event, None)?;
        let kind = pending.kind;
        self.inner
            .queue
            .try_send(Message::Write(pending))
            .map_err(|err| {
                self.inner.count(kind, "dropped", 1);
                match err {
                    mpsc::error::TrySendError::Full(_) => Error::QueueFull,
                    mpsc::error::TrySendError::Closed(_) => Error::Closed,
                }
            })
    }

    /// Waits until everything queued so far is stored, or given up on.
    ///
    /// # Errors
    ///
    /// [`Error::Write`] with the last failure to store an
    /// [offered](Self::offer) event since the last `flush`;
    /// [`Error::Closed`].
    pub async fn flush(&self) -> Result<(), Error> {
        let (done, wait) = oneshot::channel();
        self.inner
            .queue
            .send(Message::Flush(done))
            .await
            .map_err(|_| Error::Closed)?;
        wait.await.map_err(|_| Error::Closed)?.map_err(Error::Write)
    }

    /// Stores what is queued and stops: later events are refused with
    /// [`Error::Closed`]. Closing again waits for the first close, then does
    /// nothing. Dropped before it is done, it can be called again.
    ///
    /// # Errors
    ///
    /// As [`flush`](Self::flush).
    pub async fn close(&self) -> Result<(), Error> {
        let mut slot = self.inner.writer.lock().await;
        let Some(writer) = slot.as_mut() else {
            return Ok(());
        };
        // Fails only when the writer is gone, which the join tells.
        let _ = self.inner.queue.send(Message::Close).await;
        let ended = writer.await;
        *slot = None;
        match ended {
            Ok(result) => result.map_err(Error::Write),
            Err(err) => Err(Error::Write(SinkError::new(err))),
        }
    }

    /// The keyed fingerprint of `value`, when the log has a key; see
    /// [`SigningKey::fingerprint`].
    pub fn fingerprint(&self, value: &str) -> Option<String> {
        Some(self.inner.key.as_ref()?.fingerprint(value))
    }

    fn encode(
        &self,
        event: &Event,
        stored: Option<oneshot::Sender<Result<(), SinkError>>>,
    ) -> Result<Pending, Error> {
        let kind = event.action.kind();
        let (time, body) = event
            .encode(SystemTime::now())
            .inspect_err(|_| self.inner.count(kind, "invalid", 1))?;
        Ok(Pending {
            kind,
            event_name: event.action.event_name(),
            tenant_id: event.actor.tenant_id.clone(),
            time,
            body,
            trace: TraceLink::current(),
            stored,
        })
    }
}

impl Inner {
    fn count(&self, kind: &'static str, result: &'static str, n: u64) {
        if let Some(health) = &self.health {
            health.count(kind, result, n);
        }
    }
}

impl fmt::Debug for AuditLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the queue's own output is noise.
        f.debug_struct("AuditLog")
            .field("signed", &self.inner.key.is_some())
            .field("closed", &self.inner.queue.is_closed())
            .finish_non_exhaustive()
    }
}

/// Configures an [`AuditLog`].
#[must_use = "call `build`"]
pub struct AuditLogBuilder {
    sink: Box<dyn Sink>,
    key: Option<SigningKey>,
    meter: Option<Meter>,
    capacity: usize,
    linger: Duration,
}

impl AuditLogBuilder {
    /// Signs every record, and fingerprints tool arguments. Without a key
    /// records are only numbered: anyone can rewrite them.
    pub fn signing_key(mut self, key: SigningKey) -> Self {
        self.key = Some(key);
        self
    }

    /// Counts records in `meter`: `suada.audit.records` by `kind` and
    /// `result` (`stored`, `failed`, `invalid`, `dropped`), and times
    /// writes in `suada.audit.write.duration`. Alert on `failed` and
    /// `dropped`.
    pub fn meter(mut self, meter: Meter) -> Self {
        self.meter = Some(meter);
        self
    }

    /// Events that may wait to be written; 10 000 by default, at least 1.
    pub const fn capacity(mut self, events: usize) -> Self {
        self.capacity = events;
        self
    }

    /// How long an [offered](AuditLog::offer) event may wait for others to
    /// share its write; one second by default. A [recorded](AuditLog::record)
    /// one never waits.
    pub const fn linger(mut self, wait: Duration) -> Self {
        self.linger = wait;
        self
    }

    /// The log, its writer started on the current tokio runtime.
    ///
    /// # Errors
    ///
    /// [`Error::NoRuntime`] outside a runtime; [`Error::Random`].
    pub fn build(self) -> Result<AuditLog, Error> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| Error::NoRuntime)?;
        let (queue, messages) = mpsc::channel(self.capacity.clamp(1, Semaphore::MAX_PERMITS));
        let health = self.meter.as_ref().map(Health::new);
        let writer = Writer {
            sink: self.sink,
            key: self.key.clone(),
            health: health.clone(),
            linger: self.linger,
            stream: random_id()?,
            sequence: 0,
            batch: Batch::default(),
            unreported: None,
        };
        let writer = runtime.spawn(writer.run(messages));
        Ok(AuditLog {
            inner: Arc::new(Inner {
                queue,
                key: self.key,
                health,
                writer: Mutex::new(Some(writer)),
            }),
        })
    }
}

impl fmt::Debug for AuditLogBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the sink is a trait object.
        f.debug_struct("AuditLogBuilder")
            .field("signing_key", &self.key)
            .field("meter", &self.meter.is_some())
            .field("capacity", &self.capacity)
            .field("linger", &self.linger)
            .finish_non_exhaustive()
    }
}

fn random_id() -> Result<String, Error> {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes).map_err(|err| Error::Random(SinkError::new(err)))?;
    let mut id = String::with_capacity(32);
    hex_into(&mut id, &bytes);
    Ok(id)
}

/// What the writer is told.
enum Message {
    Write(Pending),
    Flush(oneshot::Sender<Result<(), SinkError>>),
    Close,
}

/// An event on its way to be a record.
struct Pending {
    kind: &'static str,
    event_name: &'static str,
    tenant_id: String,
    time: SystemTime,
    body: String,
    trace: Option<TraceLink>,
    /// Told once it is stored, or not; `None` when nobody waits.
    stored: Option<oneshot::Sender<Result<(), SinkError>>>,
}

/// The records of the next write, and who waits for it.
#[derive(Default)]
struct Batch {
    records: Vec<Record>,
    kinds: Vec<&'static str>,
    bytes: usize,
    stored: Vec<oneshot::Sender<Result<(), SinkError>>>,
    flushed: Vec<oneshot::Sender<Result<(), SinkError>>>,
    closing: bool,
}

impl Batch {
    const fn is_full(&self) -> bool {
        self.records.len() >= MAX_BATCH || self.bytes >= MAX_BATCH_BYTES
    }

    /// Whether someone waits, so that it must not.
    const fn is_urgent(&self) -> bool {
        !self.stored.is_empty() || !self.flushed.is_empty() || self.closing
    }
}

/// The task that owns the numbering: one, so that records are written in
/// the order of their numbers.
struct Writer {
    sink: Box<dyn Sink>,
    key: Option<SigningKey>,
    health: Option<Health>,
    linger: Duration,
    stream: String,
    /// The last number used.
    sequence: u64,
    batch: Batch,
    /// The last failure to store events nobody waited on.
    unreported: Option<SinkError>,
}

impl Writer {
    /// Writes until the log is closed or its last handle dropped, and all
    /// that was queued is written.
    async fn run(mut self, mut queue: mpsc::Receiver<Message>) -> Result<(), SinkError> {
        while let Some(message) = queue.recv().await {
            // `None`: a linger past the end of time.
            let deadline = Instant::now().checked_add(self.linger);
            let mut next = Some(message);
            while let Some(message) = next {
                self.accept(message, &mut queue);
                next = if self.batch.is_full() {
                    None
                } else if self.batch.is_urgent() {
                    queue.try_recv().ok()
                } else if let Some(deadline) = deadline {
                    let more = tokio::time::timeout_at(deadline, queue.recv()).await;
                    more.ok().flatten()
                } else {
                    queue.recv().await
                };
            }
            self.write().await;
        }
        let finish = async { self.sink.finish().await };
        if AssertUnwindSafe(finish).catch_unwind().await.is_err() {
            tracing::error!("auditlog: the sink panicked while finishing");
        }
        self.unreported.map_or(Ok(()), Err)
    }

    fn accept(&mut self, message: Message, queue: &mut mpsc::Receiver<Message>) {
        match message {
            Message::Write(pending) => self.add(pending),
            Message::Flush(done) => self.batch.flushed.push(done),
            Message::Close => {
                self.batch.closing = true;
                queue.close();
            }
        }
    }

    /// Numbers and signs an event.
    fn add(&mut self, pending: Pending) {
        // Without randomness an event keeps an ID of its own all the same.
        let event_id =
            random_id().unwrap_or_else(|_| format!("{}-{}", self.stream, self.sequence + 1));
        self.sequence += 1;
        let mut record = Record {
            stream: self.stream.clone(),
            sequence: self.sequence,
            event_id,
            event_name: pending.event_name.to_owned(),
            tenant_id: pending.tenant_id,
            time: Some(pending.time),
            trace: pending.trace,
            body: pending.body,
            signature: None,
        };
        record.signature = self.key.as_ref().map(|key| key.sign(&record));
        self.batch.bytes += record.body.len();
        self.batch.records.push(record);
        self.batch.kinds.push(pending.kind);
        self.batch.stored.extend(pending.stored);
    }

    /// Writes the batch and tells those who wait.
    async fn write(&mut self) {
        let batch = std::mem::take(&mut self.batch);
        let result = if batch.records.is_empty() {
            Ok(())
        } else {
            self.store(&batch).await
        };
        // Records whose failure nobody hears of: offered ones, and those
        // whose caller stopped waiting.
        let mut unheard = batch.records.len() - batch.stored.len();
        for stored in batch.stored {
            unheard += usize::from(stored.send(result.clone()).is_err());
        }
        if let Err(err) = &result
            && unheard > 0
        {
            let error = Chain(err);
            tracing::error!(%error, records = unheard, "auditlog: records lost");
            self.unreported = Some(err.clone());
        }
        if !batch.flushed.is_empty() {
            let result = self.unreported.take().map_or(Ok(()), Err);
            for flushed in batch.flushed {
                let _ = flushed.send(result.clone());
            }
        }
    }

    async fn store(&self, batch: &Batch) -> Result<(), SinkError> {
        let start = Instant::now();
        // A sink that panics must not end the trail. The call is inside
        // the future, so that a panic before its first await is caught.
        let write = async { self.sink.write(&batch.records).await };
        let result = AssertUnwindSafe(write)
            .catch_unwind()
            .await
            .unwrap_or_else(|_| Err(SinkError::new("the sink panicked")));
        if let Some(health) = &self.health {
            health.wrote(start.elapsed(), &batch.kinds, result.is_ok());
        }
        result
    }
}

/// The log's own metrics.
#[derive(Debug, Clone)]
struct Health {
    records: Counter<u64>,
    duration: Histogram<f64>,
}

impl Health {
    fn new(meter: &Meter) -> Self {
        Self {
            records: meter
                .u64_counter("suada.audit.records")
                .with_unit("{record}")
                .with_description("Audit records by kind and result.")
                .build(),
            duration: meter
                .f64_histogram("suada.audit.write.duration")
                .with_unit("s")
                .with_description("Duration of writes to the audit sink, retries included.")
                .build(),
        }
    }

    fn count(&self, kind: &'static str, result: &'static str, n: u64) {
        let attributes = [KeyValue::new("kind", kind), KeyValue::new("result", result)];
        self.records.add(n, &attributes);
    }

    fn wrote(&self, took: Duration, kinds: &[&'static str], ok: bool) {
        let result = if ok { "stored" } else { "failed" };
        for kind in kinds {
            self.count(kind, result, 1);
        }
        self.duration
            .record(took.as_secs_f64(), &[KeyValue::new("result", result)]);
    }
}
