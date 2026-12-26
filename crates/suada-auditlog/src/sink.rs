//! [`Sink`]: where records go. [`JsonLines`] is a file, [`Fanout`] several
//! sinks at once.

use std::fmt;
use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use futures_util::future::join_all;
use futures_util::stream::FuturesUnordered;
use futures_util::{FutureExt as _, StreamExt as _};
use suada_core::BoxFuture;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};
use tokio::task::AbortHandle;
use tokio::time::Instant;

use crate::error::{Chain, SinkError};
use crate::log::{MAX_BATCH, MAX_BATCH_BYTES};
use crate::record::Record;

/// Stores records.
///
/// One [`AuditLog`](crate::AuditLog) writes one batch at a time, in order.
/// `Ok` means the whole batch is stored. A sink retries what is worth
/// retrying itself, and gives up in bounded time: later records wait.
pub trait Sink: Send + Sync {
    /// Stores `records`.
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>>;

    /// Waits, in bounded time, for what the sink still does after `write`
    /// has answered. Called once, after the last write. Does nothing unless
    /// implemented.
    fn finish(&self) -> BoxFuture<'_, ()> {
        Box::pin(std::future::ready(()))
    }
}

impl<T: Sink + ?Sized> Sink for Arc<T> {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        (**self).write(records)
    }

    fn finish(&self) -> BoxFuture<'_, ()> {
        (**self).finish()
    }
}

impl<T: Sink + ?Sized> Sink for Box<T> {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        (**self).write(records)
    }

    fn finish(&self) -> BoxFuture<'_, ()> {
        (**self).finish()
    }
}

/// Writes each record as a line of JSON, which reads back as a [`Record`].
pub struct JsonLines {
    out: Arc<Mutex<Out>>,
}

struct Out {
    to: To,
    /// The last write stopped partway: what it left must not run into the
    /// next line.
    torn: bool,
}

enum To {
    File(File),
    Writer(Box<dyn Write + Send>),
}

impl JsonLines {
    /// Appends to the file at `path`, creating it, readable by its owner
    /// alone on Unix. Each batch is synced to disk before it counts as
    /// written. A line cut short by a crash is closed off, not continued.
    ///
    /// # Errors
    ///
    /// When the file cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut options = File::options();
        options.read(true).append(true).create(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(path)?;
        let mut last = *b"\n";
        if file.metadata()?.len() > 0 {
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut last)?;
        }
        Ok(Self::over(To::File(file), last != *b"\n"))
    }

    /// Writes to `writer`, flushed after each batch. Rotation and syncing
    /// are the writer's to do.
    pub fn new(writer: impl Write + Send + 'static) -> Self {
        Self::over(To::Writer(Box::new(writer)), false)
    }

    fn over(to: To, torn: bool) -> Self {
        Self {
            out: Arc::new(Mutex::new(Out { to, torn })),
        }
    }
}

impl fmt::Debug for JsonLines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the writer is a trait object.
        f.debug_struct("JsonLines").finish_non_exhaustive()
    }
}

impl Out {
    fn write(&mut self, lines: &[u8]) -> io::Result<()> {
        let torn = std::mem::replace(&mut self.torn, true);
        let to: &mut dyn Write = match &mut self.to {
            To::File(file) => file,
            To::Writer(writer) => writer,
        };
        if torn {
            to.write_all(b"\n")?;
        }
        to.write_all(lines)?;
        to.flush()?;
        if let To::File(file) = &self.to {
            file.sync_data()?;
        }
        self.torn = false;
        Ok(())
    }
}

impl Sink for JsonLines {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        Box::pin(async move {
            let records = records.to_vec();
            let out = Arc::clone(&self.out);
            // Encoding too: a full batch takes a while.
            let write = move || {
                let mut lines = Vec::new();
                for record in &records {
                    serde_json::to_writer(&mut lines, record)?;
                    lines.push(b'\n');
                }
                out.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .write(&lines)
            };
            tokio::task::spawn_blocking(write)
                .await
                .map_err(SinkError::new)?
                .map_err(SinkError::new)
        })
    }
}

/// Records a sink of [`Fanout::any`] may be behind before it misses some.
const LANE_RECORDS: usize = 10_000;
/// The same in bytes, should the records be large ones.
const LANE_BYTES: usize = 64 * 1024 * 1024;
/// How long a write waits for the first sink of [`Fanout::any`] to store it:
/// time for a sink to retry, not for one to work off a full queue.
const FIRST_ANSWER: Duration = Duration::from_secs(60);
/// How long [`Fanout::any`] waits, when the log is closed, for a sink that
/// is behind.
const LANE_DRAIN: Duration = Duration::from_secs(30);

/// Writes the same records to several sinks at once, so that one outage
/// does not lose the trail. Each keeps its own retries; a sink that fails
/// is logged through [`tracing`], also when the write as a whole succeeds.
pub struct Fanout {
    route: Route,
}

enum Route {
    All(Vec<Box<dyn Sink>>),
    Any(Vec<Lane>),
}

impl Fanout {
    /// A write succeeds as soon as one of `sinks` took it, so one that is
    /// slow or down holds nothing up: each has a queue of its own, of
    /// 10 000 records or 64 MiB, and misses what does not fit, which is logged. One
    /// that is behind is given what waits for it in larger batches. When none
    /// has taken it within a minute the write fails, though one that is
    /// behind may store it yet. Closing the log waits up to 30 seconds for
    /// those behind, then stops them.
    pub fn any(sinks: impl IntoIterator<Item = Box<dyn Sink>>) -> Self {
        let lane = |(number, sink): (usize, Box<dyn Sink>)| Lane {
            number,
            sink: sink.into(),
            work: OnceLock::new(),
            behind: Arc::default(),
        };
        Self {
            route: Route::Any(sinks.into_iter().enumerate().map(lane).collect()),
        }
    }

    /// A write succeeds when all of `sinks` took it.
    pub fn all(sinks: impl IntoIterator<Item = Box<dyn Sink>>) -> Self {
        Self {
            route: Route::All(sinks.into_iter().collect()),
        }
    }
}

impl fmt::Debug for Fanout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: sinks are trait objects; their count is what shows.
        let (route, sinks) = match &self.route {
            Route::All(sinks) => ("all", sinks.len()),
            Route::Any(lanes) => ("any", lanes.len()),
        };
        f.debug_struct("Fanout")
            .field("route", &route)
            .field("sinks", &sinks)
            .finish()
    }
}

/// Why a [`Fanout`] stored nothing, when no sink says so.
#[derive(Debug, thiserror::Error)]
enum FanoutError {
    #[error("no sink to write to")]
    NoSinks,
    #[error("the sink is too far behind")]
    Behind,
    #[error("no sink stored the records in time")]
    Slow,
    #[error("no tokio runtime to write on")]
    NoRuntime,
}

/// One sink of [`Fanout::any`], and the task that writes to it.
struct Lane {
    number: usize,
    sink: Arc<dyn Sink>,
    /// Made at the first write.
    work: OnceLock<Work>,
    behind: Arc<Behind>,
}

/// What is queued for a lane or being written.
#[derive(Default)]
struct Behind {
    records: AtomicUsize,
    bytes: AtomicUsize,
}

impl Behind {
    /// Counts a batch in, if it fits. One is let in whatever its size when
    /// nothing waits.
    fn add(&self, records: usize, bytes: usize) -> bool {
        let before = self.records.fetch_add(records, Ordering::Relaxed);
        let bytes_before = self.bytes.fetch_add(bytes, Ordering::Relaxed);
        let fits =
            before == 0 || (before + records <= LANE_RECORDS && bytes_before + bytes <= LANE_BYTES);
        if !fits {
            self.sub(records, bytes);
        }
        fits
    }

    fn sub(&self, records: usize, bytes: usize) {
        self.records.fetch_sub(records, Ordering::Relaxed);
        self.bytes.fetch_sub(bytes, Ordering::Relaxed);
    }
}

/// A lane's queue, and its task: that ends once the queue is dropped and
/// empty, or when `finish` gives up on it.
struct Work {
    queue: mpsc::Sender<Batch>,
    task: AbortHandle,
}

struct Batch {
    records: Arc<[Record]>,
    done: oneshot::Sender<Result<(), SinkError>>,
}

impl Lane {
    /// Queues `records`; the receiver hears how the write went.
    fn send(
        &self,
        records: &Arc<[Record]>,
    ) -> Result<oneshot::Receiver<Result<(), SinkError>>, SinkError> {
        let runtime = Handle::try_current().map_err(|_| SinkError::new(FanoutError::NoRuntime))?;
        let work = self.work.get_or_init(|| {
            let (queue, batches) = mpsc::channel(LANE_RECORDS);
            let (sink, behind) = (Arc::clone(&self.sink), Arc::clone(&self.behind));
            let task = runtime.spawn(drain(self.number, sink, batches, behind));
            Work {
                queue,
                task: task.abort_handle(),
            }
        });
        let (done, wait) = oneshot::channel();
        let (count, bytes) = (records.len(), size(records));
        let refused = if self.behind.add(count, bytes) {
            let records = Arc::clone(records);
            let sent = work.queue.try_send(Batch { records, done });
            if sent.is_err() {
                self.behind.sub(count, bytes);
            }
            sent.is_err()
        } else {
            true
        };
        if refused {
            let error = SinkError::new(FanoutError::Behind);
            log_failure(self.number, count, &error);
            return Err(error);
        }
        Ok(wait)
    }

    /// Waits until all that was queued is written, up to [`LANE_DRAIN`],
    /// then stops the lane.
    async fn finish(&self) {
        let caught_up = async {
            if let Some(work) = self.work.get() {
                // Behind everything else in the queue.
                let (done, wait) = oneshot::channel();
                let records = Arc::from([]);
                if work.queue.send(Batch { records, done }).await.is_ok() {
                    let _ = wait.await;
                }
            }
            finish(self.number, &*self.sink).await;
        };
        if tokio::time::timeout(LANE_DRAIN, caught_up).await.is_err() {
            if let Some(work) = self.work.get() {
                work.task.abort();
            }
            let records = self.behind.records.load(Ordering::Relaxed);
            let sink = self.number;
            tracing::error!(
                sink,
                records,
                "auditlog: closed before a sink had caught up"
            );
        }
    }
}

/// A lane's task.
async fn drain(
    number: usize,
    sink: Arc<dyn Sink>,
    mut batches: mpsc::Receiver<Batch>,
    behind: Arc<Behind>,
) {
    while let Some(Batch { mut records, done }) = batches.recv().await {
        // What came in during the last write goes out as one: writing batch
        // by batch, a sink slower than the first would never catch up.
        let mut waiting = vec![done];
        let mut bytes = size(&records);
        let mut joined = Vec::new();
        while records.len().max(joined.len()) < MAX_BATCH
            && bytes < MAX_BATCH_BYTES
            && let Ok(more) = batches.try_recv()
        {
            if joined.is_empty() {
                joined.extend_from_slice(&records);
            }
            bytes += size(&more.records);
            joined.extend_from_slice(&more.records);
            waiting.push(more.done);
        }
        if !joined.is_empty() {
            records = joined.into();
        }
        let result = if records.is_empty() {
            Ok(())
        } else {
            write_to(number, &*sink, &records).await
        };
        behind.sub(records.len(), bytes);
        for done in waiting {
            // Nobody waits any more once another sink has the records.
            let _ = done.send(result.clone());
        }
    }
}

fn size(records: &[Record]) -> usize {
    records.iter().map(|record| record.body.len()).sum()
}

/// `sink`'s write, a panic counted as a failure: it must not take the other
/// sinks' writes with it. The call is inside the future, so that one before
/// its first await is caught too.
async fn write_to(number: usize, sink: &dyn Sink, records: &[Record]) -> Result<(), SinkError> {
    AssertUnwindSafe(async { sink.write(records).await })
        .catch_unwind()
        .await
        .unwrap_or_else(|_| Err(SinkError::new("the sink panicked")))
        .inspect_err(|err| log_failure(number, records.len(), err))
}

/// `sink`'s finish; as with a write, a panic is its own problem.
async fn finish(number: usize, sink: &dyn Sink) {
    let finish = AssertUnwindSafe(async { sink.finish().await });
    if finish.catch_unwind().await.is_err() {
        log_failure(number, 0, &SinkError::new("the sink panicked"));
    }
}

fn log_failure(sink: usize, records: usize, error: &SinkError) {
    let error = Chain(error);
    tracing::error!(sink, %error, records, "auditlog: a sink failed");
}

/// The first of `lanes` to store `records` decides; the others go on. When
/// none does in time, the first failure tells more than the lateness.
async fn write_any(lanes: &[Lane], records: &[Record]) -> Result<(), SinkError> {
    let records: Arc<[Record]> = records.into();
    let mut waits = FuturesUnordered::new();
    let mut first = None;
    for lane in lanes {
        match lane.send(&records) {
            Ok(wait) => waits.push(wait),
            Err(err) => {
                first.get_or_insert(err);
            }
        }
    }
    let deadline = Instant::now() + FIRST_ANSWER;
    loop {
        let error = match tokio::time::timeout_at(deadline, waits.next()).await {
            Ok(None) => break,
            Ok(Some(Ok(Ok(())))) => return Ok(()),
            Ok(Some(Ok(Err(err)))) => err,
            // Its task is gone, with the runtime.
            Ok(Some(Err(_))) => SinkError::new(FanoutError::NoRuntime),
            Err(_) => return Err(first.unwrap_or_else(|| SinkError::new(FanoutError::Slow))),
        };
        first.get_or_insert(error);
    }
    Err(first.unwrap_or_else(|| SinkError::new(FanoutError::NoSinks)))
}

async fn write_all(sinks: &[Box<dyn Sink>], records: &[Record]) -> Result<(), SinkError> {
    if sinks.is_empty() {
        return Err(SinkError::new(FanoutError::NoSinks));
    }
    let writes = sinks
        .iter()
        .enumerate()
        .map(|(number, sink)| write_to(number, &**sink, records));
    join_all(writes).await.into_iter().collect()
}

impl Sink for Fanout {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        Box::pin(async move {
            match &self.route {
                Route::All(sinks) => write_all(sinks, records).await,
                Route::Any(lanes) => write_any(lanes, records).await,
            }
        })
    }

    fn finish(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            match &self.route {
                Route::All(sinks) => {
                    let all = sinks.iter().enumerate();
                    join_all(all.map(|(number, sink)| finish(number, &**sink))).await;
                }
                Route::Any(lanes) => {
                    join_all(lanes.iter().map(Lane::finish)).await;
                }
            }
        })
    }
}
