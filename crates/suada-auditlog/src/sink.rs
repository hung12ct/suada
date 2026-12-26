//! [`Sink`]: where records go. [`JsonLines`] is a file, [`Fanout`] several
//! sinks at once.

use std::fmt;
use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use futures_util::future::join_all;
use futures_util::stream::FuturesUnordered;
use futures_util::{FutureExt as _, StreamExt as _};
use suada_core::BoxFuture;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};

use crate::error::{Chain, SinkError};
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

/// Batches a sink of [`Fanout::any`] may be behind before it misses some.
const LANE_BATCHES: usize = 64;
/// How long [`Fanout`] waits, when the log is closed, for sinks that are
/// behind.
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
    /// slow or down holds nothing up: each has a queue of its own, of 64
    /// batches, and misses what does not fit, which is logged. Closing the
    /// log waits up to 30 seconds for those behind.
    pub fn any(sinks: impl IntoIterator<Item = Box<dyn Sink>>) -> Self {
        let lane = |(number, sink): (usize, Box<dyn Sink>)| Lane {
            number,
            sink: sink.into(),
            queue: OnceLock::new(),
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
    #[error("no tokio runtime to write on")]
    NoRuntime,
}

/// One sink of [`Fanout::any`], and the task that writes to it.
struct Lane {
    number: usize,
    sink: Arc<dyn Sink>,
    /// Made with its task at the first write. The task ends once it is
    /// dropped and empty.
    queue: OnceLock<mpsc::Sender<Batch>>,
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
        let queue = self.queue.get_or_init(|| {
            let (queue, batches) = mpsc::channel(LANE_BATCHES);
            // Ends with its queue; `finish` waits for it.
            runtime.spawn(drain(self.number, Arc::clone(&self.sink), batches));
            queue
        });
        let (done, wait) = oneshot::channel();
        let records = Arc::clone(records);
        match queue.try_send(Batch { records, done }) {
            Ok(()) => Ok(wait),
            Err(refused) => {
                let error = SinkError::new(FanoutError::Behind);
                let records = refused.into_inner().records.len();
                log_failure(self.number, records, &error);
                Err(error)
            }
        }
    }

    /// Waits until all that was queued is written, or given up on.
    async fn finish(&self) {
        let Some(queue) = self.queue.get() else {
            return;
        };
        // Behind everything else in the queue.
        let (done, wait) = oneshot::channel();
        let records = Arc::from([]);
        if queue.send(Batch { records, done }).await.is_ok() {
            let _ = wait.await;
        }
        self.sink.finish().await;
    }
}

/// A lane's task.
async fn drain(number: usize, sink: Arc<dyn Sink>, mut batches: mpsc::Receiver<Batch>) {
    while let Some(Batch { records, done }) = batches.recv().await {
        let result = if records.is_empty() {
            Ok(())
        } else {
            write_to(number, &*sink, &records).await
        };
        // Nobody waits any more once another sink has the records.
        let _ = done.send(result);
    }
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

fn log_failure(sink: usize, records: usize, error: &SinkError) {
    let error = Chain(error);
    tracing::error!(sink, %error, records, "auditlog: a sink failed");
}

/// The first of `lanes` to store `records` decides; the others go on.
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
    while let Some(answer) = waits.next().await {
        match answer {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(err)) => {
                first.get_or_insert(err);
            }
            // Its task is gone, with the runtime.
            Err(_) => {
                first.get_or_insert_with(|| SinkError::new(FanoutError::NoRuntime));
            }
        }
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
                    join_all(sinks.iter().map(Sink::finish)).await;
                }
                Route::Any(lanes) => {
                    let all = join_all(lanes.iter().map(Lane::finish));
                    if tokio::time::timeout(LANE_DRAIN, all).await.is_err() {
                        tracing::error!("auditlog: closed before every sink had caught up");
                    }
                }
            }
        })
    }
}
