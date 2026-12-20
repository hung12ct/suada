//! [`AsyncTasks`]: agents working in the background of a session, started,
//! steered and collected by another agent's tool calls.

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};
use std::num::NonZeroUsize;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use futures_util::FutureExt as _;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use serde_json::value::RawValue;
use suada_core::event::ErrorEvent;
use suada_core::{AsyncTask, BoxFuture, Message, SessionError, SessionManager, TaskStatus};
use suada_tools::{
    Error as ToolsError, RegistryBuilder, Tool, ToolCx, ToolDescriptor, ToolError, ToolErrorKind,
    ToolOutput, ToolSchema,
};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use crate::agent::Agent;
use crate::inbox::Inbox;
use crate::lineage::Lineage;
use crate::memory::Background;
use crate::session_lock::SessionLocks;
use crate::sink::AnswerSink;
use crate::{spans, text};

/// How many tasks of one session run at once, unless set.
const MAX_PER_SESSION: NonZeroUsize = NonZeroUsize::MIN.saturating_add(7);

/// The longest a `check_async_task` call waits for its task.
const MAX_CHECK_WAIT: Duration = Duration::from_secs(60);

/// How often a task's outcome is written before it is given up, and the
/// pause before the first retry; each further one is ten times longer.
const RECORD_ATTEMPTS: u32 = 3;
const RECORD_BACKOFF: Duration = Duration::from_millis(100);

/// Outcomes kept in memory because the store refused them, at most.
const MAX_UNSAVED: usize = 256;

/// Why a background task could not be started, steered or read.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AsyncTaskError {
    /// No worker has this name.
    #[error("agent: no background worker named {name:?}")]
    UnknownWorker {
        /// The name asked for.
        name: String,
    },
    /// As many tasks run as may at once, in the session or in all.
    #[error("agent: async task cap reached ({running} in flight)")]
    TooMany {
        /// How many run.
        running: usize,
    },
    /// The session has no task with this ID.
    #[error("agent: task {task_id:?} not found")]
    NotFound {
        /// The ID asked for.
        task_id: String,
    },
    /// The session has no such task running here: it has finished, never
    /// existed, or runs in another process.
    #[error("agent: task {task_id:?} not found or already completed")]
    NotRunning {
        /// The ID asked for.
        task_id: String,
    },
    /// The worker has not read the instructions sent before; this one was
    /// not taken.
    #[error("agent: task {task_id:?} has too many unread instructions; try again later")]
    InboxFull {
        /// The task's ID.
        task_id: String,
    },
    /// Started outside a tokio runtime.
    #[error("agent: background tasks need a tokio runtime")]
    NoRuntime,
    /// The session store failed.
    #[error("agent: background task store failed")]
    Store(#[from] SessionError),
}

/// Agents that work in the background of a session, outliving the run that
/// started them.
///
/// Each worker is a named, ordinary [`Agent`] with its own model, tools and
/// limits. The calling model drives them through five tools
/// ([`register`](Self::register)): `start_async_task`, `check_async_task`,
/// `update_async_task`, `cancel_async_task` and `list_async_tasks`; a host
/// can call the same operations as methods. Every operation is limited to
/// the tasks of the session it names.
///
/// A task's status and result are kept in the session's
/// [`async_tasks`](SessionManager::async_tasks); its conversation is not
/// stored. A worker takes from the run that started it what a
/// [`SubAgent`](crate::SubAgent) does, except the approver: the user may be
/// gone when it would ask, so a call that needs approval is refused unless
/// the worker has an approver of its own. Its events go to the worker's own
/// [event hooks](crate::AgentBuilder::on_event), with the task ID as the
/// session key.
///
/// Cloning shares the tasks. Dropping the last clone (an agent given the
/// tools holds one) cancels those still running; call
/// [`shutdown`](Self::shutdown) first to let them finish. A task its
/// process lost reads as [`TaskStatus::Interrupted`].
///
/// One process should serve a session at a time: another one takes the
/// tasks it sees running for lost until they finish, cannot steer them, and
/// the two can overwrite each other's records.
///
/// ```
/// # tokio_test(async {
/// use std::sync::Arc;
/// use std::time::Duration;
///
/// use suada_agent::{Agent, AsyncTasks};
/// use suada_core::TaskStatus;
/// use suada_history::InMemorySessions;
/// use suada_llm::fake::{ScriptedProvider, Turn};
/// use suada_tools::Registry;
///
/// let sessions = Arc::new(InMemorySessions::new());
/// let model = Arc::new(ScriptedProvider::new([Turn::text("42 pages.")]));
/// let reader = Agent::builder(model, sessions.clone()).build();
/// let tasks = AsyncTasks::builder(sessions)
///     .worker("reader", "Reads long documents.", reader)
///     .build();
///
/// // Give the model the five tools...
/// let mut tools = Registry::builder();
/// tasks.register(&mut tools)?;
///
/// // ...or start a task from the host.
/// let id = tasks.start("session-1", "reader", "How long is the report?").await?;
/// let task = tasks.wait("session-1", &id, Duration::from_secs(5)).await?;
/// assert_eq!((task.status, &*task.result), (TaskStatus::Success, "42 pages."));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// # });
/// # fn tokio_test(f: impl Future<Output = Result<(), Box<dyn std::error::Error>>>) {
/// #     tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(f).unwrap();
/// # }
/// ```
#[derive(Clone)]
pub struct AsyncTasks {
    shared: Arc<Shared>,
}

struct Shared {
    core: Arc<Core>,
    workers: Vec<Worker>,
    max_concurrent: Option<NonZeroUsize>,
    max_per_session: NonZeroUsize,
    /// Cancels what runs when the last handle goes.
    background: Background,
}

struct Worker {
    name: String,
    description: String,
    /// `async:<name>`.
    source: Arc<str>,
    agent: Agent,
}

/// What a running task needs to record its end. It does not hold
/// [`Shared`], so a task does not keep itself alive.
struct Core {
    sessions: Arc<dyn SessionManager>,
    /// Guards each session's task records: a start reads the whole map and
    /// writes it back with the new task, under the lock.
    locks: SessionLocks,
    active: Mutex<HashMap<String, Active>>,
    /// How tasks ended that the store would not take, by ID: read in place
    /// of the stored record, and written when their session is next read.
    unsaved: Mutex<HashMap<String, AsyncTask>>,
}

/// A task running in this process.
struct Active {
    session: Arc<str>,
    inbox: mpsc::Sender<String>,
    cancel: CancellationToken,
    /// The task's final record, once there is one.
    done: watch::Receiver<Option<AsyncTask>>,
}

impl Core {
    fn active(&self) -> MutexGuard<'_, HashMap<String, Active>> {
        // Each critical section is one map operation.
        self.active.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn unsaved(&self) -> MutexGuard<'_, HashMap<String, AsyncTask>> {
        // As above.
        self.unsaved.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reads `of` the running task `id`, if it belongs to `session_key`.
    fn running<T>(&self, session_key: &str, id: &str, of: impl FnOnce(&Active) -> T) -> Option<T> {
        let active = self.active();
        let task = active.get(id).filter(|t| *t.session == *session_key)?;
        Some(of(task))
    }

    /// The session's records. A task recorded as running that does not run
    /// here was lost with its process, and is recorded as interrupted,
    /// unless it ended here and could not be saved.
    async fn records(
        &self,
        session_key: &str,
    ) -> Result<BTreeMap<String, AsyncTask>, SessionError> {
        let _guard = self.locks.lock(session_key).await;
        let mut tasks = self.sessions.async_tasks(session_key).await?;
        let mut ended = Vec::new();
        {
            // Both locked: a task is in one of them until it is saved.
            let active = self.active();
            let unsaved = self.unsaved();
            for (id, task) in &mut tasks {
                if task.status.is_final() {
                    continue;
                }
                if let Some(end) = unsaved.get(id) {
                    task.clone_from(end);
                    ended.push(end.clone());
                } else if task.status == TaskStatus::Running && !active.contains_key(id) {
                    task.status = TaskStatus::Interrupted;
                    text::TASK_INTERRUPTED.clone_into(&mut task.result);
                    ended.push(task.clone());
                }
            }
        }
        for task in &ended {
            match self.sessions.finish_async_task(session_key, task).await {
                Ok(_) => drop(self.unsaved().remove(&task.task_id)),
                // What was read still stands; the next read tries again.
                Err(err) => warn_unsaved(session_key, &err),
            }
        }
        Ok(tasks)
    }

    /// Writes how a task ended. A record that is gone stays gone: its
    /// session was deleted. One marked interrupted was misjudged by
    /// another process and is corrected.
    async fn record(&self, session_key: &str, done: &AsyncTask) -> Result<(), SessionError> {
        let _guard = self.locks.lock(session_key).await;
        self.sessions
            .finish_async_task(session_key, done)
            .await
            .map(drop)
    }

    /// [`record`](Self::record), retried: the work is paid for. Failing
    /// that, the outcome is kept in memory.
    async fn record_with_retry(&self, session_key: &str, done: &AsyncTask) {
        let mut backoff = RECORD_BACKOFF;
        for attempt in 1..=RECORD_ATTEMPTS {
            match self.record(session_key, done).await {
                Ok(()) => return,
                Err(err) if attempt == RECORD_ATTEMPTS => {
                    warn_unsaved(session_key, &err);
                    let mut unsaved = self.unsaved();
                    if unsaved.len() < MAX_UNSAVED {
                        unsaved.insert(done.task_id.clone(), done.clone());
                    }
                    return;
                }
                Err(_) => tokio::time::sleep(backoff).await,
            }
            backoff *= 10;
        }
    }
}

fn warn_unsaved(session_key: &str, err: &SessionError) {
    tracing::warn!(
        session_key,
        error = err as &dyn std::error::Error,
        "agent: background task record not saved"
    );
}

/// A task's place among the running ones, given back when dropped: its
/// start failed, it ended, or its job was cancelled with the last handle.
struct Slot {
    core: Arc<Core>,
    id: String,
    session: Arc<str>,
    cancel: CancellationToken,
    /// Dropped after the place is given back, which ends every wait.
    done: watch::Sender<Option<AsyncTask>>,
}

impl Slot {
    fn leave(&self) {
        let left = self.core.active().remove(&self.id);
        // Its last cancellation token and sender go outside the lock.
        drop(left);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.leave();
    }
}

impl AsyncTasks {
    /// Starts configuring; task records go to `sessions`, which should be
    /// the calling agent's store.
    pub fn builder(sessions: Arc<dyn SessionManager>) -> AsyncTasksBuilder {
        AsyncTasksBuilder {
            sessions,
            workers: Vec::new(),
            max_concurrent: None,
            max_per_session: MAX_PER_SESSION,
        }
    }

    /// Starts `worker` on `task` for `session_key` and returns the task's
    /// ID once it is recorded.
    ///
    /// # Errors
    ///
    /// [`AsyncTaskError::UnknownWorker`], [`AsyncTaskError::TooMany`],
    /// [`AsyncTaskError::NoRuntime`], or [`AsyncTaskError::Store`]; nothing
    /// was started.
    pub async fn start(
        &self,
        session_key: &str,
        worker: &str,
        task: &str,
    ) -> Result<String, AsyncTaskError> {
        self.start_for(session_key.into(), None, worker, task).await
    }

    /// [`start`](Self::start), from the run `caller` if a tool call did.
    async fn start_for(
        &self,
        session: Arc<str>,
        caller: Option<&Lineage>,
        worker: &str,
        task: &str,
    ) -> Result<String, AsyncTaskError> {
        let shared = &*self.shared;
        let worker = shared
            .workers
            .iter()
            .find(|w| w.name == worker)
            .ok_or_else(|| AsyncTaskError::UnknownWorker {
                name: worker.to_owned(),
            })?;
        let runtime =
            tokio::runtime::Handle::try_current().map_err(|_| AsyncTaskError::NoRuntime)?;
        let core = &shared.core;
        let guard = core.locks.lock(&session).await;
        let mut tasks = core.sessions.async_tasks(&session).await?;
        let (slot, inbox) = shared.reserve(&session, &tasks)?;
        let id = slot.id.clone();
        // Recorded first: a worker nobody can look up would be lost work.
        tasks.insert(id.clone(), AsyncTask::running(&*id, &*worker.name));
        core.sessions.save_async_tasks(&session, &tasks).await?;
        drop(guard);

        let settings = worker.agent.settings();
        let lineage = match caller {
            Some(caller) => caller.background(&worker.source, id.clone(), settings),
            None => Lineage::worker(Arc::clone(&session), &worker.source, &*id, settings),
        };
        let span = spans::async_task(&session, &worker.name, &id);
        let input = Message::user(text::async_task(&worker.name, task));
        let job = work(
            slot,
            worker.agent.clone(),
            worker.name.clone(),
            lineage,
            inbox,
            input,
        );
        shared.background.spawn(job.instrument(span), &runtime);
        Ok(id)
    }

    /// Sends `instruction` to a running task. Its worker reads it before
    /// its next model call; sent while it writes its answer, it makes the
    /// worker go on. Under a
    /// [history window](crate::AgentBuilder::history_window) it leaves the
    /// requests in time, as the messages around it do; the task stays.
    ///
    /// # Errors
    ///
    /// [`AsyncTaskError::NotRunning`], or [`AsyncTaskError::InboxFull`]
    /// when the worker has not caught up: the instruction was not taken. A
    /// worker making the last call its limits allow reads no more, and
    /// counts as not running.
    pub fn update(
        &self,
        session_key: &str,
        task_id: &str,
        instruction: impl Into<String>,
    ) -> Result<(), AsyncTaskError> {
        let inbox = self
            .shared
            .core
            .running(session_key, task_id, |t| t.inbox.clone())
            .ok_or_else(|| not_running(task_id))?;
        inbox.try_send(instruction.into()).map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => AsyncTaskError::InboxFull {
                task_id: task_id.to_owned(),
            },
            mpsc::error::TrySendError::Closed(_) => not_running(task_id),
        })
    }

    /// Stops a running task and waits until it has stopped and is recorded
    /// as [`TaskStatus::Cancelled`]. Dropping the future does not take the
    /// cancellation back.
    ///
    /// # Errors
    ///
    /// [`AsyncTaskError::NotRunning`], also when the task finished first.
    pub async fn cancel(&self, session_key: &str, task_id: &str) -> Result<(), AsyncTaskError> {
        let (cancel, mut done) = self
            .shared
            .core
            .running(session_key, task_id, |t| (t.cancel.clone(), t.done.clone()))
            .ok_or_else(|| not_running(task_id))?;
        cancel.cancel();
        match finished(&mut done).await {
            Some(task) if task.status == TaskStatus::Cancelled => Ok(()),
            _ => Err(not_running(task_id)),
        }
    }

    /// Stops every running task of `session_key` and waits until they have
    /// stopped: call it before deleting the session.
    pub async fn cancel_all(&self, session_key: &str) {
        let mut stopping: Vec<_> = self
            .shared
            .core
            .active()
            .values()
            .filter(|t| *t.session == *session_key)
            .map(|t| (t.cancel.clone(), t.done.clone()))
            .collect();
        for (cancel, _) in &stopping {
            cancel.cancel();
        }
        for (_, done) in &mut stopping {
            finished(done).await;
        }
    }

    /// The session's tasks, finished ones included, ordered by ID.
    ///
    /// # Errors
    ///
    /// [`AsyncTaskError::Store`].
    pub async fn list(&self, session_key: &str) -> Result<Vec<AsyncTask>, AsyncTaskError> {
        let tasks = self.shared.core.records(session_key).await?;
        Ok(tasks.into_values().collect())
    }

    /// The task `task_id` as it stands.
    ///
    /// # Errors
    ///
    /// [`AsyncTaskError::NotFound`] or [`AsyncTaskError::Store`].
    pub async fn get(&self, session_key: &str, task_id: &str) -> Result<AsyncTask, AsyncTaskError> {
        let mut tasks = self.shared.core.records(session_key).await?;
        tasks
            .remove(task_id)
            .ok_or_else(|| AsyncTaskError::NotFound {
                task_id: task_id.to_owned(),
            })
    }

    /// The task `task_id` once it has finished, or as it stands after
    /// `limit`.
    ///
    /// # Errors
    ///
    /// [`AsyncTaskError::NotFound`] or [`AsyncTaskError::Store`].
    pub async fn wait(
        &self,
        session_key: &str,
        task_id: &str,
        limit: Duration,
    ) -> Result<AsyncTask, AsyncTaskError> {
        let running = self
            .shared
            .core
            .running(session_key, task_id, |t| t.done.clone());
        if let Some(mut done) = running
            && let Ok(Some(task)) = tokio::time::timeout(limit, finished(&mut done)).await
        {
            return Ok(task);
        }
        self.get(session_key, task_id).await
    }

    /// Waits until no task runs. Tasks can still be started.
    pub async fn shutdown(&self) {
        self.shared.background.idle().await;
    }

    /// Adds the five tools to `tools`. Without workers there is nothing to
    /// start, and `start_async_task` is left out. The tools fail outside a
    /// loop, where there is no session.
    ///
    /// # Errors
    ///
    /// [`suada_tools::Error::DuplicateTool`] when a name is taken; the
    /// tools registered before it stay.
    pub fn register(&self, tools: &mut RegistryBuilder) -> Result<(), ToolsError> {
        for op in [Op::Start, Op::Check, Op::Update, Op::Cancel, Op::List] {
            if matches!(op, Op::Start) && self.shared.workers.is_empty() {
                continue;
            }
            tools.register(TaskTool {
                descriptor: op.descriptor(&self.shared.workers)?,
                tasks: self.clone(),
                op,
            })?;
        }
        Ok(())
    }
}

impl fmt::Debug for AsyncTasks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the session store is a trait object.
        let workers: Vec<_> = self.shared.workers.iter().map(|w| &w.name).collect();
        f.debug_struct("AsyncTasks")
            .field("workers", &workers)
            .field("max_concurrent", &self.shared.max_concurrent)
            .field("max_per_session", &self.shared.max_per_session)
            .field("running", &self.shared.core.active().len())
            .finish_non_exhaustive()
    }
}

fn not_running(task_id: &str) -> AsyncTaskError {
    AsyncTaskError::NotRunning {
        task_id: task_id.to_owned(),
    }
}

/// The task's final record, or `None` when its job was dropped.
async fn finished(done: &mut watch::Receiver<Option<AsyncTask>>) -> Option<AsyncTask> {
    done.wait_for(Option::is_some).await.ok()?.clone()
}

impl Shared {
    /// Takes a place for a new task of `session`, under an ID neither
    /// `tasks` nor a running task has.
    fn reserve(
        &self,
        session: &Arc<str>,
        tasks: &BTreeMap<String, AsyncTask>,
    ) -> Result<(Slot, Inbox), AsyncTaskError> {
        let mut active = self.core.active();
        let running = active.len();
        if self.max_concurrent.is_some_and(|max| running >= max.get()) {
            return Err(AsyncTaskError::TooMany { running });
        }
        let running = active.values().filter(|t| t.session == *session).count();
        if running >= self.max_per_session.get() {
            return Err(AsyncTaskError::TooMany { running });
        }
        let id = loop {
            let id = format!("async-{:08x}", fastrand::u32(..));
            if !tasks.contains_key(&id) && !active.contains_key(&id) {
                break id;
            }
        };
        let (instructions, inbox) = Inbox::new();
        let (finish, done) = watch::channel(None);
        let cancel = CancellationToken::new();
        active.insert(
            id.clone(),
            Active {
                session: Arc::clone(session),
                inbox: instructions,
                cancel: cancel.clone(),
                done,
            },
        );
        let slot = Slot {
            core: Arc::clone(&self.core),
            id,
            session: Arc::clone(session),
            cancel,
            done: finish,
        };
        Ok((slot, inbox))
    }
}

/// One background task, from its first model call to its record.
async fn work(
    slot: Slot,
    agent: Agent,
    worker: String,
    lineage: Lineage,
    inbox: Inbox,
    input: Message,
) {
    let run = agent.run_into(AnswerSink::default(), lineage, Some(inbox), input);
    let run = AssertUnwindSafe(run).catch_unwind();
    let (status, result) = match slot.cancel.run_until_cancelled(run).await {
        None => (TaskStatus::Cancelled, text::TASK_CANCELLED.to_owned()),
        Some(Ok((sink, Ok(())))) => (TaskStatus::Success, sink.text),
        Some(Ok((sink, Err(err)))) => {
            let cause = ErrorEvent::message_for(&err);
            match sink.superseded {
                Some(answer) => (TaskStatus::Success, text::answer_kept(&answer, &cause)),
                None => (TaskStatus::Error, cause),
            }
        }
        Some(Err(_)) => (TaskStatus::Error, text::TASK_PANICKED.to_owned()),
    };
    spans::end_async_task(text::task_status(status));
    let mut task = AsyncTask::running(&*slot.id, worker);
    task.status = status;
    task.result = result;
    // Still listed as running until this is written, so a reader never
    // takes the task for lost in between.
    slot.core.record_with_retry(&slot.session, &task).await;
    // Its place is free by the time a waiter hears of it.
    slot.leave();
    slot.done.send_replace(Some(task));
}

/// Builds [`AsyncTasks`].
#[must_use]
pub struct AsyncTasksBuilder {
    sessions: Arc<dyn SessionManager>,
    workers: Vec<Worker>,
    max_concurrent: Option<NonZeroUsize>,
    max_per_session: NonZeroUsize,
}

impl AsyncTasksBuilder {
    /// Adds a worker. `description` tells the calling model what `agent` is
    /// for. A worker of the same name is replaced.
    pub fn worker(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        agent: Agent,
    ) -> Self {
        let name = name.into();
        self.workers.retain(|w| w.name != name);
        self.workers.push(Worker {
            source: format!("async:{name}").into(),
            name,
            description: description.into(),
            agent,
        });
        self
    }

    /// Caps the tasks running at once, over all sessions. No cap by
    /// default.
    pub const fn max_concurrent(mut self, tasks: NonZeroUsize) -> Self {
        self.max_concurrent = Some(tasks);
        self
    }

    /// Caps the tasks one session runs at once. Default 8.
    pub const fn max_per_session(mut self, tasks: NonZeroUsize) -> Self {
        self.max_per_session = tasks;
        self
    }

    /// The configured workers, with nothing running.
    #[must_use]
    pub fn build(self) -> AsyncTasks {
        AsyncTasks {
            shared: Arc::new(Shared {
                core: Arc::new(Core {
                    sessions: self.sessions,
                    locks: SessionLocks::default(),
                    active: Mutex::default(),
                    unsaved: Mutex::default(),
                }),
                workers: self.workers,
                max_concurrent: self.max_concurrent,
                max_per_session: self.max_per_session,
                background: Background::default(),
            }),
        }
    }
}

impl fmt::Debug for AsyncTasksBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let workers: Vec<_> = self.workers.iter().map(|w| &w.name).collect();
        f.debug_struct("AsyncTasksBuilder")
            .field("workers", &workers)
            .field("max_concurrent", &self.max_concurrent)
            .field("max_per_session", &self.max_per_session)
            .finish_non_exhaustive()
    }
}

/// One of the five tools.
struct TaskTool {
    descriptor: ToolDescriptor,
    tasks: AsyncTasks,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Start,
    Check,
    Update,
    Cancel,
    List,
}

#[derive(Deserialize)]
struct StartArgs {
    task_description: String,
    agent_name: String,
}

#[derive(Deserialize)]
struct CheckArgs {
    task_id: String,
    #[serde(default)]
    wait_seconds: Option<u64>,
}

#[derive(Deserialize)]
struct UpdateArgs {
    task_id: String,
    instruction: String,
}

#[derive(Deserialize)]
struct CancelArgs {
    task_id: String,
}

impl Op {
    fn descriptor(self, workers: &[Worker]) -> Result<ToolDescriptor, ToolsError> {
        let task_id = json!({
            "type": "string",
            "description": "The task_id returned by start_async_task.",
        });
        let (name, description, properties, required) = match self {
            Self::Start => (
                "start_async_task",
                "Starts a background worker sub-agent to handle a long-running task. Returns a task_id that can be used with check_async_task.",
                json!({
                    "task_description": {
                        "type": "string",
                        "description": "Detailed instructions for the background worker. It sees nothing of this conversation, so include everything it needs.",
                    },
                    "agent_name": {
                        "type": "string",
                        "enum": workers.iter().map(|w| &w.name).collect::<Vec<_>>(),
                        "description": worker_list(workers),
                    },
                }),
                json!(["task_description", "agent_name"]),
            ),
            Self::Check => (
                "check_async_task",
                "Checks the status or retrieves the result of a background async task using its task_id.",
                json!({
                    "task_id": task_id,
                    "wait_seconds": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_CHECK_WAIT.as_secs(),
                        "description": "How long to wait for a running task to finish before answering. Use it instead of checking repeatedly. Default 0.",
                    },
                }),
                json!(["task_id"]),
            ),
            Self::Update => (
                "update_async_task",
                "Sends additional instructions or steers a running background task.",
                json!({
                    "task_id": task_id,
                    "instruction": {
                        "type": "string",
                        "description": "Additional directive delivered to the running worker before its next iteration.",
                    },
                }),
                json!(["task_id", "instruction"]),
            ),
            Self::Cancel => (
                "cancel_async_task",
                "Cancels a running background task.",
                json!({ "task_id": task_id }),
                json!(["task_id"]),
            ),
            Self::List => (
                "list_async_tasks",
                "Lists all async tasks in the current session.",
                json!({}),
                json!([]),
            ),
        };
        let schema = ToolSchema::from_value(&json!({
            "type": "object",
            "properties": properties,
            "required": required,
        }))?;
        let read_only = matches!(self, Self::Check | Self::List);
        Ok(ToolDescriptor::new(name, description, schema).with_read_only(read_only))
    }
}

/// What the calling model chooses a worker by.
fn worker_list(workers: &[Worker]) -> String {
    let mut list = "Which worker runs the task:".to_owned();
    for worker in workers {
        // Writing to a `String` cannot fail.
        let _ = write!(list, "\n- {}: {}", worker.name, worker.description);
    }
    list
}

impl TaskTool {
    async fn run(&self, args: &RawValue, cx: &ToolCx) -> Result<ToolOutput, ToolError> {
        let tasks = &self.tasks;
        let session = &cx.session_key;
        if session.is_empty() {
            return Err(ToolError::permanent(
                "tools: background tasks need a session",
            ));
        }
        match self.op {
            Op::Start => {
                let args: StartArgs = self.decode(args)?;
                let id = tasks
                    .start_for(
                        Arc::clone(session),
                        cx.host::<Lineage>(),
                        &args.agent_name,
                        &args.task_description,
                    )
                    .await
                    .map_err(tool_error)?;
                Ok(format!("Background task started. task_id: {id}").into())
            }
            Op::Check => {
                let args: CheckArgs = self.decode(args)?;
                let limit = Duration::from_secs(args.wait_seconds.unwrap_or(0)).min(MAX_CHECK_WAIT);
                let task = tasks
                    .wait(session, &args.task_id, limit)
                    .await
                    .map_err(tool_error)?;
                let pending = task.status == TaskStatus::Running;
                Ok(ToolOutput::text(text::task_report(&task)).with_pending(pending))
            }
            Op::Update => {
                let args: UpdateArgs = self.decode(args)?;
                tasks
                    .update(session, &args.task_id, args.instruction)
                    .map_err(tool_error)?;
                let sent = format!("Instruction sent to task {}.", args.task_id);
                // The same words for each instruction: no sign of a loop.
                Ok(ToolOutput::text(sent).with_pending(true))
            }
            Op::Cancel => {
                let args: CancelArgs = self.decode(args)?;
                tasks
                    .cancel(session, &args.task_id)
                    .await
                    .map_err(tool_error)?;
                Ok(format!("Task {} has been cancelled.", args.task_id).into())
            }
            Op::List => {
                let tasks = tasks.list(session).await.map_err(tool_error)?;
                Ok(text::task_listing(&tasks).into())
            }
        }
    }

    fn decode<T: DeserializeOwned>(&self, args: &RawValue) -> Result<T, ToolError> {
        serde_json::from_str(args.get()).map_err(|err| {
            let name = &self.descriptor.name;
            ToolError::user(format!("tools: {name}: invalid arguments: {err}"))
        })
    }
}

/// The model reads only the message, so it carries the whole chain.
fn tool_error(err: AsyncTaskError) -> ToolError {
    let kind = match &err {
        AsyncTaskError::Store(_) | AsyncTaskError::NoRuntime => ToolErrorKind::Other,
        AsyncTaskError::TooMany { .. } | AsyncTaskError::InboxFull { .. } => {
            ToolErrorKind::Transient
        }
        _ => ToolErrorKind::User,
    };
    ToolError::new(kind, ErrorEvent::message_for(&err)).with_source(err)
}

impl Tool for TaskTool {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move { self.run(args, cx).await })
    }
}
