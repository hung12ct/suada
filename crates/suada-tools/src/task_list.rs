//! The model's own task list: `create_task`, `update_task` and
//! `list_tasks`, over a [`TaskListStore`]. Each call also puts the list on
//! the run's stream as a [`TaskListEvent`], so a UI can show the plan.

use std::collections::HashMap;
use std::hash::{BuildHasher as _, RandomState};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use suada_core::BoxFuture;
use suada_core::event::{Event, TaskListEvent, TaskListItem, TaskListStatus};

use crate::error::{Error, ToolError, ToolErrorKind};
use crate::func::FnTool;
use crate::registry::RegistryBuilder;
use crate::tool::{ToolCx, ToolOutput};

/// Keeps one task list per session. An error's message is what the model
/// reads.
pub trait TaskListStore: Send + Sync {
    /// Adds a pending task to the end of `session_key`'s list, under an ID
    /// unique in it, and returns it.
    fn create<'a>(
        &'a self,
        session_key: &'a str,
        title: &'a str,
        notes: &'a str,
    ) -> BoxFuture<'a, Result<TaskListItem, ToolError>>;

    /// Sets the status of task `id`, and its notes unless `notes` is
    /// `None`, and returns it. Any status may follow any other: a finished
    /// task can be reopened.
    fn update<'a>(
        &'a self,
        session_key: &'a str,
        id: &'a str,
        status: TaskListStatus,
        notes: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TaskListItem, ToolError>>;

    /// The tasks of `session_key` in the order they were created.
    fn list<'a>(
        &'a self,
        session_key: &'a str,
    ) -> BoxFuture<'a, Result<Vec<TaskListItem>, ToolError>>;
}

/// Task lists in this process's memory, gone when it ends. A list lives
/// until [`clear`](Self::clear): clear it when its session is deleted.
#[derive(Debug, Default)]
pub struct InMemoryTaskLists {
    by_session: Mutex<HashMap<String, Vec<TaskListItem>>>,
}

impl InMemoryTaskLists {
    /// No lists.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets the list of `session_key`.
    pub fn clear(&self, session_key: &str) {
        self.lock().remove(session_key);
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Vec<TaskListItem>>> {
        // Each critical section changes one task whole.
        self.by_session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl TaskListStore for InMemoryTaskLists {
    fn create<'a>(
        &'a self,
        session_key: &'a str,
        title: &'a str,
        notes: &'a str,
    ) -> BoxFuture<'a, Result<TaskListItem, ToolError>> {
        Box::pin(async move {
            let mut lists = self.lock();
            let list = lists.entry(session_key.to_owned()).or_default();
            // Tasks are never removed one by one, so the length numbers them.
            let task = TaskListItem {
                id: format!("t{}", list.len() + 1),
                title: title.to_owned(),
                status: TaskListStatus::Pending,
                notes: notes.to_owned(),
            };
            list.push(task.clone());
            Ok(task)
        })
    }

    fn update<'a>(
        &'a self,
        session_key: &'a str,
        id: &'a str,
        status: TaskListStatus,
        notes: Option<&'a str>,
    ) -> BoxFuture<'a, Result<TaskListItem, ToolError>> {
        Box::pin(async move {
            let mut lists = self.lock();
            let task = lists
                .get_mut(session_key)
                .and_then(|list| list.iter_mut().find(|t| t.id == id))
                .ok_or_else(|| ToolError::user(format!("tools: task {id:?} not found")))?;
            task.status = status;
            if let Some(notes) = notes {
                notes.clone_into(&mut task.notes);
            }
            Ok(task.clone())
        })
    }

    fn list<'a>(
        &'a self,
        session_key: &'a str,
    ) -> BoxFuture<'a, Result<Vec<TaskListItem>, ToolError>> {
        Box::pin(async move { Ok(self.lock().get(session_key).cloned().unwrap_or_default()) })
    }
}

#[derive(Deserialize, JsonSchema)]
struct CreateArgs {
    /// Short imperative description of the task (e.g. 'Write scheduler tests').
    title: String,
    /// Optional acceptance criteria, constraints, or sub-steps.
    #[serde(default)]
    notes: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct UpdateArgs {
    /// Task ID returned by `create_task` (e.g. 't1').
    id: String,
    /// New status.
    status: StatusArg,
    /// New notes, replacing the old ones. Leave out to keep them; an empty
    /// string clears them.
    #[serde(default)]
    notes: Option<String>,
}

/// [`TaskListStatus`] with a schema: the core crate does not derive one.
#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum StatusArg {
    Pending,
    InProgress,
    Completed,
}

impl From<StatusArg> for TaskListStatus {
    fn from(status: StatusArg) -> Self {
        match status {
            StatusArg::Pending => Self::Pending,
            StatusArg::InProgress => Self::InProgress,
            StatusArg::Completed => Self::Completed,
        }
    }
}

#[derive(Deserialize, JsonSchema)]
struct ListArgs {}

#[derive(Serialize)]
struct Listing<'a> {
    tasks: &'a [TaskListItem],
    count: usize,
}

/// Registers `create_task`, `update_task` and `list_tasks` over `store`.
/// They work on the list of the [session](ToolCx::session_key) they are
/// called from (a sub-agent given them shares its caller's list), and fail
/// outside a loop, where there is none.
///
/// ```
/// use std::sync::Arc;
///
/// use suada_tools::{InMemoryTaskLists, Registry, register_task_list};
///
/// let mut tools = Registry::builder();
/// register_task_list(&mut tools, Arc::new(InMemoryTaskLists::new()))?;
/// assert_eq!(tools.build()?.len(), 3);
/// # Ok::<(), suada_tools::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::DuplicateTool`] when one of the names is taken; the tools
/// registered before it stay.
pub fn register_task_list(
    tools: &mut RegistryBuilder,
    store: Arc<dyn TaskListStore>,
) -> Result<(), Error> {
    let store = Arc::new(Lists::new(store));
    let lists = Arc::clone(&store);
    tools.register(FnTool::new(
        "create_task",
        "Register a new pending task in the session task list. Use at the start of multi-step work to plan subtasks; revisit via list_tasks and update via update_task. Title should be short and imperative.",
        move |args: CreateArgs, cx: ToolCx| {
            let lists = Arc::clone(&lists);
            async move {
                let key = session(&cx)?;
                let title = args.title.trim();
                if title.is_empty() {
                    return Err(ToolError::user("tools: task title is required"));
                }
                let notes = args.notes.unwrap_or_default();
                let change = lists.store.create(key, title, notes.trim());
                let task = lists.change(&cx, change).await?;
                json(&task)
            }
        },
    )?)?;
    let lists = Arc::clone(&store);
    tools.register(FnTool::new(
        "update_task",
        "Update the status (and optional notes) of a task previously registered via create_task. Flip to in_progress when you start the task and completed as soon as you finish it.",
        move |args: UpdateArgs, cx: ToolCx| {
            let lists = Arc::clone(&lists);
            async move {
                let key = session(&cx)?;
                let notes = args.notes.as_deref().map(str::trim);
                let change = lists.store.update(key, &args.id, args.status.into(), notes);
                let task = lists.change(&cx, change).await?;
                json(&task)
            }
        },
    )?)?;
    tools.register(
        FnTool::new(
            "list_tasks",
            "Return every task in the session task list with its current status. Call periodically during multi-step work to re-orient on remaining work.",
            move |_: ListArgs, cx: ToolCx| {
                let lists = Arc::clone(&store);
                async move {
                    let guard = lists.turn(session(&cx)?).await;
                    let tasks = lists.store.list(&cx.session_key).await?;
                    let out = json(&Listing {
                        tasks: &tasks,
                        count: tasks.len(),
                    })?;
                    let ticket = cx.push(Event::new(TaskListEvent { tasks }));
                    drop(guard);
                    if let Some(ticket) = ticket {
                        cx.taken(ticket).await;
                    }
                    Ok(out)
                }
            },
        )?
        .with_read_only(true),
    )?;
    Ok(())
}

/// The session of the call; a list without one would be shared by all.
fn session(cx: &ToolCx) -> Result<&str, ToolError> {
    if cx.session_key.is_empty() {
        return Err(ToolError::permanent("tools: the task list needs a session"));
    }
    Ok(&cx.session_key)
}

/// How many locks the sessions share.
const TURNS: usize = 64;

/// The store as the tools use it: one change of a session's list at a time,
/// with the event that shows it, so calls running side by side never put an
/// older list on the stream last.
struct Lists {
    store: Arc<dyn TaskListStore>,
    /// By the hash of the session key: two sessions may share a lock, and
    /// none has to be made or removed as sessions come and go.
    turns: [tokio::sync::Mutex<()>; TURNS],
    hasher: RandomState,
}

impl Lists {
    fn new(store: Arc<dyn TaskListStore>) -> Self {
        Self {
            store,
            turns: [const { tokio::sync::Mutex::const_new(()) }; TURNS],
            hasher: RandomState::new(),
        }
    }

    async fn turn(&self, session_key: &str) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        let hash = self.hasher.hash_one(session_key);
        let at = usize::try_from(hash % TURNS as u64).unwrap_or_default();
        // Always there: `at` is below the length.
        Some(self.turns.get(at)?.lock().await)
    }

    /// Makes `change` to the list of `cx`'s session and puts the list on the
    /// stream. The change is stored by then: a list that cannot be read back
    /// costs the UI an update, not the call its result.
    async fn change(
        &self,
        cx: &ToolCx,
        change: BoxFuture<'_, Result<TaskListItem, ToolError>>,
    ) -> Result<TaskListItem, ToolError> {
        let guard = self.turn(&cx.session_key).await;
        let task = change.await?;
        if cx.events().is_none() {
            return Ok(task);
        }
        let ticket = match self.store.list(&cx.session_key).await {
            Ok(tasks) => cx.push(Event::new(TaskListEvent { tasks })),
            Err(err) => {
                tracing::warn!(
                    error = &err as &dyn std::error::Error,
                    "tools: task list not read back"
                );
                None
            }
        };
        // A slow consumer holds up this call, not the next one's change.
        drop(guard);
        if let Some(ticket) = ticket {
            cx.taken(ticket).await;
        }
        Ok(task)
    }
}

fn json(value: &impl Serialize) -> Result<ToolOutput, ToolError> {
    serde_json::to_string(value)
        .map(ToolOutput::from)
        .map_err(|err| ToolError::from_error(ToolErrorKind::Other, err))
}

#[cfg(test)]
mod tests {
    use serde_json::value::RawValue;

    use super::*;
    use crate::Registry;

    async fn call(
        tools: &Registry,
        session: &str,
        name: &str,
        args: &str,
    ) -> Result<String, String> {
        let args = RawValue::from_string(args.to_owned()).unwrap();
        let cx = ToolCx::new("c").with_session(session);
        let tool = tools.get(name).unwrap();
        tool.call(&args, &cx)
            .await
            .map(|out| out.text)
            .map_err(|err| err.message().to_owned())
    }

    fn tools() -> Registry {
        let mut tools = Registry::builder();
        register_task_list(&mut tools, Arc::new(InMemoryTaskLists::new())).unwrap();
        tools.build().unwrap()
    }

    #[tokio::test]
    async fn notes_are_kept_replaced_or_cleared() {
        let tools = tools();
        call(
            &tools,
            "s",
            "create_task",
            r#"{"title":" Plan ","notes":"a"}"#,
        )
        .await
        .unwrap();
        let update = |args| call(&tools, "s", "update_task", args);
        let kept = update(r#"{"id":"t1","status":"in_progress"}"#).await;
        assert_eq!(
            kept.unwrap(),
            r#"{"id":"t1","title":"Plan","status":"in_progress","notes":"a"}"#
        );
        let replaced = update(r#"{"id":"t1","status":"completed","notes":"-"}"#).await;
        assert!(replaced.unwrap().ends_with(r#""notes":"-"}"#));
        let cleared = update(r#"{"id":"t1","status":"completed","notes":""}"#).await;
        assert!(!cleared.unwrap().contains("notes"));
    }

    #[tokio::test]
    async fn sessions_do_not_share_tasks_and_no_session_is_refused() {
        let tools = tools();
        call(&tools, "a", "create_task", r#"{"title":"x"}"#)
            .await
            .unwrap();
        let other = call(&tools, "b", "list_tasks", "{}").await.unwrap();
        assert_eq!(other, r#"{"tasks":[],"count":0}"#);
        let update = r#"{"id":"t1","status":"pending"}"#;
        let err = call(&tools, "b", "update_task", update).await.unwrap_err();
        assert_eq!(err, r#"tools: task "t1" not found"#);
        assert!(call(&tools, "", "list_tasks", "{}").await.is_err());
    }

    #[tokio::test]
    async fn a_blank_title_is_refused() {
        let blank = call(&tools(), "s", "create_task", r#"{"title":"  "}"#).await;
        assert_eq!(blank.unwrap_err(), "tools: task title is required");
    }

    /// Reads a list back the slower the shorter it is, as an overtaken
    /// read of a remote store.
    struct Overtaken(InMemoryTaskLists);

    impl TaskListStore for Overtaken {
        fn create<'a>(
            &'a self,
            session_key: &'a str,
            title: &'a str,
            notes: &'a str,
        ) -> BoxFuture<'a, Result<TaskListItem, ToolError>> {
            self.0.create(session_key, title, notes)
        }

        fn update<'a>(
            &'a self,
            session_key: &'a str,
            id: &'a str,
            status: TaskListStatus,
            notes: Option<&'a str>,
        ) -> BoxFuture<'a, Result<TaskListItem, ToolError>> {
            self.0.update(session_key, id, status, notes)
        }

        fn list<'a>(
            &'a self,
            session_key: &'a str,
        ) -> BoxFuture<'a, Result<Vec<TaskListItem>, ToolError>> {
            Box::pin(async move {
                let tasks = self.0.list(session_key).await?;
                for _ in tasks.len()..5 {
                    tokio::task::yield_now().await;
                }
                Ok(tasks)
            })
        }
    }

    #[derive(Default)]
    struct Shown(Mutex<Vec<usize>>);

    impl crate::EventSink for Shown {
        fn offer(&self, _: Event) {}

        fn push(&self, ev: Event) -> Option<u64> {
            if let suada_core::event::EventKind::TaskList(list) = ev.kind {
                self.0.lock().unwrap().push(list.tasks.len());
            }
            None
        }

        fn poll_taken(&self, _: u64, _: &mut std::task::Context<'_>) -> std::task::Poll<()> {
            std::task::Poll::Ready(())
        }
    }

    #[tokio::test]
    async fn side_by_side_changes_never_show_an_older_list_last() {
        let mut tools = Registry::builder();
        let store = Overtaken(InMemoryTaskLists::new());
        register_task_list(&mut tools, Arc::new(store)).unwrap();
        let tools = tools.build().unwrap();
        let shown = Arc::new(Shown::default());
        let cx = ToolCx::new("c")
            .with_session("s")
            .with_events(Arc::clone(&shown) as _);
        let args = RawValue::from_string(r#"{"title":"x"}"#.to_owned()).unwrap();
        let tool = tools.get("create_task").unwrap();
        let calls = (0..4).map(|_| tool.call(&args, &cx));
        for out in futures_util::future::join_all(calls).await {
            out.unwrap();
        }
        assert_eq!(*shown.0.lock().unwrap(), [1, 2, 3, 4]);
    }
}
