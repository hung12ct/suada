//! Background tasks where Rust departs from Go or a fixture cannot show the
//! behavior: instructions reach a running worker, operations stay inside
//! their session, concurrent starts and finishes keep every record, a
//! record that cannot be saved fails the start, and what happens to tasks
//! whose session, manager or process goes away.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::join_all;
use schemars::JsonSchema;
use serde::Deserialize;
use suada_agent::{
    Agent, AgentBuilder, ApprovalRequest, AsyncTaskError, AsyncTasks, BudgetLimit, BudgetTracker,
    Compactor, Decision,
};
use suada_core::{
    AsyncTask, BoxFuture, BoxStream, Delta, GenerateRequest, LlmError, LlmProvider, Message,
    SessionError, SessionManager, TaskStatus, TokenUsage, ToolCall,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::{FnTool, Registry, Tool, ToolCx, ToolError, ToolOutput};
use tokio::sync::Semaphore;

const LONG: Duration = Duration::from_secs(30);

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

fn registry(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Registry {
    let mut builder = Registry::builder();
    for tool in tools {
        builder.register(tool).unwrap();
    }
    builder.build().unwrap()
}

fn builder(llm: impl LlmProvider + 'static) -> AgentBuilder {
    Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
}

/// A worker whose `gate` tool takes a permit, then whose model goes on.
fn gated_worker(gate: &Arc<Semaphore>, turns: impl IntoIterator<Item = Turn>) -> Agent {
    let gate = Arc::clone(gate);
    let tool = FnTool::new("gate", "waits", move |_: NoArgs, _: ToolCx| {
        let gate = Arc::clone(&gate);
        async move {
            gate.acquire().await.unwrap().forget();
            Ok::<_, ToolError>(ToolOutput::text("open"))
        }
    });
    builder(ScriptedProvider::new(turns))
        .tools(registry([Arc::new(tool.unwrap()) as Arc<dyn Tool>]))
        .build()
}

fn wait_at_gate() -> Turn {
    Turn::tool_calls([ToolCall::new("g", "gate", "{}")])
}

/// Answers every request with the user messages it holds after the first.
struct Echo;

impl LlmProvider for Echo {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        Box::pin(futures_util::stream::iter([Ok(Delta::Text(heard(req)))]))
    }
}

/// The user messages of `req` after the task itself.
fn heard(req: &GenerateRequest<'_>) -> String {
    let users = req
        .messages
        .iter()
        .filter(|m| m.role == suada_core::Role::User);
    let texts: Vec<&str> = users.skip(1).map(|m| m.content.as_str()).collect();
    texts.join("|")
}

fn echo() -> Turn {
    Turn::func(|req| Box::pin(futures_util::stream::iter([Ok(Delta::Text(heard(req)))])))
}

fn tasks_of(sessions: &Arc<impl SessionManager + 'static>, worker: Agent) -> AsyncTasks {
    let sessions = Arc::clone(sessions) as Arc<dyn SessionManager>;
    AsyncTasks::builder(sessions)
        .worker("w", "Works.", worker)
        .build()
}

/// An in-memory store that suspends inside every task operation, so
/// unserialized read-modify-writes would lose records, and that can fail
/// the next `failing` task saves, or delete the session after it is read.
#[derive(Default)]
struct Slow {
    inner: InMemorySessions,
    failing: AtomicUsize,
    delete_after_read: AtomicBool,
}

impl Slow {
    async fn take_save(&self) -> Result<(), SessionError> {
        tokio::task::yield_now().await;
        let left = self.failing.load(Ordering::SeqCst);
        if left == 0 {
            return Ok(());
        }
        self.failing.store(left - 1, Ordering::SeqCst);
        Err(SessionError::Storage {
            backend: "slow".into(),
            source: "disk full".into(),
        })
    }
}

impl SessionManager for Slow {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        self.inner.history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.save_history(key, messages)
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
        Box::pin(async move {
            let tasks = self.inner.async_tasks(key).await;
            if self.delete_after_read.load(Ordering::SeqCst) {
                self.inner.delete(key).await?;
            }
            tokio::task::yield_now().await;
            tasks
        })
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            self.take_save().await?;
            self.inner.save_async_tasks(key, tasks).await
        })
    }

    fn finish_async_task<'a>(
        &'a self,
        key: &'a str,
        task: &'a AsyncTask,
    ) -> BoxFuture<'a, Result<bool, SessionError>> {
        Box::pin(async move {
            self.take_save().await?;
            self.inner.finish_async_task(key, task).await
        })
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.delete(key)
    }
}

#[tokio::test]
async fn instructions_reach_the_worker_before_its_next_model_call() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = gated_worker(&gate, [wait_at_gate(), echo()]);
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "write").await.unwrap();
    tasks.update("s", &id, "be brief").unwrap();
    tasks.update("s", &id, "in French").unwrap();
    gate.add_permits(1);
    let task = tasks.wait("s", &id, LONG).await.unwrap();
    assert_eq!(task.status, TaskStatus::Success);
    assert!(
        task.result
            .ends_with("[Update from Main Agent]: be brief|[Update from Main Agent]: in French"),
        "{}",
        task.result
    );
}

#[tokio::test]
async fn an_instruction_sent_while_the_worker_answers_makes_it_go_on() {
    let gate = Arc::new(Semaphore::new(0));
    let open = Arc::clone(&gate);
    // The first answer is held open until the instruction is in.
    let slow_answer = Turn::func(move |_| {
        let open = Arc::clone(&open);
        Box::pin(futures_util::stream::once(async move {
            open.acquire().await.unwrap().forget();
            Ok(Delta::Text("draft".into()))
        }))
    });
    let worker = builder(ScriptedProvider::new([slow_answer, echo()])).build();
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "write").await.unwrap();
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    tasks.update("s", &id, "shorter").unwrap();
    gate.add_permits(1);
    let task = tasks.wait("s", &id, LONG).await.unwrap();
    assert!(task.result.ends_with("shorter"), "{}", task.result);
    assert!(!task.result.contains("draft"), "{}", task.result);
    let late = tasks.update("s", &id, "too late");
    assert!(matches!(late, Err(AsyncTaskError::NotRunning { .. })));
}

#[tokio::test]
async fn a_full_inbox_refuses_instead_of_dropping() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = gated_worker(&gate, [wait_at_gate()]);
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "write").await.unwrap();
    let sent = (0..100)
        .take_while(|i| tasks.update("s", &id, i.to_string()).is_ok())
        .count();
    assert_eq!(sent, 16);
    let full = tasks.update("s", &id, "more");
    assert!(matches!(full, Err(AsyncTaskError::InboxFull { .. })));
}

#[tokio::test]
async fn another_session_can_neither_read_steer_nor_cancel_a_task() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = gated_worker(&gate, [wait_at_gate()]);
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("alice", "w", "write").await.unwrap();
    assert!(tasks.update("bob", &id, "stop").is_err());
    assert!(tasks.cancel("bob", &id).await.is_err());
    assert!(tasks.get("bob", &id).await.is_err());
    assert_eq!(tasks.list("bob").await.unwrap(), []);
    let task = tasks.get("alice", &id).await.unwrap();
    assert_eq!(task.status, TaskStatus::Running);
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_starts_and_finishes_keep_every_record() {
    const TASKS: usize = 64;
    for _ in 0..10 {
        let sessions = Arc::new(Slow::default());
        let tasks = AsyncTasks::builder(sessions.clone())
            .worker("w", "Works.", builder(Echo).build())
            .max_per_session(NonZeroUsize::new(TASKS).unwrap())
            .build();
        let starts = (0..TASKS).map(|_| {
            let tasks = tasks.clone();
            tokio::spawn(async move { tasks.start("s", "w", "go").await.unwrap() })
        });
        let mut ids: Vec<String> = join_all(starts)
            .await
            .into_iter()
            .map(Result::unwrap)
            .collect();
        tasks.shutdown().await;
        ids.sort();
        let stored = sessions.inner.async_tasks("s").await.unwrap();
        assert_eq!(stored.keys().cloned().collect::<Vec<_>>(), ids);
        assert!(stored.values().all(|t| t.status == TaskStatus::Success));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_task_is_never_taken_for_lost_while_it_finishes() {
    for _ in 0..200 {
        let sessions = Arc::new(Slow::default());
        let tasks = tasks_of(&sessions, builder(Echo).build());
        let id = tasks.start("s", "w", "go").await.unwrap();
        loop {
            match tasks.get("s", &id).await.unwrap().status {
                TaskStatus::Running => tokio::task::yield_now().await,
                TaskStatus::Success => break,
                other => unreachable!("{other:?}"),
            }
        }
    }
}

#[tokio::test]
async fn caps_count_running_tasks_only() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = gated_worker(&gate, [wait_at_gate(), wait_at_gate(), wait_at_gate()]);
    let tasks = AsyncTasks::builder(Arc::new(InMemorySessions::new()))
        .worker("w", "Works.", worker)
        .max_per_session(NonZeroUsize::MIN)
        .max_concurrent(NonZeroUsize::new(2).unwrap())
        .build();
    let a = tasks.start("a", "w", "go").await.unwrap();
    let again = tasks.start("a", "w", "go").await;
    assert!(matches!(again, Err(AsyncTaskError::TooMany { running: 1 })));
    tasks.start("b", "w", "go").await.unwrap();
    let third = tasks.start("c", "w", "go").await;
    assert!(matches!(third, Err(AsyncTaskError::TooMany { running: 2 })));
    tasks.cancel("a", &a).await.unwrap();
    tasks.start("a", "w", "go").await.unwrap();
    assert_eq!(tasks.list("a").await.unwrap().len(), 2);
}

#[tokio::test]
async fn a_start_that_cannot_be_recorded_starts_nothing() {
    let sessions = Arc::new(Slow::default());
    sessions.failing.store(1, Ordering::SeqCst);
    let llm = Arc::new(ScriptedProvider::new([]));
    let worker = Agent::builder(llm.clone(), Arc::new(InMemorySessions::new())).build();
    let tasks = AsyncTasks::builder(sessions)
        .worker("w", "Works.", worker)
        .max_per_session(NonZeroUsize::MIN)
        .build();
    let failed = tasks.start("s", "w", "go").await;
    assert!(matches!(failed, Err(AsyncTaskError::Store(_))));
    tasks.shutdown().await;
    assert_eq!(llm.turns_taken(), 0);
    // Its place was given back.
    tasks.start("s", "w", "go").await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn a_result_is_saved_again_after_a_store_hiccup() {
    let gate = Arc::new(Semaphore::new(0));
    let sessions = Arc::new(Slow::default());
    let worker = gated_worker(&gate, [wait_at_gate(), Turn::text("kept")]);
    let tasks = tasks_of(&sessions, worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    sessions.failing.store(2, Ordering::SeqCst);
    gate.add_permits(1);
    tasks.shutdown().await;
    assert_eq!(tasks.get("s", &id).await.unwrap().result, "kept");
}

#[tokio::test]
async fn a_deleted_session_is_not_brought_back() {
    let gate = Arc::new(Semaphore::new(0));
    let sessions = Arc::new(InMemorySessions::new());
    let worker = gated_worker(&gate, [wait_at_gate(), Turn::text("done")]);
    let tasks = tasks_of(&sessions, worker);
    tasks.start("s", "w", "go").await.unwrap();
    sessions.delete("s").await.unwrap();
    gate.add_permits(1);
    tasks.shutdown().await;
    assert_eq!(sessions.async_tasks("s").await.unwrap(), BTreeMap::new());
}

#[tokio::test]
async fn a_task_another_process_took_for_lost_is_corrected() {
    let gate = Arc::new(Semaphore::new(0));
    let sessions = Arc::new(InMemorySessions::new());
    let worker = gated_worker(&gate, [wait_at_gate(), Turn::text("done")]);
    let here = tasks_of(&sessions, worker);
    let there = tasks_of(&sessions, builder(Echo).build());
    let id = here.start("s", "w", "go").await.unwrap();
    let seen = there.get("s", &id).await.unwrap();
    assert_eq!(seen.status, TaskStatus::Interrupted);
    gate.add_permits(1);
    here.shutdown().await;
    let seen = there.get("s", &id).await.unwrap();
    assert_eq!((seen.status, &*seen.result), (TaskStatus::Success, "done"));
}

#[tokio::test]
async fn dropping_the_last_handle_stops_the_tasks() {
    let gate = Arc::new(Semaphore::new(0));
    let held = Arc::downgrade(&gate);
    let sessions = Arc::new(InMemorySessions::new());
    let worker = gated_worker(&gate, [wait_at_gate()]);
    drop(gate);
    let tasks = tasks_of(&sessions, worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    tokio::task::yield_now().await;
    drop(tasks);
    // The job held the worker, which holds the gate.
    while held.strong_count() > 0 {
        tokio::task::yield_now().await;
    }
    let later = tasks_of(&sessions, builder(Echo).build());
    let task = later.get("s", &id).await.unwrap();
    assert_eq!(task.status, TaskStatus::Interrupted);
}

#[tokio::test]
async fn a_panicking_worker_is_an_error_not_a_lost_task() {
    let worker = builder(ScriptedProvider::new([Turn::func(|_| panic!("bug"))])).build();
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    let task = tasks.wait("s", &id, LONG).await.unwrap();
    assert_eq!(task.status, TaskStatus::Error);
    assert_eq!(task.result, "agent: the worker panicked");
}

#[tokio::test]
async fn cancel_all_stops_one_sessions_tasks() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = gated_worker(&gate, (0..3).map(|_| wait_at_gate()));
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    for session in ["a", "a", "b"] {
        tasks.start(session, "w", "go").await.unwrap();
    }
    tasks.cancel_all("a").await;
    let stopped = tasks.list("a").await.unwrap();
    assert_eq!(stopped.len(), 2);
    assert!(stopped.iter().all(|t| t.status == TaskStatus::Cancelled));
    let other = tasks.list("b").await.unwrap();
    assert_eq!(other[0].status, TaskStatus::Running);
}

#[tokio::test(start_paused = true)]
async fn waiting_ends_with_the_task_or_at_the_limit() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = gated_worker(&gate, [wait_at_gate(), Turn::text("done")]);
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    let limit = Duration::from_secs(5);
    let task = tasks.wait("s", &id, limit).await.unwrap();
    assert_eq!(task.status, TaskStatus::Running);
    gate.add_permits(1);
    let before = tokio::time::Instant::now();
    let task = tasks.wait("s", &id, limit).await.unwrap();
    assert_eq!(task.status, TaskStatus::Success);
    assert!(before.elapsed() < limit);
}

#[tokio::test]
async fn an_unknown_worker_and_a_missing_runtime_are_errors() {
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), builder(Echo).build());
    let unknown = tasks.start("s", "x", "go").await;
    assert!(matches!(unknown, Err(AsyncTaskError::UnknownWorker { name }) if name == "x"));
    let other = tasks.clone();
    let outside =
        std::thread::spawn(move || futures_executor::block_on(other.start("s", "w", "go")));
    assert!(matches!(
        outside.join().unwrap(),
        Err(AsyncTaskError::NoRuntime)
    ));
}

/// An agent given the task tools, with `turns` for its model.
fn caller(tasks: &AsyncTasks, turns: impl IntoIterator<Item = Turn>) -> AgentBuilder {
    let mut tools = Registry::builder();
    tasks.register(&mut tools).unwrap();
    builder(ScriptedProvider::new(turns)).tools(tools.build().unwrap())
}

fn start_call() -> Turn {
    let args = r#"{"task_description":"go","agent_name":"w"}"#;
    Turn::tool_calls([ToolCall::new("c1", "start_async_task", args)])
}

#[tokio::test]
async fn a_task_outlives_its_run_and_takes_its_budget_but_not_its_approver() {
    let delete = Arc::new(FakeTool::new("delete").with_descriptor(|d| d.with_confirmation(true)));
    let worker = builder(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("w1", "delete", "{}")]).with_usage(TokenUsage::new(30, 0)),
        Turn::text("refused").with_usage(TokenUsage::new(12, 0)),
    ]))
    .tools(registry([delete.clone() as Arc<dyn Tool>]))
    .build();
    let sessions = Arc::new(InMemorySessions::new());
    let tasks = tasks_of(&sessions, worker);
    let budget = Arc::new(BudgetTracker::new(BudgetLimit::Tokens(1000)));
    let asked = Arc::new(Mutex::new(0));
    let count = Arc::clone(&asked);
    let agent = caller(&tasks, [start_call(), Turn::text("Started.")])
        .budget(Arc::clone(&budget))
        .approver(move |_: ApprovalRequest| {
            *count.lock().unwrap() += 1;
            std::future::ready(Decision::Approve)
        })
        .build();
    let answer = agent.answer("s", Message::user("hi")).await.unwrap();
    assert_eq!(answer, "Started.");
    tasks.shutdown().await;
    let done = tasks.list("s").await.unwrap();
    assert_eq!(done[0].result, "refused");
    assert_eq!((delete.calls(), *asked.lock().unwrap()), (0, 0));
    assert_eq!(budget.spent("s").usage.total_tokens, 42);
}

#[tokio::test]
async fn the_start_tool_offers_the_workers_by_name() {
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), builder(Echo).build());
    let mut tools = Registry::builder();
    tasks.register(&mut tools).unwrap();
    let tools = tools.build().unwrap();
    let schema = tools
        .get("start_async_task")
        .unwrap()
        .descriptor()
        .parameters
        .to_value();
    let name = &schema["properties"]["agent_name"];
    assert_eq!(name["enum"], serde_json::json!(["w"]));
    assert!(
        name["description"]
            .as_str()
            .unwrap()
            .ends_with("- w: Works.")
    );
    let none = AsyncTasks::builder(Arc::new(InMemorySessions::new())).build();
    let mut tools = Registry::builder();
    none.register(&mut tools).unwrap();
    assert!(tools.build().unwrap().get("start_async_task").is_none());
}

/// Lets the worker run until it waits for something.
async fn settle() {
    for _ in 0..50 {
        tokio::task::yield_now().await;
    }
}

/// An answer held open until `gate` has a permit.
fn held_answer(gate: &Arc<Semaphore>, text: &'static str) -> Turn {
    let gate = Arc::clone(gate);
    Turn::func(move |_| {
        let gate = Arc::clone(&gate);
        Box::pin(futures_util::stream::once(async move {
            gate.acquire().await.unwrap().forget();
            Ok(Delta::Text(text.into()))
        }))
    })
}

#[tokio::test]
async fn a_steered_worker_keeps_its_task_when_the_window_cuts() {
    const ROUNDS: usize = 12;
    for compacts in [false, true] {
        let gate = Arc::new(Semaphore::new(0));
        let requests = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let turns = std::iter::once(wait_at_gate()).chain((0..=ROUNDS).map(|i| {
            let requests = Arc::clone(&requests);
            Turn::func(move |req| {
                let sent = req.messages.iter().map(|m| m.content.clone()).collect();
                requests.lock().unwrap().push(sent);
                let delta = if i == ROUNDS {
                    Delta::Text("done".into())
                } else {
                    let args = format!("{{\"i\":{i}}}");
                    Delta::ToolCall(ToolCall::new(format!("c{i}"), "echo", args))
                };
                Box::pin(futures_util::stream::iter([Ok(delta)]))
            })
        }));
        let open = Arc::clone(&gate);
        let wait = FnTool::new("gate", "waits", move |_: NoArgs, _: ToolCx| {
            let open = Arc::clone(&open);
            async move {
                open.acquire().await.unwrap().forget();
                Ok::<_, ToolError>(ToolOutput::text("open"))
            }
        });
        let echo = FnTool::new("echo", "echoes", |args: Round, _: ToolCx| {
            std::future::ready(Ok::<_, ToolError>(ToolOutput::text(args.i.to_string())))
        });
        let summaries = Arc::new(ScriptedProvider::new((0..50).map(|_| Turn::text("so far"))));
        let mut worker = builder(ScriptedProvider::new(turns))
            .tools(registry([
                Arc::new(wait.unwrap()) as Arc<dyn Tool>,
                Arc::new(echo.unwrap()),
            ]))
            .max_iters(NonZeroU32::new(50).unwrap())
            .history_window(NonZeroUsize::new(6).unwrap());
        if compacts {
            worker = worker.compactor(Compactor::new(summaries.clone()));
        }
        let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker.build());
        let id = tasks.start("s", "w", "ORIGINAL TASK").await.unwrap();
        settle().await;
        tasks.update("s", &id, "be brief").unwrap();
        tasks.update("s", &id, "in French").unwrap();
        gate.add_permits(1);
        let task = tasks.wait("s", &id, LONG).await.unwrap();
        assert_eq!(task.status, TaskStatus::Success, "{}", task.result);
        let requests = requests.lock().unwrap();
        for request in &*requests {
            assert!(
                request.iter().any(|m| m.contains("ORIGINAL TASK")),
                "compacts: {compacts}, {request:#?}"
            );
            // The task, the window, and the summary or a hint.
            assert!(request.len() <= 10, "compacts: {compacts}, {request:#?}");
        }
        assert_eq!(summaries.turns_taken() > 0, compacts);
        // A summary keeps the task and 3 or 4 messages (half the window,
        // snapped to a round); a round adds 2, so 6 is passed again within a
        // round or two: at most one summary a round, never one a request.
        assert!(
            summaries.turns_taken() <= ROUNDS,
            "{}",
            summaries.turns_taken()
        );
    }
}

#[derive(Deserialize, JsonSchema)]
struct Round {
    i: u32,
}

#[tokio::test]
async fn an_answer_is_kept_when_the_worker_goes_on_and_fails() {
    let gate = Arc::new(Semaphore::new(0));
    let worker = builder(ScriptedProvider::new([
        held_answer(&gate, "THE REPORT"),
        Turn::fail(|| LlmError::Protocol {
            provider: "p".into(),
            source: "down".into(),
        }),
    ]))
    .build();
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    settle().await;
    tasks.update("s", &id, "also this").unwrap();
    gate.add_permits(1);
    let task = tasks.wait("s", &id, LONG).await.unwrap();
    assert_eq!(task.status, TaskStatus::Success);
    assert!(task.result.starts_with("THE REPORT\n"), "{}", task.result);
    assert!(task.result.contains("were not carried out"));
}

#[tokio::test]
async fn an_empty_answer_is_not_sent_back_to_the_model() {
    let gate = Arc::new(Semaphore::new(0));
    let count = Turn::func(|req| {
        let text = req.messages.len().to_string();
        Box::pin(futures_util::stream::iter([Ok(Delta::Text(text))]))
    });
    let worker = builder(ScriptedProvider::new([held_answer(&gate, ""), count]))
        .tool_chaining_hint(false)
        .build();
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    settle().await;
    tasks.update("s", &id, "more").unwrap();
    gate.add_permits(1);
    // The task and the instruction.
    assert_eq!(tasks.wait("s", &id, LONG).await.unwrap().result, "2");
}

#[tokio::test]
async fn a_worker_making_its_last_call_takes_no_more_instructions() {
    let calls = Arc::new(FakeTool::new("look")) as Arc<dyn Tool>;
    let look = || Turn::tool_calls([ToolCall::new("l", "look", "{}")]);
    for tool_cap in [false, true] {
        let gate = Arc::new(Semaphore::new(0));
        let worker = if tool_cap {
            builder(ScriptedProvider::new([look(), held_answer(&gate, "end")]))
                .tools(registry([Arc::clone(&calls)]))
                .max_tool_calls_per_run(NonZeroU32::MIN)
        } else {
            builder(ScriptedProvider::new([held_answer(&gate, "end")])).max_iters(NonZeroU32::MIN)
        };
        let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker.build());
        let id = tasks.start("s", "w", "go").await.unwrap();
        settle().await;
        let late = tasks.update("s", &id, "more");
        assert!(
            matches!(late, Err(AsyncTaskError::NotRunning { .. })),
            "tool_cap: {tool_cap}, {late:?}"
        );
        gate.add_permits(1);
        assert_eq!(tasks.wait("s", &id, LONG).await.unwrap().result, "end");
    }
    // One sent before the last call is in it.
    let worker = builder(Echo).max_iters(NonZeroU32::MIN).build();
    let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    tasks.update("s", &id, "early").unwrap();
    let task = tasks.wait("s", &id, LONG).await.unwrap();
    assert!(task.result.ends_with("early"), "{}", task.result);
}

#[tokio::test]
async fn an_instruction_starts_the_loop_count_over() {
    for steered in [false, true] {
        let gate = Arc::new(Semaphore::new(0));
        // Six calls alike; the fifth in a row ends a run.
        let turns = (0..6).map(|_| wait_at_gate()).chain([Turn::text("done")]);
        let worker = gated_worker(&gate, turns);
        let tasks = tasks_of(&Arc::new(InMemorySessions::new()), worker);
        let id = tasks.start("s", "w", "go").await.unwrap();
        gate.add_permits(2);
        settle().await;
        if steered {
            // Read after the third result: three more follow it.
            tasks.update("s", &id, "go on").unwrap();
        }
        gate.add_permits(4);
        let task = tasks.wait("s", &id, LONG).await.unwrap();
        let want = if steered {
            TaskStatus::Success
        } else {
            TaskStatus::Error
        };
        assert_eq!(task.status, want, "{}", task.result);
    }
}

#[tokio::test(start_paused = true)]
async fn waiting_for_a_task_and_steering_it_is_no_loop() {
    let gate = Arc::new(Semaphore::new(0));
    let tasks = tasks_of(
        &Arc::new(InMemorySessions::new()),
        gated_worker(&gate, [wait_at_gate()]),
    );
    let id = tasks.start("s", "w", "go").await.unwrap();
    // An hour is cut to the minute a check waits at most.
    let check = format!("{{\"task_id\":\"{id}\",\"wait_seconds\":3600}}");
    let checks =
        (0..8).map(|_| Turn::tool_calls([ToolCall::new("c", "check_async_task", check.as_str())]));
    let steers = (0..8).map(|i| {
        let args = format!("{{\"task_id\":\"{id}\",\"instruction\":\"step {i}\"}}");
        Turn::tool_calls([ToolCall::new("u", "update_async_task", args)])
    });
    let turns = checks.chain(steers).chain([Turn::text("later")]);
    let agent = caller(&tasks, turns)
        .max_iters(NonZeroU32::new(30).unwrap())
        .build();
    let before = tokio::time::Instant::now();
    let answer = agent.answer("s", Message::user("hi")).await.unwrap();
    assert_eq!(answer, "later");
    assert_eq!(before.elapsed().as_secs(), 8 * 60);
}

#[tokio::test]
async fn a_session_deleted_between_a_read_and_a_write_stays_deleted() {
    let gate = Arc::new(Semaphore::new(0));
    let sessions = Arc::new(Slow::default());
    let worker = gated_worker(&gate, [wait_at_gate(), Turn::text("private")]);
    let here = tasks_of(&sessions, worker);
    let there = tasks_of(&sessions, builder(Echo).build());
    here.start("s", "w", "go").await.unwrap();
    sessions.delete_after_read.store(true, Ordering::SeqCst);
    // Takes the task for lost and corrects its record.
    assert_eq!(
        there.list("s").await.unwrap()[0].status,
        TaskStatus::Interrupted
    );
    assert_eq!(
        sessions.inner.async_tasks("s").await.unwrap(),
        BTreeMap::new()
    );
    gate.add_permits(1);
    here.shutdown().await;
    assert_eq!(
        sessions.inner.async_tasks("s").await.unwrap(),
        BTreeMap::new()
    );
}

#[tokio::test(start_paused = true)]
async fn an_outcome_the_store_refuses_is_kept_and_saved_later() {
    let gate = Arc::new(Semaphore::new(0));
    let sessions = Arc::new(Slow::default());
    let worker = gated_worker(&gate, [wait_at_gate(), Turn::text("PAID")]);
    let tasks = tasks_of(&sessions, worker);
    let id = tasks.start("s", "w", "go").await.unwrap();
    // Three for the task's own attempts, one for the first read.
    sessions.failing.store(4, Ordering::SeqCst);
    gate.add_permits(1);
    tasks.shutdown().await;
    let stored = async || sessions.inner.async_tasks("s").await.unwrap()[&id].clone();
    assert_eq!(stored().await.status, TaskStatus::Running);
    for _ in 0..2 {
        assert_eq!(tasks.get("s", &id).await.unwrap().result, "PAID");
    }
    assert_eq!(stored().await.result, "PAID");
}

#[tokio::test]
async fn a_lost_task_is_stored_as_interrupted() {
    let sessions = Arc::new(InMemorySessions::new());
    let lost = BTreeMap::from([("t".to_owned(), AsyncTask::running("t", "w"))]);
    sessions.save_async_tasks("s", &lost).await.unwrap();
    let tasks = tasks_of(&sessions, builder(Echo).build());
    tasks.get("s", "t").await.unwrap();
    let stored = sessions.async_tasks("s").await.unwrap();
    assert_eq!(stored["t"].status, TaskStatus::Interrupted);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_finished_task_has_given_its_place_back() {
    let tasks = AsyncTasks::builder(Arc::new(InMemorySessions::new()))
        .worker("w", "Works.", builder(Echo).build())
        .max_per_session(NonZeroUsize::MIN)
        .build();
    for _ in 0..1000 {
        let id = tasks.start("s", "w", "go").await.unwrap();
        tasks.wait("s", &id, LONG).await.unwrap();
    }
}
