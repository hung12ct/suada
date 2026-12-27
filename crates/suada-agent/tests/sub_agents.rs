//! Sub-agents where Rust departs from Go or a fixture cannot show the
//! behavior: no event is lost to a slow reader, a worker's history is never
//! stored, dropping the caller's stream stops the worker, what a worker
//! inherits and what it keeps of its own, whose budget and session it uses,
//! and what its own tools report.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use schemars::JsonSchema;
use serde::Deserialize;
use suada_agent::{
    Agent, AgentBuilder, ApprovalRequest, BudgetLimit, BudgetTracker, Decision, SubAgent,
};
use suada_core::event::{Event, EventKind};
use suada_core::{
    AsyncTask, BoxFuture, Delta, Message, SessionError, SessionManager, TokenUsage, ToolCall,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::{FnTool, Registry, Tool, ToolCx, ToolError, ToolOutput};

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

fn builder(turns: impl IntoIterator<Item = Turn>) -> AgentBuilder {
    let llm = Arc::new(ScriptedProvider::new(turns));
    Agent::builder(llm, Arc::new(InMemorySessions::new()))
}

fn registry(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Registry {
    let mut builder = Registry::builder();
    for tool in tools {
        builder.register(tool).unwrap();
    }
    builder.build().unwrap()
}

fn sub(name: &str, agent: Agent) -> Arc<dyn Tool> {
    Arc::new(SubAgent::new(name, "A worker.", agent).unwrap())
}

/// The caller's model: delegates to `worker` once, then answers.
fn delegating(worker: &str) -> [Turn; 2] {
    [
        Turn::tool_calls([task(worker, "c1")]),
        Turn::text("All done."),
    ]
}

fn task(worker: &str, id: &str) -> ToolCall {
    ToolCall::new(id, worker, r#"{"task_description":"work"}"#)
}

fn gated(name: &str) -> Arc<dyn Tool> {
    Arc::new(
        FakeTool::new(name)
            .with_result("ran")
            .with_descriptor(|d| d.with_confirmation(true)),
    )
}

fn sources(events: &[Event]) -> Vec<&str> {
    events.iter().filter_map(|e| e.source.as_deref()).collect()
}

/// The results of the caller's tool calls, as its model read them.
async fn reports(sessions: &InMemorySessions) -> Vec<String> {
    let history = sessions.history("s").await.unwrap();
    let results = history.into_iter().filter(|m| m.tool_call_id.is_some());
    results.map(|m| m.content).collect()
}

/// A store whose saves panic: a worker must never reach one.
struct ReadOnly(InMemorySessions);

impl SessionManager for ReadOnly {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        self.0.history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        _: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        panic!("saved {key}");
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
        self.0.async_tasks(key)
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        _: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        panic!("saved tasks of {key}");
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        self.0.delete(key)
    }
}

#[tokio::test]
async fn a_worker_reads_its_prompt_and_stores_nothing() {
    let prompt = Arc::new(Mutex::new(String::new()));
    let seen = Arc::clone(&prompt);
    let llm = ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("w1", "look", "{}")]),
        Turn::func(move |req| {
            seen.lock().unwrap().clone_from(&req.messages[0].content);
            Box::pin(futures_util::stream::iter([Ok(Delta::Text("ok".into()))]))
        }),
    ]);
    let store = ReadOnly(InMemorySessions::new().with_system_prompt("You research."));
    let worker = Agent::builder(Arc::new(llm), Arc::new(store))
        .tools(registry([Arc::new(FakeTool::new("look")) as Arc<dyn Tool>]))
        .build();
    let caller = builder(delegating("worker"))
        .tools(registry([sub("worker", worker)]))
        .build();
    let answer = caller.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(answer, "All done.");
    assert!(prompt.lock().unwrap().starts_with("You research."));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_loses_no_event_of_parallel_workers() {
    const CHUNKS: usize = 300;
    const WORKERS: usize = 4;
    let names: Vec<String> = (0..WORKERS).map(|i| format!("worker{i}")).collect();
    let workers = names.iter().map(|name| {
        let deltas: Vec<Delta> = (0..CHUNKS).map(|i| Delta::Text(format!("{i} "))).collect();
        sub(name, builder([Turn::deltas(deltas)]).build())
    });
    let calls: Vec<ToolCall> = names.iter().map(|name| task(name, name)).collect();
    let caller = builder([Turn::tool_calls(calls), Turn::text("ok")])
        .tools(registry(workers))
        .build();
    let mut run = caller.run("s", Message::user("go"));
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    let mut read = 0_usize;
    while let Some(ev) = run.next().await {
        read += 1;
        if read.is_multiple_of(50) {
            tokio::task::yield_now().await;
        }
        if let (Some(source), EventKind::Content(c)) = (&ev.source, &ev.kind) {
            texts
                .entry(source.to_string())
                .or_default()
                .push_str(&c.text);
        }
    }
    let want: Vec<String> = (0..CHUNKS).map(|i| i.to_string()).collect();
    let whole = |text: &String| text.split_whitespace().eq(&want);
    assert_eq!(texts.len(), WORKERS);
    assert!(texts.values().all(whole), "in order, whole");
}

/// Sets the flag when dropped.
struct OnDrop(Arc<AtomicBool>);

impl Drop for OnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn dropping_the_callers_stream_stops_the_worker() {
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stopped);
    let hang = FnTool::new("hang", "hangs", move |_: NoArgs, _: ToolCx| {
        let guard = OnDrop(Arc::clone(&flag));
        async move {
            let _guard = guard;
            std::future::pending::<Result<ToolOutput, ToolError>>().await
        }
    });
    let worker = builder([Turn::tool_calls([ToolCall::new("w1", "hang", "{}")])])
        .tools(registry([Arc::new(hang.unwrap()) as Arc<dyn Tool>]))
        .build();
    let caller = builder(delegating("worker"))
        .tools(registry([sub("worker", worker)]))
        .build();
    let mut run = caller.run("s", Message::user("go"));
    loop {
        let ev = run.next().await.unwrap();
        if ev.source.is_some() && matches!(ev.kind, EventKind::ToolCall(_)) {
            break;
        }
    }
    assert!(futures_util::FutureExt::now_or_never(run.next()).is_none());
    assert!(!stopped.load(Ordering::SeqCst));
    drop(run);
    assert!(stopped.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_workers_tool_sees_the_users_session_and_reports_under_the_worker() {
    let seen = Arc::new(Mutex::new(String::new()));
    let key = Arc::clone(&seen);
    let tool = FnTool::new("look", "looks", move |_: NoArgs, cx: ToolCx| {
        key.lock().unwrap().push_str(&cx.session_key);
        async move {
            cx.report_progress("halfway");
            Ok::<_, ToolError>(ToolOutput::text("ok"))
        }
    });
    let hooked = Arc::new(Mutex::new(Vec::new()));
    let hook = Arc::clone(&hooked);
    let worker = builder([Turn::tool_calls([ToolCall::new("w1", "look", "{}")])])
        .tools(registry([Arc::new(tool.unwrap()) as Arc<dyn Tool>]))
        .build();
    let caller = builder(delegating("worker"))
        .tools(registry([sub("worker", worker)]))
        .on_event(move |key: &str, ev: &Event| {
            if matches!(ev.kind, EventKind::ToolProgress(_)) {
                let source = ev.source.as_deref().unwrap_or_default();
                hook.lock().unwrap().push(format!("{key} {source}"));
            }
        })
        .build();
    let events: Vec<Event> = caller.run("s", Message::user("go")).collect().await;
    let progress: Vec<_> = events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::ToolProgress(_)))
        .collect();
    assert_eq!(progress.len(), 1);
    assert_eq!(progress[0].source.as_deref(), Some("subagent:worker"));
    assert_eq!(progress[0].parent_id.as_deref(), Some("s"));
    assert_eq!(*seen.lock().unwrap(), "s");
    assert_eq!(*hooked.lock().unwrap(), ["s subagent:worker"]);
}

#[tokio::test]
async fn hooks_hear_workers_behind_answer_too() {
    let heard = Arc::new(Mutex::new(0));
    let count = Arc::clone(&heard);
    let caller = builder(delegating("worker"))
        .tools(registry([sub("worker", builder([]).build())]))
        .on_event(move |_: &str, ev: &Event| {
            *count.lock().unwrap() += usize::from(ev.source.is_some());
        })
        .build();
    caller.answer("s", Message::user("go")).await.unwrap();
    // session_created, content, done.
    assert_eq!(*heard.lock().unwrap(), 3);
}

#[tokio::test]
async fn a_worker_hides_its_own_thoughts() {
    for emit in [true, false] {
        let worker = worker_with_unknown_tool(emit);
        let caller = builder(delegating("worker"))
            .tools(registry([sub("worker", worker)]))
            .build();
        let events: Vec<Event> = caller.run("s", Message::user("go")).collect().await;
        let thoughts = events
            .iter()
            .any(|e| e.source.is_some() && matches!(e.kind, EventKind::Thought(_)));
        assert_eq!(thoughts, emit);
    }
}

/// A worker that thinks: its model calls a tool it does not have.
fn worker_with_unknown_tool(emit_thoughts: bool) -> Agent {
    builder([
        Turn::tool_calls([ToolCall::new("w1", "gone", "{}")]),
        Turn::text("ok"),
    ])
    .emit_thoughts(emit_thoughts)
    .build()
}

fn costly(text: &str) -> Turn {
    Turn::text(text).with_usage(TokenUsage::new(60, 0))
}

#[tokio::test]
async fn a_worker_spends_and_is_stopped_by_its_callers_budget() {
    let budget = Arc::new(BudgetTracker::new(BudgetLimit::Tokens(100)));
    let own = Arc::new(BudgetTracker::unlimited());
    let look = || Turn::tool_calls([ToolCall::new("w1", "look", "{}")]);
    let worker = builder([
        look().with_usage(TokenUsage::new(60, 0)),
        look().with_usage(TokenUsage::new(60, 0)),
        costly("never reached"),
    ])
    .tools(registry([Arc::new(FakeTool::new("look")) as Arc<dyn Tool>]))
    .budget(Arc::clone(&own))
    .build();
    let sessions = Arc::new(InMemorySessions::new());
    let caller = Agent::builder(
        Arc::new(ScriptedProvider::new(delegating("worker"))),
        sessions.clone(),
    )
    .tools(registry([sub("worker", worker)]))
    .budget(Arc::clone(&budget))
    .build();
    let err = caller.answer("s", Message::user("go")).await.unwrap_err();
    assert!(
        matches!(err, suada_agent::AgentError::BudgetExhausted { .. }),
        "the caller is over the same budget: {err}"
    );
    // 60 + 60, all under the user's session, in both trackers.
    assert_eq!(budget.spent("s").usage.total_tokens, 120);
    assert_eq!(own.spent("s").usage.total_tokens, 120);
    assert_eq!(budget.snapshot().len(), 1);
    let report = reports(&sessions).await;
    assert!(report[0].contains("sub-agent worker failed"), "{report:?}");
    assert!(report[0].contains("token budget exhausted"), "{report:?}");
}

#[tokio::test]
async fn a_worker_asks_its_own_approver_first_and_names_itself_to_anothers() {
    let deletes = || {
        builder([
            Turn::tool_calls([ToolCall::new("w1", "delete", "{}")]),
            Turn::text("ok"),
        ])
        .tools(registry([gated("delete")]))
    };
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = |who: &'static str| {
        let asked = Arc::clone(&asked);
        move |request: ApprovalRequest| {
            let source = request.source.as_deref().unwrap_or("-").to_owned();
            asked
                .lock()
                .unwrap()
                .push(format!("{who} {source} {}", request.session_key));
            std::future::ready(Decision::Approve)
        }
    };
    let own = deletes().approver(log("own")).build();
    let junior = deletes().build();
    let lead = builder(delegating("junior"))
        .tools(registry([sub("junior", junior)]))
        .build();
    let caller = builder([
        Turn::tool_calls([task("own", "c1")]),
        Turn::tool_calls([task("lead", "c2")]),
        Turn::tool_calls([ToolCall::new("c3", "delete", "{}")]),
        Turn::text("ok"),
    ])
    .tools(registry([
        sub("own", own),
        sub("lead", lead),
        gated("delete"),
    ]))
    .approver(log("caller"))
    .build();
    caller.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(
        *asked.lock().unwrap(),
        [
            "own subagent:own s",
            "caller subagent:lead>subagent:junior s",
            "caller - s"
        ]
    );
}

#[tokio::test]
async fn a_worker_that_would_defer_is_refused_instead() {
    let delete = Arc::new(FakeTool::new("delete").with_descriptor(|d| d.with_confirmation(true)));
    let worker = builder([
        Turn::tool_calls([ToolCall::new("w1", "delete", "{}")]),
        Turn::text("Not allowed."),
    ])
    .tools(registry([delete.clone() as Arc<dyn Tool>]))
    .defer_approvals(true)
    .build();
    let sessions = Arc::new(InMemorySessions::new());
    let llm = Arc::new(ScriptedProvider::new(delegating("worker")));
    let caller = Agent::builder(llm, sessions.clone())
        .tools(registry([sub("worker", worker)]))
        .defer_approvals(true)
        .build();
    caller.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(delete.calls(), 0);
    assert!(reports(&sessions).await[0].ends_with("Not allowed."));
}

#[tokio::test]
async fn a_worker_keeps_its_own_dynamic_context() {
    let sent = Arc::new(Mutex::new(String::new()));
    let seen = Arc::clone(&sent);
    let llm = ScriptedProvider::new([Turn::func(move |req| {
        let last = &req.messages.last().unwrap().content;
        seen.lock().unwrap().clone_from(last);
        Box::pin(futures_util::stream::iter([Ok(Delta::Text("ok".into()))]))
    })]);
    let worker = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
        .dynamic_context(|key: &str| Some(format!("worker's, for {key}")))
        .build();
    let caller = builder(delegating("worker"))
        .tools(registry([sub("worker", worker)]))
        .dynamic_context(|_: &str| Some("caller's".to_owned()))
        .build();
    caller.answer("s", Message::user("go")).await.unwrap();
    assert!(sent.lock().unwrap().ends_with("worker's, for s"));
}

#[tokio::test]
async fn a_report_is_the_last_answer_not_the_preamble() {
    let worker = builder([
        Turn::deltas([
            Delta::Text("Let me look.".into()),
            Delta::ToolCall(ToolCall::new("w1", "look", "{}")),
        ]),
        Turn::text("It is 42."),
    ])
    .tools(registry([Arc::new(FakeTool::new("look")) as Arc<dyn Tool>]))
    .build();
    let sessions = Arc::new(InMemorySessions::new());
    let llm = Arc::new(ScriptedProvider::new(delegating("worker")));
    let caller = Agent::builder(llm, sessions.clone())
        .tools(registry([sub("worker", worker)]))
        .build();
    let events: Vec<Event> = caller.run("s", Message::user("go")).collect().await;
    assert!(sources(&events).iter().all(|s| *s == "subagent:worker"));
    assert_eq!(reports(&sessions).await, ["Report from worker:\nIt is 42."]);
}

#[tokio::test]
async fn a_task_that_emits_after_the_run_is_not_held() {
    // The tool hands its context to a task of its own, which still emits
    // when the run is over: nobody reads, and it must not wait for a reader.
    let kept = Arc::new(Mutex::new(None));
    let keep = Arc::clone(&kept);
    let tool = FnTool::new("keep", "keeps", move |_: NoArgs, cx: ToolCx| {
        *keep.lock().unwrap() = Some(cx);
        std::future::ready(Ok::<_, ToolError>(ToolOutput::text("ok")))
    });
    let agent = builder([Turn::tool_calls([ToolCall::new("c1", "keep", "{}")])])
        .tools(registry([Arc::new(tool.unwrap()) as Arc<dyn Tool>]))
        .build();
    agent.run("s", Message::user("go")).count().await;
    let cx = kept.lock().unwrap().take().unwrap();
    let emit = cx.emit(suada_core::event::TaskListEvent::default());
    tokio::time::timeout(Duration::from_secs(5), emit)
        .await
        .unwrap();
}

#[tokio::test]
async fn parallel_workers_share_the_stream_fairly() {
    const CHUNKS: usize = 100;
    let names = ["a", "b", "c"];
    let workers = names.map(|name| {
        let deltas: Vec<Delta> = (0..CHUNKS).map(|_| Delta::Text("x".into())).collect();
        sub(name, builder([Turn::deltas(deltas)]).build())
    });
    let caller = builder([
        Turn::tool_calls(names.map(|name| task(name, name))),
        Turn::text("ok"),
    ])
    .tools(registry(workers))
    .build();
    let mut run = caller.run("s", Message::user("go"));
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    while let Some(ev) = run.next().await {
        let (Some(source), EventKind::Content(_)) = (&ev.source, &ev.kind) else {
            continue;
        };
        *seen.entry(source.to_string()).or_default() += 1;
        // While all are talking, none gets ahead by more than a turn or two.
        let (min, max) = (seen.values().min().unwrap(), seen.values().max().unwrap());
        if *max < CHUNKS && seen.len() == names.len() {
            assert!(max - min <= 2, "{seen:?}");
        }
    }
    assert!(seen.values().all(|n| *n == CHUNKS), "{seen:?}");
}

#[tokio::test]
async fn a_call_started_early_keeps_its_events_until_it_is_announced() {
    let mut tools = Registry::builder();
    suada_tools::register_task_list(&mut tools, Arc::new(suada_tools::InMemoryTaskLists::new()))
        .unwrap();
    let list = Turn::tool_calls([ToolCall::new("c", "list_tasks", "{}")]);
    let agent = builder([list, Turn::text("ok")])
        .tools(tools.build().unwrap())
        .speculative_tools(true)
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    let at = |of: fn(&EventKind) -> bool| events.iter().position(|e| of(&e.kind));
    let called = at(|k| matches!(k, EventKind::ToolCall(c) if c.reused)).unwrap();
    let listed = at(|k| matches!(k, EventKind::TaskList(_))).unwrap();
    assert!(called < listed);
}

#[tokio::test]
async fn a_worker_is_priced_as_its_caller_and_remembers_for_the_user() {
    let scopes = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&scopes);
    let notes = Arc::new(suada_memory::InMemoryNotes::new());
    // What these would learn from is not stored: they are never asked.
    let never = Arc::new(ScriptedProvider::new([
        Turn::text("asked"),
        Turn::text("asked"),
    ]));
    let one = std::num::NonZeroUsize::MIN;
    let worker = builder([costly("done")])
        .memory(notes.clone(), suada_agent::MemoryConfig::new())
        .memory_scope(move |key: &str| {
            seen.lock().unwrap().push(key.to_owned());
            Some(key.to_owned())
        })
        .memory_consolidator(
            suada_agent::Consolidator::new(never.clone(), notes).with_min_messages(one),
        )
        .profile_summarizer(
            suada_agent::ProfileSummarizer::new(never.clone()).with_schedule(one, one),
        )
        .build();
    let caller = builder(delegating("worker"))
        .tools(registry([sub("worker", worker.clone())]))
        .pricing("big", suada_agent::ModelPricing::new(1.0, 1.0))
        .build();
    let events: Vec<Event> = caller.run("s", Message::user("go")).collect().await;
    worker.shutdown().await;
    let cost = events.iter().find_map(|e| match &e.kind {
        EventKind::RunCost(cost) if e.source.is_some() => Some(cost.usd),
        _ => None,
    });
    assert!(cost.unwrap() > 0.0);
    assert_eq!(*scopes.lock().unwrap(), ["s"]);
    assert_eq!(never.turns_taken(), 0);
}

#[tokio::test]
async fn a_report_names_the_last_call_refused() {
    let call = |id: &str, tool: &str| Turn::tool_calls([ToolCall::new(id, tool, "{}")]);
    let worker = builder([
        call("1", "first"),
        call("2", "second"),
        Turn::text("gave up"),
    ])
    .tools(registry([gated("first"), gated("second")]))
    .build();
    let sessions = Arc::new(InMemorySessions::new());
    let llm = Arc::new(ScriptedProvider::new(delegating("worker")));
    let caller = Agent::builder(llm, sessions.clone())
        .tools(registry([sub("worker", worker)]))
        .approver(|_: ApprovalRequest| std::future::ready(Decision::Deny))
        .build();
    caller.answer("s", Message::user("go")).await.unwrap();
    let report = reports(&sessions).await.remove(0);
    assert!(
        report.contains("second") && !report.contains("first"),
        "{report}"
    );
}

#[tokio::test]
async fn a_worker_stopped_by_a_passing_fault_may_be_tried_again() {
    let down = || suada_core::LlmError::Transport {
        provider: "p".into(),
        source: "down".into(),
    };
    let worker = builder([Turn::fail(down)])
        .retry(suada_agent::RetryPolicy::new(0))
        .build();
    let tool = sub("worker", worker);
    let args = serde_json::value::RawValue::from_string(r#"{"task_description":"x"}"#.into());
    let err = tool.call(&args.unwrap(), &ToolCx::new("c")).await;
    assert_eq!(
        err.unwrap_err().kind(),
        suada_tools::ToolErrorKind::Transient
    );
}
