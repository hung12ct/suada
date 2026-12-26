//! Behavior the Go fixtures cannot show: cancellation by drop, progress
//! from other tasks, the blocking API, concurrent sessions, and where
//! speculative tool calls and model-call retry deliberately depart from Go,
//! and the compactor end to end.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{FutureExt as _, StreamExt as _, stream};
use serde_json::value::RawValue;
use suada_agent::{Agent, AgentError, RetryPolicy};
use suada_core::event::{Event, EventKind};
use suada_core::{
    BoxFuture, BoxStream, Delta, GenerateRequest, INTERRUPTED_TOOL_RESULT, IncompleteKind,
    LlmError, LlmProvider, Message, Role, SessionError, SessionManager, TokenUsage, ToolCall,
    ToolChoice,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::{
    Degradation, Registry, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput, ToolSchema,
};

/// A tool whose body is a closure over its context, for tests that need to
/// see or hold the call.
struct TestTool<F> {
    descriptor: ToolDescriptor,
    body: F,
}

impl<F> TestTool<F>
where
    F: Fn(ToolCx) -> BoxFuture<'static, Result<ToolOutput, ToolError>> + Send + Sync,
{
    /// A read-only tool, so speculation may start it.
    fn new(name: &str, body: F) -> Self {
        Self {
            descriptor: ToolDescriptor::new(name, "test tool", ToolSchema::object())
                .with_read_only(true),
            body,
        }
    }

    /// The same tool, declared to have side effects.
    fn with_side_effects(mut self) -> Self {
        self.descriptor = self.descriptor.with_read_only(false);
        self
    }
}

impl<F> Tool for TestTool<F>
where
    F: Fn(ToolCx) -> BoxFuture<'static, Result<ToolOutput, ToolError>> + Send + Sync,
{
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        _: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        (self.body)(cx.clone())
    }
}

fn registry(tool: impl Tool + 'static) -> Registry {
    let mut builder = Registry::builder();
    builder.register(tool).unwrap();
    builder.build().unwrap()
}

fn call(name: &str) -> Turn {
    Turn::tool_calls([ToolCall::new("call_1", name, "{}")])
}

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(Event::wire_type).collect()
}

/// Sets its flag when dropped: proves a tool's future was cancelled.
struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn dropping_the_stream_cancels_the_tool_and_the_next_run_repairs_the_turn() {
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    let hang = TestTool::new("hang", move |_| {
        let guard = DropFlag(Arc::clone(&flag));
        Box::pin(async move {
            let _guard = guard;
            std::future::pending::<()>().await;
            Ok(ToolOutput::default())
        })
    });
    let llm = Arc::new(ScriptedProvider::new([
        call("hang"),
        Turn::text("recovered"),
    ]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry(hang))
        .build();

    let mut run = agent.run("s", Message::user("go"));
    loop {
        let ev = run.next().await.unwrap();
        if matches!(ev.kind, EventKind::ToolCall(_)) {
            break;
        }
    }
    // The announcement precedes the call; one more poll starts the tool.
    assert!(
        run.next().now_or_never().is_none(),
        "the tool never finishes"
    );
    assert!(!dropped.load(Ordering::SeqCst));
    drop(run);
    assert!(
        dropped.load(Ordering::SeqCst),
        "tool future outlived the stream"
    );

    let stored = sessions.history("s").await.unwrap();
    assert_eq!(
        stored.last().unwrap().tool_calls.len(),
        1,
        "request saved before the tool ran"
    );

    let answer = agent.answer("s", Message::user("again?")).await.unwrap();
    assert_eq!(answer, "recovered");
    let stored = sessions.history("s").await.unwrap();
    let repaired = stored.iter().find(|m| m.role == Role::Tool).unwrap();
    assert_eq!(repaired.content, INTERRUPTED_TOOL_RESULT);
    assert!(repaired.is_error);
}

#[tokio::test]
async fn results_of_finished_calls_survive_a_cancel_mid_turn() {
    let quick = TestTool::new("quick", |_| Box::pin(async { Ok(ToolOutput::text("ran")) }));
    let hang = TestTool::new("hang", |_| {
        Box::pin(async {
            std::future::pending::<()>().await;
            Ok(ToolOutput::default())
        })
    });
    let mut tools = Registry::builder();
    tools.register(quick).unwrap();
    tools.register(hang).unwrap();
    let llm = Arc::new(ScriptedProvider::new([Turn::tool_calls([
        ToolCall::new("c1", "quick", "{}"),
        ToolCall::new("c2", "hang", "{}"),
    ])]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(tools.build().unwrap())
        .build();

    let mut run = agent.run("s", Message::user("go"));
    let mut announced = 0;
    while announced < 2 {
        if matches!(run.next().await.unwrap().kind, EventKind::ToolCall(_)) {
            announced += 1;
        }
    }
    assert!(run.next().now_or_never().is_none(), "the second tool hangs");
    drop(run);

    let stored = sessions.history("s").await.unwrap();
    let last = stored.last().unwrap();
    assert_eq!(last.tool_call_id.as_deref(), Some("c1"));
    assert_eq!(last.content, "ran");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn progress_from_another_task_reaches_the_stream() {
    let progress = TestTool::new("slow", |cx| {
        Box::pin(async move {
            let reporter = tokio::spawn(async move {
                cx.report_progress("halfway");
            });
            reporter.await.unwrap();
            Ok(ToolOutput::text("finished"))
        })
    });
    let llm = Arc::new(ScriptedProvider::new([call("slow"), Turn::text("ok")]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(registry(progress))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    let correlation = events.iter().find_map(|e| match &e.kind {
        EventKind::ToolCall(c) => Some(c.id.clone()),
        _ => None,
    });
    let progress = events.iter().find_map(|e| match &e.kind {
        EventKind::ToolProgress(p) => Some(p.clone()),
        _ => None,
    });
    let progress = progress.expect("progress event");
    assert_eq!(progress.message, "halfway");
    assert_eq!(progress.name, "slow");
    assert_eq!(Some(progress.tool_call_id), correlation);
    assert_eq!(kinds(&events).last(), Some(&"done"));
}

#[tokio::test]
async fn answer_returns_the_text_or_the_typed_error() {
    let llm = Arc::new(ScriptedProvider::new([Turn::deltas([
        Delta::Text("Hel".into()),
        Delta::Text("lo".into()),
    ])]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    assert_eq!(
        agent.answer("s", Message::user("hi")).await.unwrap(),
        "Hello"
    );

    let looping = Arc::new(ScriptedProvider::new([]).with_default(call("missing")));
    let agent = Agent::builder(looping, Arc::new(InMemorySessions::new()))
        .max_iters(NonZeroU32::new(2).unwrap())
        .build();
    let err = agent.answer("s", Message::user("hi")).await.unwrap_err();
    assert!(
        matches!(err, AgentError::MaxIterations { limit: 2 }),
        "{err}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_runs_on_one_session_keep_every_turn() {
    // Each reply takes a while, so without the per-key lock every run
    // loads the same history and the last save wins.
    let llm = Arc::new(ScriptedProvider::new([]).with_default(Turn::func(|_| {
        Box::pin(stream::once(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            Ok(Delta::Text("ok".into()))
        }))
    })));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone()).build();
    let runs: Vec<_> = (0..8)
        .map(|i| {
            let agent = agent.clone();
            tokio::spawn(async move { agent.answer("s", Message::user(format!("q{i}"))).await })
        })
        .collect();
    for run in runs {
        assert_eq!(run.await.unwrap().unwrap(), "ok");
    }
    let stored = sessions.history("s").await.unwrap();
    let mut asked: Vec<_> = stored
        .iter()
        .filter(|m| m.role == Role::User)
        .map(|m| m.content.as_str())
        .collect();
    asked.sort_unstable();
    assert_eq!(asked, ["q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7"]);
    assert_eq!(stored.len(), 16);
}

#[tokio::test]
async fn an_input_that_cannot_start_a_run_is_refused_and_not_stored() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("unused")]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm.clone(), sessions.clone()).build();
    for input in [
        Message::assistant("I said this"),
        Message::tool_result("nobody_asked", "42"),
    ] {
        let err = agent.answer("s", input).await.unwrap_err();
        assert!(matches!(err, AgentError::InvalidInput { .. }), "{err}");
    }
    assert_eq!(sessions.history("s").await.unwrap(), []);
    assert_eq!(llm.turns_taken(), 0);
}

#[tokio::test]
async fn a_tool_result_input_answers_a_pending_call() {
    // The host ran the call itself and delivers its result.
    let sessions = Arc::new(InMemorySessions::new());
    let pending = vec![
        Message::user("deploy?"),
        Message::assistant_tool_calls("", vec![ToolCall::new("d1", "deploy", "{}")]),
    ];
    sessions.save_history("s", &pending).await.unwrap();
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Deployed.")]));
    let agent = Agent::builder(llm, sessions.clone()).build();
    let answer = agent.answer("s", Message::tool_result("d1", "ok")).await;
    assert_eq!(answer.unwrap(), "Deployed.");
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored[2].tool_call_id.as_deref(), Some("d1"));
    assert_eq!(stored[2].content, "ok");
    // Answered now: the same result again is refused.
    let again = agent.answer("s", Message::tool_result("d1", "ok")).await;
    assert!(matches!(again, Err(AgentError::InvalidInput { .. })));
}

#[tokio::test]
async fn answer_leaves_out_text_streamed_before_a_tool_call() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::deltas([
            Delta::Text("Let me compute.".into()),
            Delta::ToolCall(ToolCall::new("c1", "calc", "{}")),
        ]),
        Turn::deltas([Delta::Text("It is ".into()), Delta::Text("42.".into())]),
    ]));
    let calc = TestTool::new("calc", |_| Box::pin(async { Ok(ToolOutput::text("42")) }));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(registry(calc))
        .build();
    assert_eq!(
        agent.answer("s", Message::user("6*7?")).await.unwrap(),
        "It is 42."
    );
}

/// Such a call has no `tool_call` event.
#[tokio::test]
async fn answer_leaves_out_text_streamed_before_a_refused_call() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::deltas([
            Delta::Text("I will refund it.".into()),
            Delta::ToolCall(ToolCall::new("c1", "no_such_tool", "{}")),
        ]),
        Turn::deltas([Delta::Text("Sorry, no.".into())]),
    ]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    let answer = agent.answer("s", Message::user("refund")).await.unwrap();
    assert_eq!(answer, "Sorry, no.");
}

#[tokio::test]
async fn error_event_carries_the_typed_error_and_usage_survives_a_failure() {
    let llm = Arc::new(ScriptedProvider::new([Turn::func(|_| {
        Box::pin(stream::iter([
            Ok(Delta::Usage(TokenUsage::new(40, 7))),
            Err(LlmError::Transport {
                provider: "fake".into(),
                source: "reset".into(),
            }),
        ]))
    })]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(kinds(&events), ["session_created", "usage", "error"]);
    let EventKind::Error(err) = &events[2].kind else {
        panic!("not an error event");
    };
    assert_eq!(
        err.message,
        "agent: LLM generation failed: fake: request did not complete: reset"
    );
    let typed = err.error.as_deref().unwrap().downcast_ref::<AgentError>();
    assert!(matches!(typed, Some(AgentError::Llm(_))));
}

#[tokio::test]
async fn thoughts_are_omitted_when_disabled() {
    let llm = Arc::new(ScriptedProvider::new([Turn::deltas([
        Delta::Thought("thinking".into()),
        Delta::Text("ok".into()),
    ])]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .emit_thoughts(false)
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(kinds(&events), ["session_created", "content", "done"]);
}

#[tokio::test]
async fn a_cap_of_one_still_announces_the_soft_landing() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("ok")]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .max_iters(NonZeroU32::MIN)
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(
        kinds(&events),
        ["session_created", "thought", "content", "done"]
    );
}

/// Succeeds for the first `ok` saves, then fails.
struct FailAfter {
    inner: InMemorySessions,
    ok: usize,
    saves: AtomicUsize,
}

impl SessionManager for FailAfter {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        self.inner.history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        if self.saves.fetch_add(1, Ordering::SeqCst) < self.ok {
            return self.inner.save_history(key, messages);
        }
        Box::pin(std::future::ready(Err(SessionError::Storage {
            backend: "test".into(),
            source: "gone".into(),
        })))
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<
        'a,
        Result<std::collections::BTreeMap<String, suada_core::AsyncTask>, SessionError>,
    > {
        self.inner.async_tasks(key)
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a std::collections::BTreeMap<String, suada_core::AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.save_async_tasks(key, tasks)
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.delete(key)
    }
}

#[tokio::test(start_paused = true)]
async fn results_that_finish_together_are_saved_together() {
    let (calls, peak) = (Arc::default(), Arc::default());
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls(
            (1..=4)
                .map(|i| ToolCall::new(format!("c{i}"), "count", "{}"))
                .collect::<Vec<_>>(),
        ),
        Turn::text("done"),
    ]));
    let sessions = Arc::new(FailAfter {
        inner: InMemorySessions::new(),
        ok: usize::MAX,
        saves: AtomicUsize::new(0),
    });
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry(counting("count", &calls, &peak)))
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    // The four calls sleep alike and finish at one instant: input, tool
    // calls, one save for the four results, the answer.
    assert_eq!(sessions.saves.load(Ordering::SeqCst), 4);
    let stored = sessions.inner.history("s").await.unwrap();
    assert_eq!(stored.iter().filter(|m| m.role == Role::Tool).count(), 4);
}

#[tokio::test]
async fn an_answer_that_cannot_be_saved_ends_in_an_error_not_done() {
    let sessions = Arc::new(FailAfter {
        inner: InMemorySessions::new(),
        ok: 1,
        saves: AtomicUsize::new(0),
    });
    let llm = Arc::new(ScriptedProvider::new([Turn::text("lost")]));
    let agent = Agent::builder(llm, sessions).build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(kinds(&events), ["session_created", "content", "error"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_agent_serves_concurrent_sessions() {
    let echo = TestTool::new("echo", |cx| {
        Box::pin(async move {
            tokio::task::yield_now().await;
            Ok(ToolOutput::text(cx.call_id.to_string()))
        })
    });
    let llm = Arc::new(ScriptedProvider::new([]).with_default(Turn::func(|req| {
        // Answer once the turn has a tool result, else call the tool.
        let answered = req.messages.last().is_some_and(|m| m.role == Role::Tool);
        let delta = if answered {
            Delta::Text("done".into())
        } else {
            Delta::ToolCall(ToolCall::new("c", "echo", "{}"))
        };
        Box::pin(stream::iter([Ok(delta)]))
    })));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry(echo))
        .build();
    let runs = (0..32).map(|i| {
        let agent = agent.clone();
        tokio::spawn(async move { agent.answer(&format!("s{i}"), Message::user("go")).await })
    });
    for run in runs {
        assert_eq!(run.await.unwrap().unwrap(), "done");
    }
    for i in 0..32 {
        let history = sessions.history(&format!("s{i}")).await.unwrap();
        assert_eq!(history.len(), 4, "s{i}");
    }
}

/// A tool that counts its calls and tracks how many run at once.
fn counting(name: &str, calls: &Arc<AtomicUsize>, peak: &Arc<AtomicUsize>) -> impl Tool + 'static {
    let (calls, peak) = (Arc::clone(calls), Arc::clone(peak));
    let in_flight = Arc::new(AtomicUsize::new(0));
    TestTool::new(name, move |_| {
        let (calls, peak, in_flight) = (calls.clone(), peak.clone(), in_flight.clone());
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(10)).await;
            in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(ToolOutput::text("counted"))
        })
    })
}

// Go speculates every eligible call and discards the ones the per-turn cap
// then drops, after their side effects have happened.
#[tokio::test(start_paused = true)]
async fn speculation_never_runs_a_call_the_per_turn_cap_drops() {
    let (calls, peak) = (Arc::default(), Arc::default());
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "count", "{}"),
            ToolCall::new("c2", "count", "{}"),
        ]),
        Turn::text("done"),
    ]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry(counting("count", &calls, &peak)))
        .speculative_tools(true)
        .max_tool_calls_per_turn(NonZeroUsize::MIN)
        .build();
    assert_eq!(
        agent.answer("s", Message::user("go")).await.unwrap(),
        "done"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let stored = sessions.history("s").await.unwrap();
    let dropped = stored
        .iter()
        .find(|m| m.tool_call_id.as_deref() == Some("c2"));
    assert!(dropped.is_some_and(|m| m.is_error));
}

#[tokio::test(start_paused = true)]
async fn speculative_calls_count_toward_the_parallel_cap() {
    let (calls, peak) = (Arc::default(), Arc::default());
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "count", r#"{"n":1}"#),
            ToolCall::new("c2", "count", r#"{"n":2}"#),
            ToolCall::new("c3", "count", r#"{"n":3}"#),
        ]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(registry(counting("count", &calls, &peak)))
        .speculative_tools(true)
        .max_parallel_tool_calls(NonZeroUsize::new(2))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    assert_eq!(kinds(&events).last(), Some(&"done"));
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(peak.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_failed_response_cancels_its_speculative_calls() {
    let started = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let (s, d) = (started.clone(), dropped.clone());
    let hang = TestTool::new("hang", move |_| {
        let (s, d) = (s.clone(), d.clone());
        Box::pin(async move {
            s.store(true, Ordering::SeqCst);
            let _flag = DropFlag(d);
            std::future::pending::<()>().await;
            Ok(ToolOutput::default())
        })
    });
    // The call completes, the stream stalls once (so the speculation gets
    // polled), then the response fails.
    let llm = Arc::new(ScriptedProvider::new([Turn::func(|_| {
        let call = stream::iter([Ok(Delta::ToolCall(ToolCall::new("c1", "hang", "{}")))]);
        let fail = stream::once(async {
            tokio::task::yield_now().await;
            Err(LlmError::Transport {
                provider: "test".into(),
                source: "connection reset".into(),
            })
        });
        Box::pin(call.chain(fail))
    })]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(registry(hang))
        .speculative_tools(true)
        .build();
    let err = agent.answer("s", Message::user("go")).await.unwrap_err();
    assert!(matches!(err, AgentError::Llm(_)), "{err:?}");
    assert!(started.load(Ordering::SeqCst), "the call started early");
    assert!(dropped.load(Ordering::SeqCst), "and was cancelled");
}

#[tokio::test]
async fn a_tool_with_side_effects_is_never_started_early() {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let send = TestTool::new("send", move |_| {
        seen.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(ToolOutput::default()) })
    })
    .with_side_effects();
    // The call streams, then the response fails: an early start would have
    // sent it for a response the model never finished.
    let llm = Arc::new(ScriptedProvider::new([Turn::func(|_| {
        let call = stream::iter([Ok(Delta::ToolCall(ToolCall::new("c1", "send", "{}")))]);
        let fail = stream::once(async {
            tokio::task::yield_now().await;
            Err(LlmError::Transport {
                provider: "test".into(),
                source: "connection reset".into(),
            })
        });
        Box::pin(call.chain(fail))
    })]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(registry(send))
        .speculative_tools(true)
        .build();
    assert!(agent.answer("s", Message::user("go")).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// What one request asked of the model.
#[derive(Debug, Clone, PartialEq)]
struct Sent {
    /// The request forbade calling them.
    forbidden: bool,
    tools: usize,
    last: Message,
}

/// A scripted provider that records the shape of every request.
struct Watching {
    inner: ScriptedProvider,
    sent: std::sync::Mutex<Vec<Sent>>,
}

impl Watching {
    fn new(turns: impl IntoIterator<Item = Turn>) -> Arc<Self> {
        Arc::new(Self {
            inner: ScriptedProvider::new(turns),
            sent: std::sync::Mutex::default(),
        })
    }

    fn sent(&self) -> Vec<Sent> {
        self.sent.lock().unwrap().clone()
    }
}

impl LlmProvider for Watching {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.sent.lock().unwrap().push(Sent {
            forbidden: req.tool_choice == ToolChoice::None,
            tools: req.tools.len(),
            last: req.messages.last().cloned().unwrap(),
        });
        self.inner.stream(req)
    }
}

/// An agent capped at one tool call per run, with a `lookup` tool.
fn capped(llm: Arc<Watching>, sessions: Arc<InMemorySessions>, max_iters: u32) -> Agent {
    let lookup = TestTool::new("lookup", |_| Box::pin(async { Ok(ToolOutput::text("42")) }));
    Agent::builder(llm, sessions)
        .tools(registry(lookup))
        .max_tool_calls_per_run(NonZeroU32::MIN)
        .max_iters(NonZeroU32::new(max_iters).unwrap())
        .build()
}

#[tokio::test]
async fn the_closing_call_forbids_tools_but_still_sends_them_with_the_hint() {
    let llm = Watching::new([call("lookup"), Turn::text("It is 42.")]);
    let sessions = Arc::new(InMemorySessions::new());
    let agent = capped(llm.clone(), sessions.clone(), 15);
    assert_eq!(
        agent.answer("s", Message::user("x?")).await.unwrap(),
        "It is 42."
    );

    let sent = llm.sent();
    assert_eq!(sent.len(), 2);
    assert!(!sent[0].forbidden);
    assert_eq!((sent[1].forbidden, sent[1].tools), (true, 1));
    assert_eq!(sent[1].last.role, Role::System);
    assert!(sent[1].last.content.starts_with("[tool-budget]"));
    assert!(
        sent[1]
            .last
            .content
            .contains("Do not claim work that did not happen")
    );

    let stored = sessions.history("s").await.unwrap();
    assert!(
        stored
            .iter()
            .all(|m| !m.content.starts_with("[tool-budget]"))
    );
    assert_eq!(stored.last().unwrap().content, "It is 42.");
}

#[tokio::test]
async fn a_closing_reply_that_still_calls_tools_is_rejected_unrun() {
    let llm = Watching::new([call("lookup"), call("lookup")]);
    let sessions = Arc::new(InMemorySessions::new());
    let agent = capped(llm, sessions.clone(), 15);
    let events: Vec<Event> = agent.run("s", Message::user("x?")).collect().await;
    let kinds = kinds(&events);
    assert_eq!(kinds.iter().filter(|k| **k == "tool_call_ready").count(), 1);
    assert_eq!(kinds.iter().filter(|k| **k == "tool_call").count(), 1);
    let Some(EventKind::Error(err)) = events.last().map(|e| &e.kind) else {
        panic!("run must end in an error: {kinds:?}");
    };
    assert_eq!(err.message, "agent: cumulative tool-call cap exceeded: 1/1");
    // Nothing of the closing reply is stored: the turn ends on the result.
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().role, Role::Tool);
}

#[tokio::test]
async fn an_empty_closing_reply_is_not_an_answer() {
    let llm = Watching::new([call("lookup"), Turn::text("  ")]);
    let agent = capped(llm, Arc::new(InMemorySessions::new()), 15);
    let err = agent.answer("s", Message::user("x?")).await.unwrap_err();
    assert!(
        matches!(err, AgentError::ToolCallsExhausted { used: 1, limit: 1 }),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_cap_on_the_last_iteration_ends_without_another_call() {
    let llm = Watching::new([call("lookup"), Turn::text("unreachable")]);
    let agent = capped(llm.clone(), Arc::new(InMemorySessions::new()), 1);
    let events: Vec<Event> = agent.run("s", Message::user("x?")).collect().await;
    assert_eq!(llm.sent().len(), 1);
    let kinds = kinds(&events);
    assert!(!kinds.contains(&"max_iters_reached"), "{kinds:?}");
    assert!(
        !events.iter().any(
            |e| matches!(&e.kind, EventKind::Thought(t) if t.message.contains("Tool-call budget"))
        ),
        "no closing call is announced when none can happen"
    );
    assert_eq!(kinds.last(), Some(&"error"));
}

fn retrying(llm: ScriptedProvider, policy: RetryPolicy) -> (Agent, Arc<InMemorySessions>) {
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(Arc::new(llm), sessions.clone())
        .retry(policy)
        .build();
    (agent, sessions)
}

#[tokio::test(start_paused = true)]
async fn retry_skips_errors_that_fail_the_same_way_every_time() {
    // Go retries these too; a bad key or request would fail every attempt.
    let auth = || LlmError::Auth {
        provider: "test".into(),
        message: "invalid x-api-key".into(),
    };
    let llm = ScriptedProvider::new([Turn::fail(auth), Turn::text("never sent")]);
    let (agent, _) = retrying(llm, RetryPolicy::new(3));
    let events: Vec<_> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(kinds(&events), ["session_created", "error"]);
}

#[tokio::test(start_paused = true)]
async fn retry_waits_as_long_as_the_server_asks() {
    let busy = || LlmError::Status {
        provider: "test".into(),
        status: 429,
        message: "slow down".into(),
        kind: None,
        code: None,
        request_id: None,
        retry_after: Some(Duration::from_secs(3)),
    };
    let llm = ScriptedProvider::new([Turn::fail(busy), Turn::text("ok")]);
    let policy = RetryPolicy::new(1).with_base_delay(Duration::from_millis(10));
    let (agent, _) = retrying(llm, policy);
    let start = tokio::time::Instant::now();
    let answer = agent.answer("s", Message::user("hi")).await.unwrap();
    assert_eq!(answer, "ok");
    assert_eq!(start.elapsed(), Duration::from_secs(3));
}

#[tokio::test(start_paused = true)]
async fn a_retry_reports_what_its_discarded_speculations_half_did() {
    let publish = TestTool::new("publish", |_| {
        Box::pin(async {
            let partial = Degradation::new("index not updated");
            Ok(ToolOutput::text("posted").with_degradation(partial))
        })
    });
    // The call completes and the speculation finishes during the stall;
    // then the response fails and the retry answers without tools.
    let flaky = Turn::func(|_| {
        let call = stream::iter([Ok(Delta::ToolCall(ToolCall::new("c1", "publish", "{}")))]);
        let fail = stream::once(async {
            tokio::task::yield_now().await;
            Err(LlmError::Status {
                provider: "test".into(),
                status: 503,
                message: "unavailable".into(),
                kind: None,
                code: None,
                request_id: None,
                retry_after: None,
            })
        });
        Box::pin(call.chain(fail))
    });
    let llm = ScriptedProvider::new([flaky, Turn::text("done")]);
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(Arc::new(llm), sessions.clone())
        .tools(registry(publish))
        .speculative_tools(true)
        .retry(RetryPolicy::new(1))
        .build();
    let events: Vec<_> = agent.run("s", Message::user("go")).collect().await;
    // A tool call reached the consumer, so the response is not retried:
    // the run fails, and still reports the work the speculation did.
    assert_eq!(
        kinds(&events),
        ["session_created", "tool_call_ready", "degraded", "error"]
    );
    let history = sessions.history("s").await.unwrap();
    assert_eq!(
        history,
        [Message::user("go")],
        "the speculation's result was never stored"
    );
}

#[tokio::test(start_paused = true)]
async fn a_stream_that_fails_before_any_output_is_retried_with_fresh_speculation() {
    let runs = Arc::new(AtomicUsize::new(0));
    let r = runs.clone();
    let lookup = TestTool::new("lookup", move |_| {
        r.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(ToolOutput::text("found")) })
    });
    let fail = || LlmError::Transport {
        provider: "test".into(),
        source: "connection reset".into(),
    };
    let llm = ScriptedProvider::new([Turn::fail(fail), call("lookup"), Turn::text("found it")]);
    let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new()))
        .tools(registry(lookup))
        .speculative_tools(true)
        .retry(RetryPolicy::new(2))
        .build();
    let events: Vec<_> = agent.run("s", Message::user("go")).collect().await;
    assert_eq!(
        kinds(&events),
        [
            "session_created",
            "thought",
            "tool_call_ready",
            "tool_call",
            "thought",
            "content",
            "done"
        ]
    );
    assert_eq!(runs.load(Ordering::SeqCst), 1, "the call ran once");
}

/// An agent with a two-message window and `summarizer` as its compactor,
/// after two exchanges: the third run outgrows the window.
async fn compacting(summarizer: ScriptedProvider) -> (Agent, Arc<InMemorySessions>) {
    let llm = Arc::new(ScriptedProvider::new([]).with_default(Turn::text("ok")));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, Arc::clone(&sessions) as Arc<dyn SessionManager>)
        .history_window(NonZeroUsize::new(2).unwrap())
        .compactor(suada_agent::Compactor::new(Arc::new(summarizer)))
        .build();
    for input in ["u0", "u1"] {
        agent.answer("s", Message::user(input)).await.unwrap();
    }
    (agent, sessions)
}

#[tokio::test]
async fn a_compaction_stores_its_record_with_the_input() {
    let summarizer = ScriptedProvider::new([Turn::text("the summary")]);
    let (agent, sessions) = compacting(summarizer).await;
    let events: Vec<Event> = agent.run("s", Message::user("u2")).collect().await;
    assert_eq!(kinds(&events), ["compacted", "content", "done"]);
    let stored = sessions.history("s").await.unwrap();
    let record = &stored[2];
    assert_eq!(record.content, "the summary");
    assert_eq!(record.compaction.as_ref().map(|c| c.summarized), Some(2));
    // The newest half window is kept, cut back to a user message.
    assert_eq!(
        stored[3].content, "u1",
        "the record precedes the kept turns"
    );
}

#[tokio::test]
async fn a_summary_cut_by_its_token_cap_is_kept() {
    let summarizer = ScriptedProvider::new([Turn::func(|req| {
        // The cap follows the default 6000-character summary limit.
        assert_eq!(req.max_tokens.map(NonZeroU32::get), Some(6000));
        stream::iter([
            Ok(Delta::Text("a long summ".into())),
            Err(LlmError::Incomplete {
                provider: "test".into(),
                reason: "max_tokens".into(),
                kind: IncompleteKind::Truncated,
                max_tokens: Some(6000),
                partial_tool_call: false,
            }),
        ])
        .boxed()
    })]);
    let (agent, sessions) = compacting(summarizer).await;
    let events: Vec<Event> = agent.run("s", Message::user("u2")).collect().await;
    assert_eq!(kinds(&events), ["compacted", "content", "done"]);
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored[2].content, "a long summ");
}

#[tokio::test]
async fn a_long_tool_loop_is_compacted_mid_run_and_keeps_its_task() {
    let lookup = TestTool::new("lookup", |_| Box::pin(async { Ok(ToolOutput::text("r")) }));
    // Six rounds, then an answer; each request is recorded.
    let sent = Arc::new(Mutex::new(Vec::<Vec<Message>>::new()));
    let turns: Vec<Turn> = (0..7)
        .map(|i| {
            let sent = Arc::clone(&sent);
            Turn::func(move |req| {
                sent.lock().unwrap().push(req.messages.to_vec());
                let delta = if i < 6 {
                    let args = format!(r#"{{"n":{i}}}"#);
                    Delta::ToolCall(ToolCall::new(format!("c{i}"), "lookup", args))
                } else {
                    Delta::Text("done".into())
                };
                stream::iter([Ok(delta)]).boxed()
            })
        })
        .collect();
    let summarizer = ScriptedProvider::new([]).with_default(Turn::text("rounds so far"));
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("s"));
    let agent = Agent::builder(Arc::new(ScriptedProvider::new(turns)), sessions.clone())
        .tools(registry(lookup))
        .history_window(NonZeroUsize::new(4).unwrap())
        .compactor(suada_agent::Compactor::new(Arc::new(summarizer)))
        // Every result reads "r", which is what the detector looks for.
        .loop_detection(suada_agent::LoopPolicy::off())
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("task")).collect().await;
    assert!(kinds(&events).contains(&"compacted"));
    // Every request after the first compaction still opens with the task.
    for request in sent.lock().unwrap().iter() {
        let first = request.iter().find(|m| m.role != Role::System).unwrap();
        assert_eq!((first.role, first.content.as_str()), (Role::User, "task"));
    }
    // The record is stored with a copy of the task right after it.
    let stored = sessions.history("s").await.unwrap();
    let record = stored.iter().rposition(|m| m.compaction.is_some()).unwrap();
    assert_eq!(stored[record + 1].content, "task");
    assert_eq!(stored.last().unwrap().content, "done");
}

#[tokio::test]
async fn a_failed_compaction_is_reported_and_stores_nothing() {
    let down = || LlmError::Transport {
        provider: "test".into(),
        source: "down".into(),
    };
    let (agent, sessions) = compacting(ScriptedProvider::new([Turn::fail(down)])).await;
    let events: Vec<Event> = agent.run("s", Message::user("u2")).collect().await;
    // The window still bounds the request, and says so.
    assert_eq!(
        kinds(&events),
        ["compacted", "context_trace", "content", "done"]
    );
    let EventKind::Compacted(compacted) = &events[0].kind else {
        unreachable!()
    };
    assert_eq!(compacted.index, 0);
    assert!(
        compacted
            .error
            .as_deref()
            .unwrap()
            .starts_with("agent: compactor: ")
    );
    let stored = sessions.history("s").await.unwrap();
    assert!(stored.iter().all(|m| m.compaction.is_none()));
}
