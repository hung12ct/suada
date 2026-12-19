//! The `tracing` spans of a run, seen by a recording subscriber: one per
//! run, per model-call attempt and per tool call, nested under the run,
//! with their fields and outcomes.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use suada_agent::{
    Agent, AgentError, ApprovalRequest, Compactor, Consolidator, Decision, HookError, Reflection,
    RetryPolicy, TypedRequest, generate_typed,
};
use suada_core::{LlmError, Message, TokenUsage, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_memory::InMemoryNotes;
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, ToolError};
use tokio::time::Instant;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};
use tracing_core::span::Current;

/// One recorded span: its name, parent and fields as text.
#[derive(Debug, Clone)]
struct Recorded {
    name: &'static str,
    metadata: &'static Metadata<'static>,
    parent: Option<u64>,
    fields: BTreeMap<&'static str, String>,
    follows: Vec<u64>,
    handles: usize,
    /// When its last handle was dropped.
    closed: Option<Instant>,
}

/// Keeps every span it is told of; the current span is tracked per
/// thread by a stack, enough for these single-threaded runs.
#[derive(Default)]
struct Recorder {
    next: AtomicU64,
    spans: Mutex<BTreeMap<u64, Recorded>>,
    stack: Mutex<Vec<u64>>,
    events: Mutex<Vec<LoggedEvent>>,
}

/// The span an event was logged in, and its fields.
type LoggedEvent = (Option<u64>, BTreeMap<&'static str, String>);

struct Fields<'a>(&'a mut BTreeMap<&'static str, String>);

impl Visit for Fields<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.insert(field.name(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name(), value.to_owned());
    }
}

/// The subscriber the tests install, sharing the recorder they read.
struct Shared(Arc<Recorder>);

impl Subscriber for Shared {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let id = self.0.next.fetch_add(1, Ordering::SeqCst) + 1;
        let parent = attrs.parent().map(Id::into_u64).or_else(|| {
            attrs
                .is_contextual()
                .then(|| self.0.stack.lock().unwrap().last().copied())
                .flatten()
        });
        let mut fields = BTreeMap::new();
        attrs.record(&mut Fields(&mut fields));
        let span = Recorded {
            name: attrs.metadata().name(),
            metadata: attrs.metadata(),
            parent,
            fields,
            follows: Vec::new(),
            handles: 1,
            closed: None,
        };
        self.0.spans.lock().unwrap().insert(id, span);
        Id::from_u64(id)
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        let mut spans = self.0.spans.lock().unwrap();
        let span = spans.get_mut(&span.into_u64()).unwrap();
        values.record(&mut Fields(&mut span.fields));
    }

    fn record_follows_from(&self, span: &Id, follows: &Id) {
        let mut spans = self.0.spans.lock().unwrap();
        let span = spans.get_mut(&span.into_u64()).unwrap();
        span.follows.push(follows.into_u64());
    }

    fn event(&self, event: &Event<'_>) {
        let mut fields = BTreeMap::new();
        event.record(&mut Fields(&mut fields));
        let current = self.0.stack.lock().unwrap().last().copied();
        self.0.events.lock().unwrap().push((current, fields));
    }

    fn current_span(&self) -> Current {
        let Some(id) = self.0.stack.lock().unwrap().last().copied() else {
            return Current::none();
        };
        let metadata = self.0.spans.lock().unwrap()[&id].metadata;
        Current::new(Id::from_u64(id), metadata)
    }

    fn clone_span(&self, id: &Id) -> Id {
        let mut spans = self.0.spans.lock().unwrap();
        spans.get_mut(&id.into_u64()).unwrap().handles += 1;
        id.clone()
    }

    fn try_close(&self, id: Id) -> bool {
        let mut spans = self.0.spans.lock().unwrap();
        let span = spans.get_mut(&id.into_u64()).unwrap();
        span.handles -= 1;
        if span.handles == 0 {
            span.closed = Some(Instant::now());
        }
        span.handles == 0
    }

    fn enter(&self, span: &Id) {
        self.0.stack.lock().unwrap().push(span.into_u64());
    }

    fn exit(&self, _: &Id) {
        self.0.stack.lock().unwrap().pop();
    }
}

impl Recorder {
    fn named(&self, name: &str) -> Vec<(u64, Recorded)> {
        let spans = self.spans.lock().unwrap();
        spans
            .iter()
            .filter(|(_, s)| s.name == name)
            .map(|(id, s)| (*id, s.clone()))
            .collect()
    }
}

fn field<'a>(span: &'a Recorded, name: &str) -> &'a str {
    span.fields.get(name).map_or("", String::as_str)
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_run_traces_its_model_and_tool_calls() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "lookup", r#"{"q":"x"}"#),
            ToolCall::new("c2", "broken", "{}"),
        ])
        .with_usage(TokenUsage::new(100, 7)),
        Turn::text("It is 42.").with_usage(TokenUsage::new(120, 5)),
    ]));
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("lookup").with_result("42"))
        .unwrap();
    tools
        .register(FakeTool::new("broken").with_error(|| ToolError::other("boom")))
        .unwrap();
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(tools.build().unwrap())
        .build();
    agent
        .answer("s1", Message::user("what is x?"))
        .await
        .unwrap();

    let runs = recorder.named("agent.run");
    assert_eq!(runs.len(), 1);
    let (run_id, run) = &runs[0];
    assert_eq!(field(run, "session_key"), "s1");
    assert_eq!(field(run, "kind"), "input");
    assert_eq!(field(run, "outcome"), "done");
    assert_eq!(field(run, "last_iteration"), "1");

    let calls = recorder.named("agent.llm_call");
    assert_eq!(calls.len(), 2);
    for (i, (_, call)) in calls.iter().enumerate() {
        assert_eq!(call.parent, Some(*run_id));
        assert_eq!(field(call, "iteration"), i.to_string());
        assert_eq!(field(call, "attempt"), "0");
        assert_eq!(field(call, "outcome"), "ok");
    }
    assert_eq!(field(&calls[0].1, "input_tokens"), "100");
    assert_eq!(field(&calls[1].1, "output_tokens"), "5");

    let tools = recorder.named("agent.tool_call");
    let by_tool: BTreeMap<&str, &Recorded> =
        tools.iter().map(|(_, s)| (field(s, "tool"), s)).collect();
    assert_eq!(by_tool.len(), 2);
    assert!(tools.iter().all(|(_, s)| s.parent == Some(*run_id)));
    assert_eq!(field(by_tool["lookup"], "outcome"), "ok");
    assert_eq!(field(by_tool["lookup"], "call_id"), "c1");
    assert_eq!(field(by_tool["broken"], "outcome"), "error");
    assert_eq!(field(by_tool["broken"], "error"), "boom");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_failed_attempt_and_a_failed_run_say_why() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let down = || LlmError::Transport {
        provider: "test".into(),
        source: "connection reset".into(),
    };
    let llm = Arc::new(ScriptedProvider::new([Turn::fail(down), Turn::fail(down)]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .retry(RetryPolicy::new(1).with_jitter(false))
        .build();
    let started = Instant::now();
    assert!(agent.answer("s1", Message::user("hi")).await.is_err());

    let calls = recorder.named("agent.llm_call");
    let attempts: Vec<&str> = calls.iter().map(|(_, c)| field(c, "attempt")).collect();
    assert_eq!(attempts, ["0", "1"]);
    assert!(
        calls.iter().all(|(_, c)| field(c, "outcome") == "error"),
        "{calls:?}"
    );
    assert!(field(&calls[0].1, "error").ends_with("connection reset"));
    let (_, run) = &recorder.named("agent.run")[0];
    assert_eq!(field(run, "outcome"), "llm_error");
    assert!(field(run, "error").ends_with("connection reset"), "{run:?}");
    // The first attempt failed at once: its span does not cover the backoff.
    let closed: Vec<Instant> = calls.iter().map(|(_, c)| c.closed.unwrap()).collect();
    assert_eq!(closed[0], started);
    assert!(closed[1] > started);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn speculated_calls_and_critique_rounds_hang_under_the_run() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "lookup", "{}")]),
        Turn::text("draft"),
        Turn::text("better"),
    ]));
    let lookup = FakeTool::new("lookup")
        .with_descriptor(|d| d.with_read_only(true))
        .with_result("42");
    let mut tools = Registry::builder();
    tools.register(lookup).unwrap();
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(tools.build().unwrap())
        .speculative_tools(true)
        .reflect(Reflection::new(NonZeroU32::MIN))
        .build();
    agent.answer("s1", Message::user("hi")).await.unwrap();

    let run = recorder.named("agent.run")[0].0;
    // Started while the model call's span is current, yet not its child:
    // the tool may outlive that call.
    let tools = recorder.named("agent.tool_call");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].1.parent, Some(run));
    assert_eq!(field(&tools[0].1, "speculative"), "true");
    assert_eq!(field(&tools[0].1, "outcome"), "ok");
    let calls = recorder.named("agent.llm_call");
    let sources: Vec<&str> = calls.iter().map(|(_, c)| field(c, "source")).collect();
    assert_eq!(sources, ["", "", "reflect:1"]);
    assert!(calls.iter().all(|(_, c)| c.parent == Some(run)));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_dropped_run_leaves_its_outcome_empty() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    let mut run = agent.run("s1", Message::user("hi"));
    run.next().await.unwrap();
    drop(run);
    let (_, span) = &recorder.named("agent.run")[0];
    assert!(!span.fields.contains_key("outcome"), "{span:?}");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_run_waiting_on_approval_is_not_an_error() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([Turn::tool_calls([ToolCall::new(
        "c1", "pay", "{}",
    )])]));
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("pay").with_descriptor(|d| d.with_confirmation(true)))
        .unwrap();
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(tools.build().unwrap())
        .defer_approvals(true)
        .build();
    let result = agent.answer("s1", Message::user("pay")).await;
    assert!(matches!(result, Err(AgentError::ApprovalPending { .. })));
    let (_, run) = &recorder.named("agent.run")[0];
    assert_eq!(field(run, "outcome"), "approval_pending");
    assert!(!run.fields.contains_key("error"), "{run:?}");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_compaction_is_a_model_call_of_its_run() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([]).with_default(Turn::text("ok")));
    let summarizer = ScriptedProvider::new([
        Turn::text("  ").with_usage(TokenUsage::new(40, 1)),
        Turn::text("the summary").with_usage(TokenUsage::new(50, 4)),
    ]);
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .history_window(NonZeroUsize::new(2).unwrap())
        .compactor(Compactor::new(Arc::new(summarizer)))
        .build();
    // The third run outgrows the window; its summary fails, so the fourth
    // tries again.
    for input in ["u0", "u1", "u2", "u3"] {
        agent.answer("s1", Message::user(input)).await.unwrap();
    }
    let runs = recorder.named("agent.run");
    let compactions: Vec<Recorded> = recorder
        .named("agent.llm_call")
        .into_iter()
        .map(|(_, c)| c)
        .filter(|c| field(c, "source") == "compaction")
        .collect();
    assert_eq!(compactions.len(), 2);
    assert_eq!(compactions[0].parent, Some(runs[2].0));
    assert_eq!(field(&compactions[0], "outcome"), "error");
    assert!(field(&compactions[0], "error").ends_with("empty summary"));
    assert_eq!(field(&compactions[0], "input_tokens"), "40");
    assert_eq!(compactions[1].parent, Some(runs[3].0));
    assert_eq!(field(&compactions[1], "outcome"), "ok");
    assert_eq!(field(&compactions[1], "output_tokens"), "4");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_consolidation_follows_from_its_run_and_holds_its_model_calls() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Noted.")]));
    let curator = Arc::new(ScriptedProvider::new([
        Turn::text("not json").with_usage(TokenUsage::new(30, 2)),
        Turn::text(r#"{"notes":[{"key":"units","content":"metric","tags":[]}]}"#)
            .with_usage(TokenUsage::new(60, 9)),
    ]));
    let notes = Arc::new(InMemoryNotes::new());
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .memory(notes.clone(), suada_agent::MemoryConfig::new())
        .memory_consolidator(Consolidator::new(curator, notes).with_min_messages(NonZeroUsize::MIN))
        .build();
    agent
        .answer("s1", Message::user("use metric"))
        .await
        .unwrap();
    agent.shutdown().await;

    let run = recorder.named("agent.run")[0].0;
    let (id, done) = recorder.named("agent.consolidation").remove(0);
    assert_eq!((done.parent, &*done.follows), (None, &[run][..]));
    assert_eq!(field(&done, "session_key"), "s1");
    assert_eq!(field(&done, "outcome"), "ok");
    assert_eq!((field(&done, "before"), field(&done, "after")), ("0", "1"));
    // The reply that did not decode was billed too, as its own attempt.
    let calls: Vec<Recorded> = recorder
        .named("agent.llm_call")
        .into_iter()
        .map(|(_, c)| c)
        .filter(|c| c.parent == Some(id))
        .collect();
    let seen: Vec<(&str, &str)> = calls
        .iter()
        .map(|c| (field(c, "attempt"), field(c, "input_tokens")))
        .collect();
    assert_eq!(seen, [("0", "30"), ("1", "60")]);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_consolidation_says_when_it_was_skipped_or_failed() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let down = || LlmError::Transport {
        provider: "test".into(),
        source: "connection reset".into(),
    };
    let curator = Arc::new(ScriptedProvider::new([Turn::fail(down)]));
    let consolidator = Consolidator::new(curator, Arc::new(InMemoryNotes::new()))
        .with_min_messages(NonZeroUsize::new(2).unwrap());
    let said = [Message::user("hi"), Message::assistant("hello")];
    consolidator.consolidate("u", &said[..1]).await.unwrap();
    consolidator.consolidate("u", &said).await.unwrap_err();

    let spans = recorder.named("agent.consolidation");
    assert_eq!(field(&spans[0].1, "outcome"), "skipped");
    assert_eq!(field(&spans[1].1, "outcome"), "error");
    assert!(field(&spans[1].1, "error").ends_with("connection reset"));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_consumer_that_stops_at_done_still_sees_the_run_succeed() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    let mut run = agent.run("s1", Message::user("hi"));
    while let Some(event) = run.next().await {
        if event.wire_type() == "done" {
            break;
        }
    }
    drop(run);
    let (_, span) = &recorder.named("agent.run")[0];
    assert_eq!(field(span, "outcome"), "done");
    assert_eq!(field(span, "last_iteration"), "0");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_run_stopped_before_any_model_call_has_no_last_iteration() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let agent = Agent::builder(
        Arc::new(ScriptedProvider::new([])),
        Arc::new(InMemorySessions::new()),
    )
    .before_run(|_: suada_agent::RunStart<'_>| async { Err(HookError::msg("no")) })
    .build();
    agent.answer("s1", Message::user("hi")).await.unwrap_err();
    let (_, run) = &recorder.named("agent.run")[0];
    assert_eq!(field(run, "outcome"), "hook_rejected");
    assert!(!run.fields.contains_key("last_iteration"), "{run:?}");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_run_belongs_to_the_span_it_was_asked_in() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    let request = tracing::info_span!("request");
    let run = request.in_scope(|| agent.run("s1", Message::user("hi")));
    // Polled outside `request`, as a streaming HTTP body is.
    run.collect::<Vec<_>>().await;
    let parent = recorder.named("request")[0].0;
    assert_eq!(recorder.named("agent.run")[0].1.parent, Some(parent));
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn time_waiting_on_a_person_has_its_own_span() {
    let minute = Duration::from_secs(60);
    for (decision, waits, outcome) in [
        (Decision::Approve, minute, "approved"),
        (Decision::Deny, minute, "denied"),
        (Decision::Approve, minute * 10, "timed_out"),
    ] {
        let recorder = Arc::new(Recorder::default());
        let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
        let llm = Arc::new(ScriptedProvider::new([
            Turn::tool_calls([ToolCall::new("c1", "pay", "{}")]),
            Turn::text("Done."),
        ]));
        let mut tools = Registry::builder();
        tools
            .register(FakeTool::new("pay").with_descriptor(|d| d.with_confirmation(true)))
            .unwrap();
        let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
            .tools(tools.build().unwrap())
            .approver(move |_: ApprovalRequest| async move {
                tokio::time::sleep(waits).await;
                decision
            })
            .approval_timeout(minute * 2)
            .build();
        let started = Instant::now();
        agent.answer("s1", Message::user("pay")).await.unwrap();

        let run = recorder.named("agent.run")[0].0;
        let (_, asked) = recorder.named("agent.approval").remove(0);
        assert_eq!(asked.parent, Some(run));
        assert_eq!(
            (field(&asked, "tool"), field(&asked, "call_id")),
            ("pay", "c1")
        );
        assert_eq!(field(&asked, "outcome"), outcome);
        let waited = asked.closed.unwrap() - started;
        assert_eq!(waited, waits.min(minute * 2), "{outcome}");
        // Only an approved call runs.
        let ran = usize::from(outcome == "approved");
        assert_eq!(recorder.named("agent.tool_call").len(), ran);
    }
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct Place {
    #[expect(dead_code, reason = "only decoding matters here")]
    floor: u32,
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rejected_reply_is_an_error_that_does_not_quote_it() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let llm = ScriptedProvider::new([Turn::text(r#"{"floor":"private words"}"#)]);
    let messages = [Message::user("Which floor?")];
    let request = TypedRequest::new(&messages).with_retries(0);
    generate_typed::<Place>(&llm, request).await.unwrap_err();
    let (_, call) = &recorder.named("agent.llm_call")[0];
    assert_eq!(field(call, "outcome"), "error");
    assert!(field(call, "error").contains("does not decode: Data error at line 1"));
    assert!(!field(call, "error").contains("private"), "{call:?}");
    // The fake reported no usage: absent, not zero.
    assert!(!call.fields.contains_key("input_tokens"), "{call:?}");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_failed_background_consolidation_logs_inside_its_span() {
    let recorder = Arc::new(Recorder::default());
    let _guard = tracing::subscriber::set_default(Shared(Arc::clone(&recorder)));
    let bad = || Turn::text(r#"{"notes":"private words"}"#);
    let curator = Arc::new(ScriptedProvider::new([bad(), bad()]));
    let notes = Arc::new(InMemoryNotes::new());
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .memory_consolidator(Consolidator::new(curator, notes).with_min_messages(NonZeroUsize::MIN))
        .build();
    agent.answer("s1", Message::user("hi")).await.unwrap();
    agent.shutdown().await;
    let (id, span) = recorder.named("agent.consolidation").remove(0);
    assert_eq!(
        (field(&span, "outcome"), field(&span, "before")),
        ("error", "0")
    );
    let events = recorder.events.lock().unwrap();
    let (within, warning) = events
        .iter()
        .find(|(_, f)| {
            f.get("message")
                .is_some_and(|m| m.contains("consolidation failed"))
        })
        .unwrap();
    assert_eq!(*within, Some(id));
    assert_eq!(warning["session_key"], "s1");
    assert!(!warning["error"].contains("private") && !field(&span, "error").contains("private"));
}
