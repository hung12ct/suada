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

use futures_util::StreamExt as _;
use suada_agent::{Agent, AgentError, Compactor, Consolidator, Reflection, RetryPolicy};
use suada_core::{LlmError, Message, TokenUsage, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_memory::InMemoryNotes;
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, ToolError};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// One recorded span: its name, parent and fields as text.
#[derive(Debug, Clone)]
struct Recorded {
    name: &'static str,
    parent: Option<u64>,
    fields: BTreeMap<&'static str, String>,
    follows: Vec<u64>,
}

/// Keeps every span it is told of; the current span is tracked per
/// thread by a stack, enough for these single-threaded runs.
#[derive(Default)]
struct Recorder {
    next: AtomicU64,
    spans: Mutex<BTreeMap<u64, Recorded>>,
    stack: Mutex<Vec<u64>>,
}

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
            parent,
            fields,
            follows: Vec::new(),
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

    fn event(&self, _: &Event<'_>) {}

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
        provider: "test",
        source: "connection reset".into(),
    };
    let llm = Arc::new(ScriptedProvider::new([Turn::fail(down), Turn::fail(down)]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .retry(RetryPolicy::new(1).with_jitter(false))
        .build();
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
    assert_eq!(field(run, "outcome"), "error");
    assert!(field(run, "error").ends_with("connection reset"), "{run:?}");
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
        provider: "test",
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
