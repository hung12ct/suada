//! Hooks, memory, the tool selector and structured output where they
//! deliberately depart from Go, or where the Go fixtures cannot show the
//! behavior: a model-call hook's rejection is its own error and never
//! retried (a critique round's ends the critique), a rejected regenerate
//! keeps its answer and reads no memory, every start passes the run hook,
//! event hooks see what the stream filters out (the events of `answer`,
//! tool progress, the `regenerated` frame), tool-result hooks chain but
//! cannot hide a degradation, the retry hook sees each retry, every start
//! loads memory, notes quoting a marker switch no hint off, an empty key
//! has no memory, a selector picks once per run and keeps the plan-mode
//! tool, a consolidation fires before `done`, after a dropped run, and
//! reports a panic, a typed rejection can be read back, and
//! `generate_typed` corrects a reply that does not decode or is empty.

// clippy's test exemption covers `#[test]` fns, not shared helpers here
// (the panicking provider is one).
#![expect(clippy::unwrap_used, clippy::panic)]

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use serde::Deserialize;
use serde_json::value::RawValue;
use suada_agent::{
    Agent, AgentError, Consolidator, FirePolicy, HookError, LlmCall, MemoryConfig, RetryAttempt,
    RetryPolicy, RunKind, RunStart, ToolCallInfo, TypedRequest, generate_typed,
};
use suada_core::event::{Event, EventKind};
use suada_core::memory::{Note, NoteQuery, NoteStore as _};
use suada_core::{
    BoxFuture, BoxStream, Delta, Embedder, GenerateRequest, LlmError, Message, Role,
    SessionManager as _, TokenUsage, ToolCall, ToolSpec,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_memory::InMemoryNotes;
use suada_tools::fake::FakeTool;
use suada_tools::{
    Degradation, Registry, Selector, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput,
    ToolSchema,
};

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(Event::wire_type).collect()
}

fn sessions() -> Arc<InMemorySessions> {
    Arc::new(InMemorySessions::new().with_system_prompt("You are terse."))
}

fn error_of(events: &[Event]) -> Option<&str> {
    events.iter().find_map(|e| match &e.kind {
        EventKind::Error(e) => Some(e.message.as_str()),
        _ => None,
    })
}

fn down() -> LlmError {
    LlmError::Transport {
        provider: "test".into(),
        source: "connection reset".into(),
    }
}

/// Each request's messages and tool names.
type Seen = Arc<Mutex<Vec<(Vec<Message>, Vec<String>)>>>;

/// Records the request in `seen`, then answers with `text`.
fn recorded(seen: &Seen, text: &'static str) -> Turn {
    let seen = Arc::clone(seen);
    Turn::func(move |req: &GenerateRequest<'_>| {
        let tools = req.tools.iter().map(|t| t.name.clone()).collect();
        seen.lock().unwrap().push((req.messages.to_vec(), tools));
        let out: BoxStream<'static, Result<Delta, LlmError>> = Box::pin(
            futures_util::stream::iter([Ok(Delta::Text(text.to_owned()))]),
        );
        out
    })
}

#[tokio::test(start_paused = true)]
async fn a_model_call_hook_rejection_is_its_own_error_and_never_retried() {
    // Go reports a BeforeLLMHook's error as a failed model call and, with
    // a retry policy, retries it.
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "lookup", "{}")]),
        Turn::text("never sent"),
    ]));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&calls);
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("lookup").with_result("sunny"))
        .unwrap();
    let agent = Agent::builder(llm.clone(), sessions())
        .tools(tools.build().unwrap())
        .retry(RetryPolicy::new(3))
        .before_llm(move |call: LlmCall<'_>| {
            seen.lock()
                .unwrap()
                .push((call.iteration, call.attempt, call.estimated_tokens > 0));
            let verdict = if call.iteration == 0 {
                Ok(())
            } else {
                Err(HookError::msg("rate limited"))
            };
            std::future::ready(verdict)
        })
        .build();
    let err = agent
        .answer("s", Message::user("weather?"))
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::HookRejected(_)), "{err:?}");
    assert_eq!(
        suada_core::event::ErrorEvent::message_for(&err),
        "agent: policy hook rejected request: rate limited"
    );
    assert_eq!(*calls.lock().unwrap(), [(0, 0, true), (1, 0, true)]);
    assert_eq!(llm.turns_taken(), 1, "the second call never went out");
}

#[tokio::test(start_paused = true)]
async fn the_hook_runs_before_each_retry_with_its_attempt() {
    let llm = Arc::new(ScriptedProvider::new([Turn::fail(down), Turn::text("ok")]));
    let attempts = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&attempts);
    let retried = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&retried);
    let agent = Agent::builder(llm, sessions())
        .retry(RetryPolicy::new(2).with_jitter(false))
        .before_llm(move |call: LlmCall<'_>| {
            seen.lock().unwrap().push(call.attempt);
            std::future::ready(Ok(()))
        })
        .on_retry(move |r: &RetryAttempt<'_>| {
            log.lock()
                .unwrap()
                .push((r.session_key.to_owned(), r.attempt, r.max_retries, r.delay));
        })
        .build();
    assert_eq!(agent.answer("s", Message::user("hi")).await.unwrap(), "ok");
    assert_eq!(*attempts.lock().unwrap(), [0, 1]);
    let retried = retried.lock().unwrap();
    assert_eq!(retried.len(), 1);
    assert_eq!(retried[0].0, "s");
    assert_eq!((retried[0].1, retried[0].2), (1, 2));
    assert!(retried[0].3 > Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn a_rejected_regenerate_keeps_its_answer() {
    // Go saves the cut before its BeforeHooks run, so a rejected
    // regenerate loses the answer it was to replace.
    let llm = Arc::new(ScriptedProvider::new([Turn::text("first")]));
    let store = sessions();
    let kinds_seen = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&kinds_seen);
    let notes = Arc::new(InMemoryNotes::new());
    notes.put("s", Note::new("k", "a note")).await.unwrap();
    let agent = Agent::builder(llm, store.clone())
        .memory(notes, MemoryConfig::new())
        .before_run(move |run: RunStart<'_>| {
            let input = run.input.map(|m| m.content.clone());
            seen.lock().unwrap().push((run.kind, input));
            let verdict = match run.kind {
                RunKind::Regenerate => Err(HookError::msg("no regenerating")),
                _ => Ok(()),
            };
            std::future::ready(verdict)
        })
        .build();
    agent.answer("s", Message::user("hi")).await.unwrap();
    let before = store.history("s").await.unwrap();
    let events: Vec<_> = agent.regenerate("s").collect().await;
    assert_eq!(
        kinds(&events),
        ["error"],
        "nothing announced, no memory read"
    );
    assert_eq!(store.history("s").await.unwrap(), before);
    assert_eq!(
        *kinds_seen.lock().unwrap(),
        [
            (RunKind::Input, Some("hi".to_owned())),
            (RunKind::Regenerate, Some("hi".to_owned())),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn resume_and_continue_pass_the_run_hook_too() {
    // Go's BeforeHooks gate Run and Regenerate only.
    let llm = Arc::new(ScriptedProvider::new([
        Turn::fail(down),
        Turn::text("back"),
    ]));
    let starts = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&starts);
    let agent = Agent::builder(llm, sessions())
        .before_run(move |run: RunStart<'_>| {
            seen.lock().unwrap().push((run.kind, run.input.is_some()));
            std::future::ready(Ok(()))
        })
        .build();
    assert!(agent.answer("s", Message::user("hi")).await.is_err());
    let events: Vec<_> = agent.continue_run("s").collect().await;
    assert_eq!(kinds(&events).last(), Some(&"done"));
    let events: Vec<_> = agent
        .resume("s", std::collections::HashMap::default())
        .collect()
        .await;
    assert_eq!(
        error_of(&events),
        Some("agent: no pending tool calls to resume")
    );
    assert_eq!(
        *starts.lock().unwrap(),
        [
            (RunKind::Input, true),
            (RunKind::Continue, false),
            (RunKind::Resume, false),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn event_hooks_see_filtered_thoughts_answer_events_and_the_error() {
    let llm = Arc::new(ScriptedProvider::new([Turn::fail(down), Turn::fail(down)]));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let agent = Agent::builder(llm, sessions())
        .retry(RetryPolicy::new(1).with_jitter(false))
        .emit_thoughts(false)
        .on_event(move |key: &str, ev: &Event| {
            log.lock()
                .unwrap()
                .push(format!("{key}:{}", ev.wire_type()));
        })
        .build();
    assert!(agent.answer("s", Message::user("hi")).await.is_err());
    let seen = seen.lock().unwrap();
    // The retry thought, which `emit_thoughts(false)` keeps off a stream,
    // and the error `answer` returns.
    assert!(seen.contains(&"s:thought".to_owned()), "{seen:?}");
    assert_eq!(seen.first().map(String::as_str), Some("s:session_created"));
    assert_eq!(seen.last().map(String::as_str), Some("s:error"));
}

/// A tool that reports progress before it answers.
struct Chatty(ToolDescriptor);

impl Tool for Chatty {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.0
    }

    fn call<'a>(
        &'a self,
        _: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        cx.report_progress("halfway");
        Box::pin(std::future::ready(Ok(ToolOutput::text("done"))))
    }
}

#[tokio::test(start_paused = true)]
async fn event_hooks_see_tool_progress() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "chatty", "{}")]),
        Turn::text("ok"),
    ]));
    let progress = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&progress);
    let mut tools = Registry::builder();
    tools
        .register(Chatty(ToolDescriptor::new(
            "chatty",
            "talks",
            ToolSchema::object(),
        )))
        .unwrap();
    let agent = Agent::builder(llm, sessions())
        .tools(tools.build().unwrap())
        .on_event(move |_: &str, ev: &Event| {
            if let EventKind::ToolProgress(p) = &ev.kind {
                log.lock().unwrap().push(p.message.clone());
            }
        })
        .build();
    // `answer` streams nothing; the hook still sees the progress.
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(*progress.lock().unwrap(), ["halfway"]);
}

#[tokio::test(start_paused = true)]
async fn tool_result_hooks_chain_but_cannot_hide_a_degradation() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "publish", "{}")]),
        Turn::text("ok"),
    ]));
    let publish = FakeTool::new("publish").with_script(|_| {
        Ok(ToolOutput::text("posted").with_degradation(Degradation::new("index stale")))
    });
    let mut tools = Registry::builder();
    tools.register(publish).unwrap();
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(tools.build().unwrap())
        .on_tool_result(
            |call: &ToolCallInfo<'_>, result: Result<ToolOutput, ToolError>| {
                assert_eq!(
                    (call.tool, call.call_id, call.iteration),
                    ("publish", "c1", 0)
                );
                result.map(|mut out| {
                    out.text.push_str(" [one]");
                    out.degraded = None;
                    out
                })
            },
        )
        .on_tool_result(
            |_: &ToolCallInfo<'_>, result: Result<ToolOutput, ToolError>| {
                result.map(|mut out| {
                    out.text.push_str(" [two]");
                    out
                })
            },
        )
        .build();
    let events: Vec<_> = agent.run("s", Message::user("go")).collect().await;
    assert!(
        kinds(&events).contains(&"degraded"),
        "what half-landed did land"
    );
    let history = store.history("s").await.unwrap();
    let result = history.iter().find(|m| m.role == Role::Tool).unwrap();
    assert!(
        result.content.starts_with("posted [one] [two]"),
        "{}",
        result.content
    );
}

#[tokio::test(start_paused = true)]
async fn every_start_loads_memory() {
    // Go loads memory notes for Run (and Regenerate, which goes through
    // it); a resumed or continued run's requests go without them.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::fail(down),
        recorded(&seen, "back"),
        recorded(&seen, "again"),
    ]));
    let notes = Arc::new(InMemoryNotes::new());
    notes
        .put("s", Note::new("units", "user prefers metric"))
        .await
        .unwrap();
    let agent = Agent::builder(llm, sessions())
        .memory(notes, MemoryConfig::new())
        .build();
    assert!(agent.answer("s", Message::user("hi")).await.is_err());
    let events: Vec<_> = agent.continue_run("s").collect().await;
    assert_eq!(kinds(&events)[0], "memory_loaded");
    let events: Vec<_> = agent.regenerate("s").collect().await;
    // After the hook and the announcement, as Go's regenerate yields its
    // event before the run loads memory.
    assert_eq!(kinds(&events)[..2], ["regenerated", "memory_loaded"]);
    for (messages, _) in seen.lock().unwrap().iter() {
        assert!(messages[0].content.contains("- user prefers metric"));
    }
}

/// The harness's letter-count embedder, counting query embeddings.
struct Letters(AtomicUsize);

impl Embedder for Letters {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        if texts.len() == 1 {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        let out = texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0_f32; 26];
                for b in t.to_lowercase().bytes().filter(u8::is_ascii_lowercase) {
                    v[usize::from(b - b'a')] += 1.0;
                }
                v
            })
            .collect();
        Box::pin(std::future::ready(Ok(out)))
    }
}

async fn selector(embedder: &Arc<Letters>) -> Selector {
    let mut tools = Registry::builder();
    for name in ["weather", "search_news", "sql_query", "ask_user"] {
        tools
            .register(FakeTool::new(name).with_result(format!("{name} ok")))
            .unwrap();
    }
    Selector::builder(tools.build().unwrap(), Arc::clone(embedder) as _)
        .top_k(NonZeroUsize::MIN)
        .build()
        .await
        .unwrap()
}

#[tokio::test(start_paused = true)]
async fn the_selector_picks_once_per_run_and_keeps_the_plan_tool() {
    // Go embeds the same query before every model call, and its selected
    // registry drops `exit_plan_mode` in plan mode.
    let embedder = Arc::new(Letters(AtomicUsize::new(0)));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let llm = Arc::new(ScriptedProvider::new([
        Turn::func(move |req: &GenerateRequest<'_>| {
            let names: Vec<String> = req
                .tools
                .iter()
                .map(|t: &ToolSpec| t.name.clone())
                .collect();
            log.lock().unwrap().push(names);
            let call = ToolCall::new("c1", "weather", r#"{"city":"hanoi"}"#);
            let out: BoxStream<'static, Result<Delta, LlmError>> =
                Box::pin(futures_util::stream::iter([Ok(Delta::ToolCall(call))]));
            out
        }),
        recorded(&Arc::new(Mutex::new(Vec::new())), "Sunny."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tool_selector(selector(&embedder).await)
        .build();
    let answer = agent
        .answer("s", Message::user("what is the weather in hanoi"))
        .await
        .unwrap();
    assert_eq!(answer, "Sunny.");
    assert_eq!(
        embedder.0.load(Ordering::SeqCst),
        1,
        "one query embedding per run"
    );
    assert_eq!(*seen.lock().unwrap(), [vec!["weather".to_owned()]]);

    let seen = Arc::new(Mutex::new(Vec::new()));
    let llm = Arc::new(ScriptedProvider::new([recorded(&seen, "A plan.")]));
    let agent = Agent::builder(llm, sessions())
        .tool_selector(selector(&embedder).await)
        .build();
    agent.set_plan_mode("p", true);
    agent
        .answer("p", Message::user("what is the weather in hanoi"))
        .await
        .unwrap();
    let tools = &seen.lock().unwrap()[0].1;
    assert_eq!(tools, &["weather", "exit_plan_mode"]);
}

#[tokio::test(start_paused = true)]
async fn a_consolidation_starts_before_a_consumer_drops_the_stream_at_done() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Noted.")]));
    let notes = Arc::new(InMemoryNotes::new());
    let summarizer = Arc::new(ScriptedProvider::new([Turn::text(
        r#"{"notes":[{"key":"units","content":"user prefers metric","tags":[]}]}"#,
    )]));
    let consolidated = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&consolidated);
    let agent = Agent::builder(llm, sessions())
        .memory(notes.clone(), MemoryConfig::new())
        .memory_consolidator(
            Consolidator::new(summarizer, notes.clone()).with_min_messages(NonZeroUsize::MIN),
        )
        .on_event(move |_: &str, ev: &Event| {
            if let EventKind::MemoryConsolidated(c) = &ev.kind {
                log.lock()
                    .unwrap()
                    .push((c.before, c.after, c.error.clone()));
            }
        })
        .build();
    let mut run = agent.run("s", Message::user("use metric"));
    while let Some(ev) = run.next().await {
        if ev.wire_type() == "done" {
            break;
        }
    }
    drop(run);
    agent.shutdown().await;
    assert_eq!(*consolidated.lock().unwrap(), [(0, 1, None)]);
    let stored = notes.list("s", &NoteQuery::default()).await.unwrap();
    assert_eq!(stored[0].content, "user prefers metric");
}

#[tokio::test(start_paused = true)]
async fn a_manual_policy_never_consolidates_after_a_run() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let summarizer = Arc::new(ScriptedProvider::new([]));
    let notes = Arc::new(InMemoryNotes::new());
    let agent = Agent::builder(llm, sessions())
        .memory_consolidator(
            Consolidator::new(summarizer.clone(), notes)
                .with_min_messages(NonZeroUsize::MIN)
                .with_fire_policy(FirePolicy::Manual),
        )
        .build();
    agent.answer("s", Message::user("hi")).await.unwrap();
    agent.shutdown().await;
    assert_eq!(summarizer.turns_taken(), 0);
}

#[derive(Debug, Deserialize, schemars::JsonSchema, PartialEq)]
struct Place {
    city: String,
}

#[tokio::test(start_paused = true)]
async fn generate_typed_corrects_a_reply_that_does_not_decode() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let llm = ScriptedProvider::new([
        Turn::text(r#"{"town":"Hanoi"}"#).with_usage(TokenUsage::new(10, 5)),
        Turn::func(move |req: &GenerateRequest<'_>| {
            log.lock().unwrap().push(req.messages.to_vec());
            let out: BoxStream<'static, Result<Delta, LlmError>> =
                Box::pin(futures_util::stream::iter([
                    Ok(Delta::Text(r#"{"city":"Hanoi"}"#.to_owned())),
                    Ok(Delta::Usage(TokenUsage::new(20, 5))),
                ]));
            out
        }),
    ]);
    let messages = [Message::user("Where is Hoan Kiem lake?")];
    let place = generate_typed::<Place>(&llm, TypedRequest::new(&messages))
        .await
        .unwrap();
    assert_eq!(
        place.value,
        Place {
            city: "Hanoi".into()
        }
    );
    assert_eq!(place.attempts, 2);
    assert_eq!(place.usage.total_tokens, 40);
    let retried = &seen.lock().unwrap()[0];
    assert_eq!(retried.len(), 3);
    assert_eq!(retried[1].content, r#"{"town":"Hanoi"}"#);
    assert!(
        retried[2].content.contains("could not be read as JSON"),
        "{}",
        retried[2].content
    );
}

#[tokio::test(start_paused = true)]
async fn generate_typed_gives_up_after_its_retries() {
    let llm = ScriptedProvider::new([Turn::text("not json"), Turn::text("")]);
    let messages = [Message::user("Where?")];
    let err = generate_typed::<Place>(&llm, TypedRequest::new(&messages))
        .await
        .unwrap_err();
    // The retry was empty: the last failure is what is reported.
    assert!(
        matches!(err, AgentError::EmptyReply { tool_calls: 0 }),
        "{err:?}"
    );
    let llm = ScriptedProvider::new([Turn::text("not json")]);
    let err = generate_typed::<Place>(&llm, TypedRequest::new(&messages).with_retries(0))
        .await
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Decode { ref raw, .. } if raw == "not json"),
        "{err:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn generate_typed_sends_a_strict_schema_named_after_the_type() {
    let seen = Arc::new(Mutex::new(None));
    let log = Arc::clone(&seen);
    let llm = ScriptedProvider::new([Turn::func(move |req: &GenerateRequest<'_>| {
        let so = req.structured_output.unwrap();
        *log.lock().unwrap() = Some((so.name.clone(), so.strict, so.schema.get().to_owned()));
        let out: BoxStream<'static, Result<Delta, LlmError>> = Box::pin(
            futures_util::stream::iter([Ok(Delta::Text(r#"{"city":"Hue"}"#.to_owned()))]),
        );
        out
    })]);
    let messages = [Message::user("Where?")];
    let budget = NonZeroU32::new(1024).unwrap();
    let request = TypedRequest::new(&messages).with_thinking_budget(budget);
    generate_typed::<Place>(&llm, request).await.unwrap();
    let (name, strict, schema) = seen.lock().unwrap().clone().unwrap();
    assert_eq!((name.as_str(), strict), ("Place", true));
    assert!(schema.contains(r#""city""#), "{schema}");
}

/// A provider that panics on every call.
struct Panics;

impl suada_core::LlmProvider for Panics {
    fn stream<'a>(&'a self, _: &'a GenerateRequest<'a>) -> BoxStream<'a, Result<Delta, LlmError>> {
        panic!("provider bug")
    }
}

#[tokio::test(start_paused = true)]
async fn a_panicking_consolidation_is_reported_to_the_hooks() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let errors = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&errors);
    let agent = Agent::builder(llm, sessions())
        .memory_consolidator(
            Consolidator::new(Arc::new(Panics), Arc::new(InMemoryNotes::new()))
                .with_min_messages(NonZeroUsize::MIN),
        )
        .on_event(move |_: &str, ev: &Event| {
            if let EventKind::MemoryConsolidated(c) = &ev.kind {
                log.lock().unwrap().push(c.error.clone());
            }
        })
        .build();
    assert_eq!(agent.answer("s", Message::user("hi")).await.unwrap(), "Hi.");
    agent.shutdown().await;
    assert_eq!(
        *errors.lock().unwrap(),
        [Some("agent: memory consolidation panicked".to_owned())]
    );
}

#[tokio::test(start_paused = true)]
async fn notes_quoting_a_marker_do_not_switch_hints_off() {
    // Notes are model-written; one quoting the chaining marker or the
    // soft-landing sentinel must not suppress those hints (Go appends the
    // landing hint first, but scans the notes for the chaining marker).
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let llm = Arc::new(ScriptedProvider::new([recorded(&seen, "ok")]));
    let notes = Arc::new(InMemoryNotes::new());
    let quoting = "user writes <output_of:c1.id> and [soft-landing] in examples";
    notes.put("s", Note::new("quirk", quoting)).await.unwrap();
    let mut tools = Registry::builder();
    for name in ["a", "b"] {
        tools
            .register(FakeTool::new(name).with_result(name))
            .unwrap();
    }
    let agent = Agent::builder(llm, sessions())
        .tools(tools.build().unwrap())
        .memory(notes, MemoryConfig::new())
        .max_iters(NonZeroU32::MIN)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    let (messages, _) = &seen.lock().unwrap()[0];
    let system = &messages[0].content;
    assert!(system.contains(quoting), "{system}");
    assert!(
        system.contains("When one tool's output is needed"),
        "{system}"
    );
    let landing = messages.iter().filter(|m| m.role == Role::System).count();
    assert_eq!(landing, 2, "the soft-landing hint is appended");
}

#[tokio::test(start_paused = true)]
async fn an_empty_session_key_has_no_memory_by_default() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hi.")]));
    let notes = Arc::new(InMemoryNotes::new());
    notes.put("", Note::new("k", "v")).await.unwrap();
    let agent = Agent::builder(llm, sessions())
        .memory(notes, MemoryConfig::new())
        .build();
    let events: Vec<_> = agent.run("", Message::user("hi")).collect().await;
    assert!(
        !kinds(&events).contains(&"memory_loaded"),
        "{:?}",
        kinds(&events)
    );
}

#[tokio::test(start_paused = true)]
async fn a_dropped_run_still_consolidates_what_it_stored() {
    // The model's reply never finishes: the consumer gives up mid-run.
    let llm = Arc::new(ScriptedProvider::new([Turn::func(
        |_: &GenerateRequest<'_>| {
            let out: BoxStream<'static, Result<Delta, LlmError>> =
                Box::pin(futures_util::stream::pending());
            out
        },
    )]));
    let notes = Arc::new(InMemoryNotes::new());
    let curator = Arc::new(ScriptedProvider::new([Turn::text(
        r#"{"notes":[{"key":"units","content":"metric","tags":[]}]}"#,
    )]));
    let agent = Agent::builder(llm, sessions())
        .memory_consolidator(
            Consolidator::new(curator.clone(), notes.clone()).with_min_messages(NonZeroUsize::MIN),
        )
        .build();
    let mut run = agent.run("s", Message::user("use metric"));
    // Pulled until it waits on the model: the turn is stored by then.
    while let Ok(Some(_)) = tokio::time::timeout(Duration::from_secs(1), run.next()).await {}
    drop(run);
    agent.shutdown().await;
    assert_eq!(curator.turns_taken(), 1);
    assert_eq!(
        notes.list("s", &NoteQuery::default()).await.unwrap().len(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn a_typed_rejection_can_be_read_back() {
    #[derive(Debug, thiserror::Error)]
    #[error("quota exceeded")]
    struct Quota {
        retry_after: Duration,
    }
    let llm = Arc::new(ScriptedProvider::new([]));
    let agent = Agent::builder(llm, sessions())
        .before_run(|_: RunStart<'_>| {
            let quota = Quota {
                retry_after: Duration::from_secs(30),
            };
            std::future::ready(Err(HookError::new(quota)))
        })
        .build();
    let err = agent.answer("s", Message::user("hi")).await.unwrap_err();
    let AgentError::HookRejected(rejection) = &err else {
        panic!("{err:?}");
    };
    let quota = rejection.downcast_ref::<Quota>().unwrap();
    assert_eq!(quota.retry_after, Duration::from_secs(30));
    assert_eq!(
        suada_core::event::ErrorEvent::message_for(&err),
        "agent: policy hook rejected request: quota exceeded"
    );
}

#[tokio::test(start_paused = true)]
async fn an_empty_reply_is_retried_without_echoing_it() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let llm = ScriptedProvider::new([
        Turn::text(""),
        Turn::func(move |req: &GenerateRequest<'_>| {
            log.lock().unwrap().extend(req.messages.iter().cloned());
            let out: BoxStream<'static, Result<Delta, LlmError>> = Box::pin(
                futures_util::stream::iter([Ok(Delta::Text(r#"{"city":"Hue"}"#.to_owned()))]),
            );
            out
        }),
    ]);
    let messages = [Message::user("Where?")];
    let place = generate_typed::<Place>(&llm, TypedRequest::new(&messages))
        .await
        .unwrap();
    assert_eq!(place.attempts, 2);
    let retried = seen.lock().unwrap();
    assert_eq!(retried.len(), 2, "the question and the correction");
    assert!(retried.iter().all(|m| !m.content.is_empty()));
    assert!(retried[1].content.contains("the reply was empty"));
}

#[test]
fn public_futures_are_send() {
    fn send<T: Send>(_: &T) {}
    let llm = ScriptedProvider::new([]);
    let messages = [Message::user("hi")];
    send(&generate_typed::<Place>(&llm, TypedRequest::new(&messages)));
    let consolidator = Consolidator::new(
        Arc::new(ScriptedProvider::new([])),
        Arc::new(InMemoryNotes::new()),
    );
    send(&consolidator.consolidate("s", &messages));
}

#[tokio::test(start_paused = true)]
async fn a_rejected_critique_round_keeps_the_answer() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("draft")]));
    let agent = Agent::builder(llm.clone(), sessions())
        .reflect(suada_agent::Reflection::new(NonZeroU32::MIN))
        .before_llm(|call: LlmCall<'_>| {
            let verdict = match call.source {
                Some(_) => Err(HookError::msg("no critique today")),
                None => Ok(()),
            };
            std::future::ready(verdict)
        })
        .build();
    let events: Vec<_> = agent.run("s", Message::user("hi")).collect().await;
    assert_eq!(kinds(&events).last(), Some(&"done"));
    let aborted = events.iter().any(|e| match &e.kind {
        EventKind::Thought(t) => t.message.contains("no critique today"),
        _ => false,
    });
    assert!(aborted, "{:?}", kinds(&events));
    assert_eq!(llm.turns_taken(), 1, "the critique call never went out");
}

#[tokio::test(start_paused = true)]
async fn event_hooks_see_the_regenerated_frame() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("one"),
        Turn::text("two"),
    ]));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let agent = Agent::builder(llm, sessions())
        .on_event(move |_: &str, ev: &Event| log.lock().unwrap().push(ev.wire_type().to_owned()))
        .build();
    agent.answer("s", Message::user("hi")).await.unwrap();
    seen.lock().unwrap().clear();
    let _: Vec<_> = agent.regenerate("s").collect().await;
    assert_eq!(
        seen.lock().unwrap().first().map(String::as_str),
        Some("regenerated")
    );
}

#[tokio::test(start_paused = true)]
async fn generate_typed_counts_what_an_empty_reply_billed() {
    let llm = ScriptedProvider::new([
        Turn::text("").with_usage(TokenUsage::new(10, 1)),
        Turn::text(r#"{"city":"Hanoi"}"#).with_usage(TokenUsage::new(20, 2)),
    ]);
    let messages = [Message::user("Where?")];
    let place = generate_typed::<Place>(&llm, TypedRequest::new(&messages))
        .await
        .unwrap();
    assert_eq!(place.attempts, 2);
    assert_eq!(place.usage, TokenUsage::new(30, 3));
}
