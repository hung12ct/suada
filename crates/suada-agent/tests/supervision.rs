//! The loop detector and self-critique where they deliberately depart from
//! Go, or where the Go fixtures cannot show the behavior: repeats within
//! one concurrent wave, a stop mid-wave, and what a critique round sends,
//! reports and stores.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{StreamExt as _, stream};
use serde_json::value::RawValue;
use suada_agent::{Agent, AgentError, Candidate, LoopKind, Reflection, RetryPolicy, ScoreError};
use suada_core::event::{Event, EventKind};
use suada_core::{
    BoxFuture, BoxStream, Delta, GenerateRequest, LlmError, LlmProvider, Message, ProviderState,
    Role, SessionManager as _, TokenUsage, ToolCall, ToolChoice,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::{Registry, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput, ToolSchema};

const ABORTED: &str = "tools: not executed — the turn was aborted mid-wave after a repeated-call loop was detected; do not repeat the same call.";
const WARNING: &str = "\n\n[SYSTEM WARNING: You have called search with the exact same arguments";

/// A tool (`search` unless renamed) that answers "nothing" after a delay
/// the `delay` closure picks from the order calls start in (0, 1, …).
struct Search<F> {
    descriptor: ToolDescriptor,
    started: Arc<AtomicUsize>,
    delay: F,
}

impl<F: Fn(usize) -> Duration + Send + Sync> Search<F> {
    fn new(started: &Arc<AtomicUsize>, delay: F) -> Self {
        Self {
            descriptor: ToolDescriptor::new("search", "test tool", ToolSchema::object()),
            started: Arc::clone(started),
            delay,
        }
    }

    fn named(mut self, name: &str) -> Self {
        self.descriptor = ToolDescriptor::new(name, "test tool", ToolSchema::object());
        self
    }
}

impl<F: Fn(usize) -> Duration + Send + Sync> Tool for Search<F> {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        _: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        let delay = (self.delay)(self.started.fetch_add(1, Ordering::SeqCst));
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            Ok(ToolOutput::text("nothing"))
        })
    }
}

fn registry(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Registry {
    let mut builder = Registry::builder();
    for tool in tools {
        builder.register_arc(tool).unwrap();
    }
    builder.build().unwrap()
}

/// One turn calling `search` with the same arguments, as calls `ids`.
fn search_wave(ids: std::ops::RangeInclusive<usize>) -> Turn {
    let calls: Vec<_> = ids
        .map(|i| ToolCall::new(format!("c{i}"), "search", r#"{"q":"x"}"#))
        .collect();
    Turn::tool_calls(calls)
}

/// Turns each calling `search` once with the same arguments, as calls
/// `ids`: a streak the detector counts, one model decision per call.
fn search_steps(ids: std::ops::RangeInclusive<usize>) -> impl Iterator<Item = Turn> {
    ids.map(|i| search_wave(i..=i))
}

fn results(history: &[Message]) -> Vec<(&str, &str)> {
    history
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| (m.tool_call_id.as_deref().unwrap(), m.content.as_str()))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn repeats_within_a_wave_are_judged_in_call_order() {
    // Two earlier decisions, then a wave of three whose first call to
    // start finishes last: completion order is c5, c4, c3. Each call of
    // the wave extends the streak to three decisions and is warned, in
    // call order. Go would judge them in completion order.
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |n| {
        Duration::from_millis(50u64.saturating_sub(10 * n as u64))
    });
    let llm = Arc::new(ScriptedProvider::new(
        search_steps(1..=2).chain([search_wave(3..=5), Turn::text("Nothing.")]),
    ));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .build();
    agent.answer("s", Message::user("find x")).await.unwrap();

    let stored = sessions.history("s").await.unwrap();
    let results = results(&stored);
    assert_eq!(results[0], ("c1", "nothing"));
    assert_eq!(results[1], ("c2", "nothing"));
    let wave: Vec<_> = results[2..].iter().map(|(id, _)| *id).collect();
    assert_eq!(wave, ["c3", "c4", "c5"]);
    for (_, result) in &results[2..] {
        assert!(result.starts_with(&format!("nothing{WARNING} 3 times")));
    }
}

#[tokio::test(start_paused = true)]
async fn a_stop_mid_wave_lets_running_calls_finish_and_answers_the_rest_as_never_run() {
    // Four decisions build the streak; then a wave of three, two at a
    // time, all equally slow: c5 and c6 run together, c5 trips the
    // detector, c6 finishes and keeps its result, c7 never starts.
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |_| Duration::from_millis(10));
    let llm = Arc::new(ScriptedProvider::new(
        search_steps(1..=4).chain([search_wave(5..=7)]),
    ));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .max_parallel_tool_calls(NonZeroUsize::new(2))
        .build();
    let err = agent
        .answer("s", Message::user("find x"))
        .await
        .unwrap_err();
    assert!(
        matches!(
            &err,
            AgentError::LoopDetected { tool, kind: LoopKind::SameArguments, repeats: 5 } if tool == "search"
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "agent: infinite loop detected: agent stuck in identical loop calling search with same args"
    );
    assert_eq!(started.load(Ordering::SeqCst), 6);

    let stored = sessions.history("s").await.unwrap();
    let results = results(&stored);
    let ids: Vec<_> = results.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]);
    assert!(results[2].1.contains(" 3 times"));
    assert!(results[3].1.contains(" 4 times"));
    assert_eq!(
        results[4].1, "nothing",
        "the tripping call keeps its result"
    );
    assert_eq!(results[5].1, "nothing", "a call already running finishes");
    assert_eq!(results[6].1, ABORTED);
    assert!(stored.last().unwrap().is_error);
}

#[tokio::test(start_paused = true)]
async fn a_fan_out_answering_the_same_is_one_decision_not_a_loop() {
    // Six calls in one assistant message, all answering the same.
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |_| Duration::ZERO);
    let calls: Vec<_> = (1..=6)
        .map(|i| ToolCall::new(format!("c{i}"), "search", format!(r#"{{"q":"{i}"}}"#)))
        .collect();
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls(calls),
        Turn::text("Done."),
    ]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .build();
    assert_eq!(
        agent.answer("s", Message::user("go")).await.unwrap(),
        "Done."
    );
    let stored = sessions.history("s").await.unwrap();
    assert!(results(&stored).iter().all(|(_, r)| *r == "nothing"));
}

#[tokio::test(start_paused = true)]
async fn polling_a_tool_once_per_user_turn_is_not_a_loop() {
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |_| Duration::ZERO);
    let turns = (1..=6).flat_map(|i| [search_wave(i..=i), Turn::text("Still building.")]);
    let llm = Arc::new(ScriptedProvider::new(turns));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .build();
    for turn in 0..6 {
        let answer = agent.answer("s", Message::user(format!("status? {turn}")));
        assert_eq!(answer.await.unwrap(), "Still building.", "turn {turn}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_panicking_tool_fails_its_call_not_the_run() {
    // The second call to start panics; its sibling and the run carry on.
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |n| {
        assert!(n != 1, "index out of range");
        Duration::from_millis(5)
    });
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls(vec![
            ToolCall::new("c1", "search", r#"{"q":"a"}"#),
            ToolCall::new("c2", "search", r#"{"q":"b"}"#),
        ]),
        Turn::text("Partly done."),
    ]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .max_parallel_tool_calls(NonZeroUsize::new(1))
        .build();
    let answer = agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(answer, "Partly done.");
    let stored = sessions.history("s").await.unwrap();
    let results = results(&stored);
    assert_eq!(results[0], ("c1", "nothing"));
    assert_eq!(results[1].0, "c2");
    assert!(
        results[1].1.contains("tool panicked: index out of range"),
        "{results:?}"
    );
}

/// What one request asked of the model.
#[derive(Debug, Clone)]
struct Sent {
    /// The request forbade calling them.
    forbidden: bool,
    tools: usize,
    messages: Vec<Message>,
}

/// A scripted provider that records every request.
struct Watching {
    inner: ScriptedProvider,
    sent: Mutex<Vec<Sent>>,
}

impl Watching {
    fn new(turns: impl IntoIterator<Item = Turn>) -> Arc<Self> {
        Arc::new(Self {
            inner: ScriptedProvider::new(turns),
            sent: Mutex::default(),
        })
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
            messages: req.messages.to_vec(),
        });
        self.inner.stream(req)
    }
}

fn usage(total: u64) -> TokenUsage {
    TokenUsage::new(total, 0)
}

fn reflecting(llm: Arc<dyn LlmProvider>, reflection: Reflection) -> (Agent, Arc<InMemorySessions>) {
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
    let agent = Agent::builder(llm, sessions.clone())
        .reflect(reflection)
        .build();
    (agent, sessions)
}

#[tokio::test]
async fn a_critique_keeps_the_cache_prefix_forbids_tools_and_reports_its_usage() {
    let llm = Watching::new([
        Turn::text("draft").with_usage(usage(10)),
        Turn::text("better").with_usage(usage(7)),
    ]);
    let started = Arc::new(AtomicUsize::new(0));
    let tools = registry([
        Arc::new(Search::new(&started, |_| Duration::ZERO)) as Arc<dyn Tool>,
        Arc::new(Search::new(&started, |_| Duration::ZERO).named("fetch")),
    ]);
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
    let agent = Agent::builder(llm.clone(), sessions)
        .tools(tools)
        .reflect(Reflection::new(NonZeroU32::MIN))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;

    let sent = llm.sent.lock().unwrap().clone();
    assert_eq!(sent.len(), 2);
    let (answer, critique) = (&sent[0], &sent[1]);
    assert_eq!((answer.forbidden, answer.tools), (false, 2));
    assert_eq!((critique.forbidden, critique.tools), (true, 2));
    // The same system message (chaining hint merged) opens both requests.
    assert!(answer.messages[0].content.contains("<output_of:"));
    assert_eq!(critique.messages[0], answer.messages[0]);
    let prompt = critique.messages.last().unwrap();
    assert_eq!(prompt.role, Role::User);
    assert!(prompt.content.starts_with("Review your previous answer"));

    let usage: Vec<_> = events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::Usage(u) => Some((u.usage.total_tokens, e.source.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(usage, [(10, None), (7, None)]);
    let draft = events
        .iter()
        .find(|e| matches!(&e.kind, EventKind::Content(c) if c.text == "better"))
        .unwrap();
    assert_eq!(draft.source.as_deref(), Some("reflect:1"));
}

#[tokio::test]
async fn answer_returns_the_revision_and_a_revision_drops_the_drafts_provider_state() {
    let state = ProviderState::new("anthropic", &b"[1]"[..]);
    let draft = Turn::deltas([
        Delta::Text("draft".into()),
        Delta::ProviderState(state.clone()),
    ]);
    let llm = Arc::new(ScriptedProvider::new([
        draft.clone(),
        Turn::text("better"),
        draft,
        Turn::text("draft"),
    ]));
    let (agent, sessions) = reflecting(llm, Reflection::new(NonZeroU32::MIN));

    assert_eq!(
        agent.answer("s", Message::user("hi")).await.unwrap(),
        "better"
    );
    let stored = sessions.history("s").await.unwrap();
    let last = stored.last().unwrap();
    assert_eq!(last.content, "better");
    assert_eq!(last.provider_state, None);

    // A verbatim repeat changes nothing, so the state stays.
    assert_eq!(
        agent.answer("s", Message::user("again")).await.unwrap(),
        "draft"
    );
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().provider_state, Some(state));
}

#[tokio::test]
async fn the_answer_is_saved_before_the_critique() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("draft"),
        Turn::func(|_| Box::pin(stream::pending())),
    ]));
    let (agent, sessions) = reflecting(llm, Reflection::new(NonZeroU32::MIN));
    let mut run = agent.run("s", Message::user("hi"));
    while let Some(ev) = run.next().await {
        if matches!(&ev.kind, EventKind::Thought(t) if t.message.starts_with("Self-critique pass"))
        {
            break;
        }
    }
    drop(run);
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().content, "draft");
}

#[tokio::test(start_paused = true)]
async fn a_critique_that_fails_transiently_is_retried() {
    let down = || LlmError::Transport {
        provider: "test".into(),
        source: "connection reset".into(),
    };
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("draft"),
        Turn::fail(down),
        Turn::text("better"),
    ]));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .reflect(Reflection::new(NonZeroU32::MIN))
        .retry(RetryPolicy::new(1))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    // The retry notice is tagged with the round, like the critique itself.
    assert!(events.iter().any(|e| {
        matches!(&e.kind, EventKind::Thought(t) if t.message.contains("attempt 1/1"))
            && e.source.as_deref() == Some("reflect:1")
    }));
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().content, "better");
}

#[tokio::test]
async fn a_non_finite_score_is_unranked() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("draft"),
        Turn::text("odd"),
    ]));
    let scorer = |c: Candidate<'_>| -> Result<f64, ScoreError> {
        Ok(if c.round == 0 { 1.0 } else { f64::NAN })
    };
    let reflection = Reflection::new(NonZeroU32::MIN).with_scorer(scorer);
    let (agent, sessions) = reflecting(llm, reflection);
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    let thoughts: Vec<_> = events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::Thought(t) => Some(t.message.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        thoughts,
        [
            "Self-critique pass 1/1...",
            "Scorer failed on round 1: score NaN is not a finite number",
            "Self-critique pass 1 discarded: the scorer could not rank it.",
        ]
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Reflected(_)))
    );
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().content, "draft");
}

#[tokio::test]
async fn an_empty_answer_is_not_critiqued() {
    let llm = Arc::new(ScriptedProvider::new([Turn::text("")]));
    let (agent, _) = reflecting(llm.clone(), Reflection::new(NonZeroU32::MIN));
    assert_eq!(agent.answer("s", Message::user("hi")).await.unwrap(), "");
    assert_eq!(llm.turns_taken(), 1);
}

#[test]
fn a_scorer_sees_the_conversation_it_ranks() {
    let messages = [Message::user("q"), Message::assistant("a")];
    let seen = |c: Candidate<'_>| -> Result<f64, ScoreError> {
        match c.messages.last() {
            Some(m) if m.content == c.answer => Ok(1.0),
            _ => panic!("candidate is not the last message"),
        }
    };
    let candidate = Candidate::new("a", &messages, 0);
    assert_eq!(seen(candidate).unwrap(), 1.0);
}

#[tokio::test(start_paused = true)]
async fn a_stop_keeps_the_results_of_speculations_that_already_ran() {
    // Four decisions build the streak. The last wave's three calls all
    // finish while its response is still open, so each is a finished
    // speculation when the wave reaches it; the stop at c5 must not store
    // c6 and c7 as never run.
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |_| Duration::ZERO);
    let calls: Vec<_> = (5..=7)
        .map(|i| Delta::ToolCall(ToolCall::new(format!("c{i}"), "search", r#"{"q":"x"}"#)))
        .collect();
    let wave = Turn::func(move |_| {
        let open = stream::once(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Ok(Delta::Usage(TokenUsage::new(1, 1)))
        });
        Box::pin(stream::iter(calls.clone()).map(Ok).chain(open))
    });
    let llm = Arc::new(ScriptedProvider::new(search_steps(1..=4).chain([wave])));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .speculative_tools(true)
        .build();
    let err = agent
        .answer("s", Message::user("find x"))
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::LoopDetected { .. }), "{err:?}");
    assert_eq!(started.load(Ordering::SeqCst), 7);
    let stored = sessions.history("s").await.unwrap();
    let results = results(&stored);
    assert_eq!(results.len(), 7);
    assert!(results.iter().all(|(_, r)| *r != ABORTED), "{results:?}");
}

#[tokio::test(start_paused = true)]
async fn a_run_cut_off_at_a_loop_warning_keeps_the_warned_result() {
    let started = Arc::new(AtomicUsize::new(0));
    let search = Search::new(&started, |_| Duration::ZERO);
    let llm = Arc::new(ScriptedProvider::new(search_steps(1..=3)));
    let sessions = Arc::new(InMemorySessions::new());
    let agent = Agent::builder(llm, sessions.clone())
        .tools(registry([Arc::new(search) as Arc<dyn Tool>]))
        .build();
    let mut run = agent.run("s", Message::user("find x"));
    while let Some(ev) = run.next().await {
        if matches!(&ev.kind, EventKind::Thought(t) if t.message.contains("anti-loop warning")) {
            break;
        }
    }
    drop(run);
    let stored = sessions.history("s").await.unwrap();
    let results = results(&stored);
    assert_eq!(results.len(), 3);
    assert!(results[2].1.contains(WARNING));
}

#[tokio::test]
async fn a_run_cut_off_after_an_adopted_revision_stores_the_revision() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("A"),
        Turn::text("B"),
        Turn::func(|_| Box::pin(stream::pending())),
    ]));
    let (agent, sessions) = reflecting(llm, Reflection::new(NonZeroU32::new(2).unwrap()));
    let mut run = agent.run("s", Message::user("hi"));
    while let Some(ev) = run.next().await {
        if matches!(ev.kind, EventKind::Reflected(_)) {
            break;
        }
    }
    drop(run);
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().content, "B");
}

#[tokio::test]
async fn a_verbatim_repeat_of_an_answer_with_trailing_whitespace_is_no_change() {
    let state = ProviderState::new("anthropic", &b"[1]"[..]);
    let draft = Turn::deltas([
        Delta::Text("Paris.\n".into()),
        Delta::ProviderState(state.clone()),
    ]);
    let llm = Arc::new(ScriptedProvider::new([draft, Turn::text("Paris.")]));
    let (agent, sessions) = reflecting(llm, Reflection::new(NonZeroU32::MIN));
    let events: Vec<Event> = agent.run("s", Message::user("hi")).collect().await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Reflected(_)))
    );
    let stored = sessions.history("s").await.unwrap();
    assert_eq!(stored.last().unwrap().provider_state, Some(state));
}
