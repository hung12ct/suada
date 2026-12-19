//! Behavior profiles: read into every request of a run, updated in the
//! background after runs that saved enough new messages.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{StreamExt as _, stream};
use suada_agent::MemoryConfig;
use suada_agent::{Agent, ProfileSummarizer};
use suada_core::memory::{Note, NoteStore as _};
use suada_core::{
    AsyncTask, BehaviorProfile, BoxFuture, Delta, Message, Role, SessionError, SessionManager,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_memory::InMemoryNotes;
use suada_tools::Registry;
use suada_tools::fake::FakeTool;
use tokio::sync::Semaphore;

const HEADER: &str = "[USER BEHAVIORAL PROFILE & LONG-TERM MEMORY]: ";

/// A turn answering `reply` that logs each request's system text and its
/// last message.
fn logging(log: &Arc<Mutex<Vec<(String, String)>>>, reply: &'static str) -> Turn {
    let log = Arc::clone(log);
    Turn::func(move |req| {
        let system = req
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .map(|m| m.content.as_str())
            .collect();
        let last = req
            .messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default();
        log.lock().unwrap().push((system, last));
        Box::pin(stream::iter([Ok(Delta::Text(reply.into()))]))
    })
}

fn every_two(llm: ScriptedProvider) -> ProfileSummarizer {
    let two = NonZeroUsize::new(2).unwrap();
    ProfileSummarizer::new(Arc::new(llm)).with_schedule(two, two)
}

async fn run(agent: &Agent, input: &str) {
    let mut events = agent.run("s", Message::user(input));
    while events.next().await.is_some() {}
}

#[tokio::test]
async fn a_profile_is_learned_after_a_run_and_read_into_the_next() {
    let sessions = Arc::new(InMemorySessions::new());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let summaries = Arc::new(Mutex::new(Vec::new()));
    let main = ScriptedProvider::new([]).with_default(logging(&requests, "ok"));
    let cheap = ScriptedProvider::new([
        logging(&summaries, "Prefers terse answers."),
        logging(&summaries, "Prefers terse answers in Rust."),
    ]);
    let agent = Agent::builder(Arc::new(main), sessions.clone())
        .profile_summarizer(every_two(cheap))
        .build();

    run(&agent, "hi").await;
    agent.shutdown().await;
    let learned = sessions.profile("s").await.unwrap();
    assert_eq!(
        learned,
        Some(BehaviorProfile::new("Prefers terse answers.", 2))
    );

    run(&agent, "in Rust please").await;
    agent.shutdown().await;
    let requests = requests.lock().unwrap().clone();
    assert!(!requests[0].0.contains(HEADER), "no profile yet");
    assert!(
        requests[1]
            .0
            .ends_with(&format!("{HEADER}Prefers terse answers.")),
        "{:?}",
        requests[1].0
    );
    let summaries = summaries.lock().unwrap().clone();
    assert_eq!(
        summaries[1].1,
        "EXISTING PROFILE:\nPrefers terse answers.\n\n\
         NEW MESSAGES TO ANALYZE:\n[USER]: in Rust please\n[AI]: ok\n"
    );
    let updated = sessions.profile("s").await.unwrap().unwrap();
    assert_eq!(
        updated,
        BehaviorProfile::new("Prefers terse answers in Rust.", 4)
    );
    let stored = sessions.history("s").await.unwrap();
    assert!(
        stored.iter().all(|m| !m.content.contains(HEADER)),
        "never stored"
    );
}

/// The profile is model-written: one quoting the chaining marker must not
/// switch the chaining hint off.
#[tokio::test]
async fn a_profile_quoting_a_marker_switches_no_hint_off() {
    let sessions = Arc::new(InMemorySessions::new());
    // A profile is kept for a saved session only.
    sessions.save_history("s", &[]).await.unwrap();
    let quoting = BehaviorProfile::new("Writes <output_of: often.", 0);
    sessions.save_profile("s", &quoting).await.unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let main = ScriptedProvider::new([]).with_default(logging(&requests, "ok"));
    let mut tools = Registry::builder();
    // The chaining hint needs two tools.
    for name in ["lookup", "fetch"] {
        tools.register(FakeTool::new(name)).unwrap();
    }
    let agent = Agent::builder(Arc::new(main), sessions)
        .tools(tools.build().unwrap())
        .profile_summarizer(every_two(ScriptedProvider::new([])))
        .build();
    run(&agent, "hi").await;
    let system = requests.lock().unwrap()[0].0.clone();
    assert!(system.contains("Writes <output_of: often."), "{system}");
    assert!(system.contains("embed a reference of the form"), "{system}");
}

#[tokio::test]
async fn a_failed_summary_keeps_the_profile_and_tries_again() {
    let sessions = Arc::new(InMemorySessions::new());
    let cheap = ScriptedProvider::new([
        Turn::fail(|| suada_core::LlmError::Transport {
            provider: "fake".into(),
            source: "connection reset".into(),
        }),
        Turn::text("learned"),
    ]);
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), sessions.clone())
        .profile_summarizer(every_two(cheap))
        .build();
    run(&agent, "a").await;
    agent.shutdown().await;
    assert_eq!(sessions.profile("s").await.unwrap(), None);
    run(&agent, "b").await;
    agent.shutdown().await;
    let profile = sessions.profile("s").await.unwrap();
    assert_eq!(profile, Some(BehaviorProfile::new("learned", 4)));
}

/// A turn that waits for a permit on `gate` before answering `reply`,
/// counting its calls.
fn gated(gate: &Arc<Semaphore>, calls: &Arc<AtomicUsize>, reply: &'static str) -> Turn {
    let (gate, calls) = (Arc::clone(gate), Arc::clone(calls));
    Turn::func(move |_| {
        calls.fetch_add(1, Ordering::SeqCst);
        let gate = Arc::clone(&gate);
        Box::pin(stream::once(async move {
            gate.acquire().await.unwrap().forget();
            Ok(Delta::Text(reply.into()))
        }))
    })
}

/// Waits until `calls` reaches `n`, letting the background run.
async fn until(calls: &AtomicUsize, n: usize) {
    while calls.load(Ordering::SeqCst) < n {
        tokio::task::yield_now().await;
    }
}

/// While a summary runs, a run that makes another due starts none; the
/// running one looks again when it is done and reads what came meanwhile,
/// merged into what it just learned.
#[tokio::test]
async fn one_summary_runs_per_session_and_picks_up_what_came_meanwhile() {
    let sessions = Arc::new(InMemorySessions::new());
    let (gate, calls) = (Arc::new(Semaphore::new(0)), Arc::new(AtomicUsize::new(0)));
    let summaries = Arc::new(Mutex::new(Vec::new()));
    let cheap =
        ScriptedProvider::new([gated(&gate, &calls, "first"), logging(&summaries, "second")]);
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), sessions.clone())
        .profile_summarizer(every_two(cheap))
        .build();
    run(&agent, "a").await;
    until(&calls, 1).await;
    run(&agent, "b").await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "no second summary while one runs"
    );
    gate.add_permits(1);
    agent.shutdown().await;
    let summaries = summaries.lock().unwrap().clone();
    assert_eq!(summaries.len(), 1);
    assert!(
        summaries[0].1.starts_with("EXISTING PROFILE:\nfirst\n"),
        "{:?}",
        summaries[0].1
    );
    let profile = sessions.profile("s").await.unwrap();
    assert_eq!(profile, Some(BehaviorProfile::new("second", 4)));
}

/// A summary that ends after its session was deleted does not bring the
/// session, or its profile, back.
#[tokio::test]
async fn a_summary_ending_after_a_delete_stores_nothing() {
    let sessions = Arc::new(InMemorySessions::new());
    let (gate, calls) = (Arc::new(Semaphore::new(0)), Arc::new(AtomicUsize::new(0)));
    let cheap = ScriptedProvider::new([gated(&gate, &calls, "learned")]);
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), sessions.clone())
        .profile_summarizer(every_two(cheap))
        .build();
    run(&agent, "a").await;
    until(&calls, 1).await;
    sessions.delete("s").await.unwrap();
    gate.add_permits(1);
    agent.shutdown().await;
    assert_eq!(sessions.profile("s").await.unwrap(), None);
    assert_eq!(sessions.history("s").await.unwrap(), []);
}

#[tokio::test]
async fn a_panicking_summary_lets_the_next_run_summarize() {
    let sessions = Arc::new(InMemorySessions::new());
    let cheap = ScriptedProvider::new([
        Turn::func(|_| panic!("summarizer bug")),
        Turn::text("learned"),
    ]);
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), sessions.clone())
        .profile_summarizer(every_two(cheap))
        .build();
    run(&agent, "a").await;
    agent.shutdown().await;
    run(&agent, "b").await;
    agent.shutdown().await;
    let profile = sessions.profile("s").await.unwrap();
    assert_eq!(profile, Some(BehaviorProfile::new("learned", 4)));
}

/// A model that stops answering cannot hold `shutdown`.
#[tokio::test(start_paused = true)]
async fn a_summary_that_never_answers_times_out() {
    let sessions = Arc::new(InMemorySessions::new());
    let cheap = ScriptedProvider::new([Turn::func(|_| Box::pin(stream::pending()))]);
    let summarizer = every_two(cheap).with_timeout(Duration::from_secs(5));
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), sessions.clone())
        .profile_summarizer(summarizer)
        .build();
    run(&agent, "a").await;
    agent.shutdown().await;
    assert_eq!(sessions.profile("s").await.unwrap(), None);
}

/// Departure from Go, which stores an empty reply and loses the profile.
#[tokio::test]
async fn an_empty_reply_keeps_the_profile_and_reads_on() {
    let sessions = Arc::new(InMemorySessions::new());
    let first = [Message::user("a"), Message::assistant("b")];
    sessions.save_history("s", &first).await.unwrap();
    sessions
        .save_profile("s", &BehaviorProfile::new("old", 2))
        .await
        .unwrap();
    let cheap = ScriptedProvider::new([Turn::text("  ")]);
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), sessions.clone())
        .profile_summarizer(every_two(cheap))
        .build();
    run(&agent, "c").await;
    agent.shutdown().await;
    let profile = sessions.profile("s").await.unwrap();
    assert_eq!(profile, Some(BehaviorProfile::new("old", 4)));
}

/// A store that keeps every session method but profiles.
struct NoProfiles(InMemorySessions);

impl SessionManager for NoProfiles {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        self.0.history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.0.save_history(key, messages)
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
        tasks: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.0.save_async_tasks(key, tasks)
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        self.0.delete(key)
    }
}

/// A store without profiles costs no summary calls, run after run.
#[tokio::test]
async fn a_store_without_profiles_makes_no_summary_call() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let cheap = ScriptedProvider::new([]).with_default(Turn::func(move |_| {
        counted.fetch_add(1, Ordering::SeqCst);
        Box::pin(stream::iter([Ok(Delta::Text("p".into()))]))
    }));
    let store = Arc::new(NoProfiles(InMemorySessions::new()));
    let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), store)
        .profile_summarizer(every_two(cheap))
        .build();
    for input in ["a", "b", "c"] {
        run(&agent, input).await;
        agent.shutdown().await;
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// Go's order in the system prompt: the prompt, the profile, the memory
/// notes, then the chaining hint.
#[tokio::test]
async fn the_profile_sits_between_the_prompt_and_the_notes() {
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("P."));
    sessions
        .save_history("s", &[Message::system("P.")])
        .await
        .unwrap();
    sessions
        .save_profile("s", &BehaviorProfile::new("terse", 0))
        .await
        .unwrap();
    let notes = Arc::new(InMemoryNotes::new());
    notes.put("s", Note::new("k", "a note")).await.unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let main = ScriptedProvider::new([]).with_default(logging(&requests, "ok"));
    let mut tools = Registry::builder();
    for name in ["lookup", "fetch"] {
        tools.register(FakeTool::new(name)).unwrap();
    }
    let agent = Agent::builder(Arc::new(main), sessions)
        .tools(tools.build().unwrap())
        .memory(notes, MemoryConfig::new())
        .profile_summarizer(every_two(ScriptedProvider::new([])))
        .build();
    run(&agent, "hi").await;
    let system = requests.lock().unwrap()[0].0.clone();
    let at = |part: &str| {
        system
            .find(part)
            .unwrap_or_else(|| panic!("{part:?} in {system:?}"))
    };
    assert!(
        system.starts_with(&format!("P.\n\n{HEADER}terse\n\n## Long-term memory")),
        "{system:?}"
    );
    assert!(at("- a note") < at("embed a reference of the form"));
}
