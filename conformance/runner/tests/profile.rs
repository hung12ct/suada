//! Phase 6b gate: the behavior-profile summarizer against Go's
//! `SummaryProvider` and `InMemSessionManager`. The summary request (the
//! transcript, the prompt, the token cap, the trimmed reply), when a
//! summary is due and which messages it reads, and how the profile joins
//! the system prompt a request carries.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::sync::{Arc, Mutex};

use futures_util::{StreamExt as _, stream};
use serde_json::Value;
use suada_agent::{Agent, ProfileSummarizer};
use suada_conformance::{Fixture, fixtures_root, load_dir};
use suada_core::{BehaviorProfile, Delta, Message, Role, SessionManager as _};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};

fn fixture() -> Fixture {
    load_dir(&fixtures_root().join("history"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "history.profile")
        .unwrap_or_else(|| panic!("no history.profile fixture; run the Go harness"))
}

/// What a summary call was sent: the system text, the user text and the
/// token cap.
type Sent = Arc<Mutex<Vec<(String, String, Option<u32>)>>>;

/// A turn streaming `chunks` that logs what it was sent.
fn replying(sent: &Sent, chunks: Vec<String>) -> Turn {
    let sent = Arc::clone(sent);
    Turn::func(move |req| {
        let roles: Vec<Role> = req.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::System, Role::User],
            "Go sends a system and a user message"
        );
        let text = |i: usize| req.messages[i].content.clone();
        let cap = req.max_tokens.map(std::num::NonZero::get);
        sent.lock().unwrap().push((text(0), text(1), cap));
        let deltas: Vec<_> = chunks.iter().map(|c| Ok(Delta::Text(c.clone()))).collect();
        Box::pin(stream::iter(deltas))
    })
}

#[tokio::test]
async fn the_summary_request_is_go_s() {
    let f = fixture();
    for case in f.payload["requests"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let sent = Sent::default();
        let chunks: Vec<String> = serde_json::from_value(case["reply"].clone()).unwrap_or_default();
        let llm = ScriptedProvider::new([replying(&sent, chunks)]);
        let summarizer = ProfileSummarizer::new(Arc::new(llm));
        let messages: Vec<Message> =
            serde_json::from_value(case["messages"].clone()).unwrap_or_default();
        let previous = case["previous"].as_str().filter(|p| !p.is_empty());
        let merged = summarizer.summarize(&messages, previous).await.unwrap();
        // `None` keeps the profile (the job stores `previous` again): what
        // Go's provider returns as `previous` itself.
        let result = merged.as_deref().or(previous).unwrap_or_default();
        assert_eq!(result, case["result"], "{name}");

        let sent = sent.lock().unwrap();
        assert_eq!(
            !sent.is_empty(),
            case["called"].as_bool().unwrap(),
            "{name}"
        );
        if let Some((system, user, cap)) = sent.first() {
            assert_eq!(system, &case["system"], "{name}: system");
            assert_eq!(user, &case["user"], "{name}: user");
            assert_eq!(cap.map(u64::from), case["max_tokens"].as_u64(), "{name}");
        }
    }
}

#[test]
fn summaries_are_due_when_go_starts_them() {
    let f = fixture();
    let p = &f.payload;
    assert_eq!(
        (p["first_at"].as_u64(), p["every"].as_u64()),
        (Some(20), Some(10))
    );
    let summarizer = ProfileSummarizer::new(Arc::new(ScriptedProvider::new([])));
    let mut profile: Option<BehaviorProfile> = None;
    for t in p["triggers"].as_array().unwrap() {
        let len = usize::try_from(t["len"].as_u64().unwrap()).unwrap();
        let covered = profile.as_ref().map_or(0, |p| p.covered);
        let due = summarizer.pending(len, covered);
        if t["fired"].as_bool().unwrap() {
            let from = usize::try_from(t["from"].as_u64().unwrap_or(0)).unwrap();
            assert_eq!(due, Some(from..len), "at {len}");
            let previous = profile.as_ref().map_or("", |p| p.text.as_str());
            assert_eq!(previous, t["previous"].as_str().unwrap_or_default());
            let n = p["triggers"]
                .as_array()
                .unwrap()
                .iter()
                .take_while(|u| u["len"] != t["len"])
                .filter(|u| u["fired"] == Value::Bool(true))
                .count();
            profile = Some(BehaviorProfile::new(format!("profile {}", n + 1), len));
        } else {
            assert_eq!(due, None, "at {len}");
        }
    }
}

/// Go reads the profile into the stored prompt; the agent joins it to the
/// request's, to the same text.
#[tokio::test]
async fn the_profile_joins_the_system_prompt_as_go_reads_it() {
    let f = fixture();
    let p = &f.payload;
    let sessions =
        Arc::new(InMemorySessions::new().with_system_prompt(p["system_prompt"].as_str().unwrap()));
    let last = p["triggers"].as_array().unwrap().last().unwrap();
    let len = usize::try_from(last["len"].as_u64().unwrap()).unwrap();
    let prompt = p["system_prompt"].as_str().unwrap();
    let header = "\n\n[USER BEHAVIORAL PROFILE & LONG-TERM MEMORY]: ";
    let text = p["read_system"]
        .as_str()
        .unwrap()
        .strip_prefix(&format!("{prompt}{header}"))
        .unwrap();
    // A profile is kept for a saved session only.
    sessions.save_history("s", &[]).await.unwrap();
    let profile = BehaviorProfile::new(text, len);
    sessions.save_profile("s", &profile).await.unwrap();

    let systems = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&systems);
    let main = ScriptedProvider::new([Turn::func(move |req| {
        let first = req.messages.first().filter(|m| m.role == Role::System);
        log.lock().unwrap().push(first.map(|m| m.content.clone()));
        Box::pin(stream::iter([Ok(Delta::Text("ok".into()))]))
    })]);
    let summarizer = ProfileSummarizer::new(Arc::new(ScriptedProvider::new([]).strict()));
    let agent = Agent::builder(Arc::new(main), sessions)
        .profile_summarizer(summarizer)
        .build();
    let mut events = agent.run("s", Message::user("hi"));
    while events.next().await.is_some() {}
    agent.shutdown().await;
    let systems = systems.lock().unwrap();
    assert_eq!(systems[0].as_deref(), p["read_system"].as_str());
}
