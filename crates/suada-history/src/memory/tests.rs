use std::collections::BTreeMap;
use std::time::{Duration, SystemTime};

use futures_executor::block_on;
use suada_core::{
    AsyncTask, BehaviorProfile, Compaction, Message, SessionError, SessionManager, ToolCall,
};

use super::*;
use crate::{SessionCatalog, SessionQuery};

fn record(summary: &str) -> Message {
    let mut record = Message::system(summary);
    record.compaction = Some(Compaction::new(12));
    record
}

fn listed(store: &InMemorySessions, query: &SessionQuery) -> Vec<String> {
    block_on(store.query("", query))
        .unwrap()
        .into_iter()
        .map(|m| m.key)
        .collect()
}

#[test]
fn unseen_session_is_empty_without_a_prompt() {
    let store = InMemorySessions::new();
    assert_eq!(block_on(store.history("nope")).unwrap(), []);
}

#[test]
fn saved_history_reads_back_unchanged() {
    let store = InMemorySessions::new();
    let msgs = [Message::user("hi"), Message::assistant("hello")];
    block_on(store.save_history("s", &msgs)).unwrap();
    assert_eq!(block_on(store.history("s")).unwrap(), msgs);
    assert_eq!(block_on(store.history("other")).unwrap(), []);
}

#[test]
fn prompt_is_not_prepended_to_a_history_without_one() {
    let store = InMemorySessions::new().with_system_prompt("p");
    let msgs = [Message::user("hi")];
    block_on(store.save_history("s", &msgs)).unwrap();
    assert_eq!(block_on(store.history("s")).unwrap(), msgs);
}

#[test]
fn a_compaction_record_at_the_head_keeps_its_summary() {
    let store = InMemorySessions::new().with_system_prompt("You are terse.");
    let stored = [record("Summary: the user wants X."), Message::user("go on")];
    block_on(store.save_history("s", &stored)).unwrap();
    let read = block_on(store.history("s")).unwrap();
    assert_eq!(
        read,
        [
            Message::system("You are terse."),
            stored[0].clone(),
            Message::user("go on")
        ]
    );
}

/// Departure from Go, which reads a session stored empty without its
/// prompt: a fork at 0 would then run with no system prompt at all.
#[test]
fn a_history_stored_empty_reads_as_the_prompt() {
    let store = InMemorySessions::new().with_system_prompt("p");
    block_on(store.save_history("s", &[])).unwrap();
    assert_eq!(
        block_on(store.history("s")).unwrap(),
        [Message::system("p")]
    );
}

#[test]
fn a_fork_index_counts_the_prompt_read_in_front_of_a_record() {
    // Read: [prompt, record, user, assistant, user]. Forking at 4 (before
    // the last user message, as `fork_at_last_user` would) keeps the record
    // and the first exchange, nothing of the read-only prompt.
    let store = InMemorySessions::new().with_system_prompt("p");
    let stored = [
        record("earlier"),
        Message::user("a"),
        Message::assistant("b"),
        Message::user("c"),
    ];
    block_on(store.save_history("s", &stored)).unwrap();
    block_on(store.fork("s", 4, "f")).unwrap();
    let read = block_on(store.history("f")).unwrap();
    assert_eq!(
        read,
        [
            Message::system("p"),
            stored[0].clone(),
            stored[1].clone(),
            stored[2].clone()
        ]
    );
    block_on(store.fork("s", 1, "g")).unwrap();
    assert_eq!(
        block_on(store.history("g")).unwrap(),
        [Message::system("p")]
    );
}

#[test]
fn a_fork_never_ends_inside_a_tool_turn_and_replaces_its_target() {
    let store = InMemorySessions::new();
    let stored = [
        Message::user("look up a and b"),
        Message::assistant_tool_calls(
            "",
            vec![
                ToolCall::new("c1", "lookup", "{}"),
                ToolCall::new("c2", "lookup", "{}"),
            ],
        ),
        Message::tool_result("c1", "sunny"),
        Message::tool_result("c2", "rainy"),
    ];
    block_on(store.save_history("s", &stored)).unwrap();
    block_on(store.save_history("f", &[Message::user("old")])).unwrap();
    block_on(store.set_title("f", Some("old title"))).unwrap();
    let tasks = BTreeMap::from([("t".to_owned(), AsyncTask::running("t", "w"))]);
    block_on(store.save_async_tasks("f", &tasks)).unwrap();

    block_on(store.fork("s", 3, "f")).unwrap();
    assert_eq!(block_on(store.history("f")).unwrap(), stored[..1]);
    assert!(block_on(store.async_tasks("f")).unwrap().is_empty());
    let metas = block_on(store.query("f", &SessionQuery::default())).unwrap();
    assert_eq!(metas[0].title, None);
}

#[test]
fn forking_a_session_never_saved_is_not_found() {
    let store = InMemorySessions::new().with_system_prompt("p");
    block_on(store.set_title("titled", Some("only a title"))).unwrap();
    for from in ["missing", "titled"] {
        let err = block_on(store.fork(from, 1, "f")).unwrap_err();
        assert!(
            matches!(err, SessionError::NotFound { ref key, .. } if key == from),
            "{err}"
        );
    }
}

#[test]
fn an_entry_with_only_tasks_or_a_title_is_not_listed() {
    let store = InMemorySessions::new();
    let tasks = BTreeMap::from([("t".to_owned(), AsyncTask::running("t", "w"))]);
    block_on(store.save_async_tasks("tasks", &tasks)).unwrap();
    block_on(store.set_title("titled", Some("T"))).unwrap();
    assert_eq!(
        listed(&store, &SessionQuery::default()),
        Vec::<String>::new()
    );
    assert_eq!(block_on(store.async_tasks("tasks")).unwrap(), tasks);
    // The title waits for the first save.
    block_on(store.save_history("titled", &[Message::user("hi")])).unwrap();
    let metas = block_on(store.query("", &SessionQuery::default())).unwrap();
    assert_eq!(metas[0].title.as_deref(), Some("T"));
}

#[test]
fn an_empty_title_clears_it() {
    let store = InMemorySessions::new();
    block_on(store.save_history("s", &[Message::user("hi")])).unwrap();
    block_on(store.set_title("s", Some("T"))).unwrap();
    block_on(store.set_title("s", Some(""))).unwrap();
    let metas = block_on(store.query("", &SessionQuery::default())).unwrap();
    assert_eq!(metas[0].title, None);
}

#[test]
fn soft_deleted_sessions_stay_readable_and_purge_only_the_old_ones() {
    let store = InMemorySessions::new();
    for key in ["a", "b", "c"] {
        block_on(store.save_history(key, &[Message::user(key)])).unwrap();
    }
    block_on(store.soft_delete("a")).unwrap();
    let cutoff = SystemTime::now() + Duration::from_millis(1);
    // Deleted again: keeps the first time.
    block_on(store.soft_delete("a")).unwrap();
    assert_eq!(block_on(store.history("a")).unwrap(), [Message::user("a")]);

    let all = SessionQuery {
        include_deleted: true,
        order: crate::SessionOrder::Key,
        ..SessionQuery::default()
    };
    assert_eq!(listed(&store, &all), ["a", "b", "c"]);
    assert_eq!(listed(&store, &SessionQuery::default()), ["c", "b"]);

    // Deleted after the cutoff: survives the purge.
    let later = store.clock.now().max(cutoff) + Duration::from_secs(1);
    let mut state = store.lock();
    state.sessions.get_mut("b").unwrap().deleted_at = Some(later);
    drop(state);
    assert_eq!(block_on(store.purge_deleted_before(cutoff)).unwrap(), 1);
    assert_eq!(listed(&store, &all), ["b", "c"]);
}

#[test]
fn saves_in_the_same_microsecond_still_list_most_recent_first() {
    let store = InMemorySessions::new();
    let keys: Vec<String> = (0..50).map(|i| format!("k{i:02}")).collect();
    for key in &keys {
        block_on(store.save_history(key, &[Message::user("x")])).unwrap();
    }
    let mut want = keys;
    want.reverse();
    assert_eq!(listed(&store, &SessionQuery::default()), want);
}

#[tokio::test(start_paused = true)]
async fn idle_sessions_are_dropped_and_used_ones_kept() {
    let ttl = Duration::from_secs(60);
    let store = InMemorySessions::new().with_idle_ttl(ttl);
    store
        .save_history("idle", &[Message::user("a")])
        .await
        .unwrap();
    store
        .save_history("used", &[Message::user("b")])
        .await
        .unwrap();
    store.set_title("titled", Some("T")).await.unwrap();

    tokio::time::advance(Duration::from_secs(45)).await;
    store.history("used").await.unwrap();
    tokio::time::advance(Duration::from_secs(30)).await;
    // 75 s idle for "idle" and "titled", 30 s for "used".
    store
        .save_history("new", &[Message::user("c")])
        .await
        .unwrap();
    let all = SessionQuery {
        order: crate::SessionOrder::Key,
        ..SessionQuery::default()
    };
    assert_eq!(listed(&store, &all), ["new", "used"]);
    assert_eq!(store.history("idle").await.unwrap(), []);

    tokio::time::advance(Duration::from_secs(61)).await;
    assert_eq!(store.evict_idle(), 2);
    assert_eq!(
        InMemorySessions::new().evict_idle(),
        0,
        "no TTL, no eviction"
    );
}

#[test]
fn delete_removes_everything_and_missing_is_fine() {
    let store = InMemorySessions::new().with_system_prompt("p");
    block_on(store.save_history("s", &[Message::user("hi")])).unwrap();
    let tasks = BTreeMap::from([("t".to_owned(), AsyncTask::running("t", "w"))]);
    block_on(store.save_async_tasks("s", &tasks)).unwrap();
    block_on(store.delete("s")).unwrap();
    block_on(store.delete("s")).unwrap();
    assert_eq!(
        block_on(store.history("s")).unwrap(),
        [Message::system("p")]
    );
    assert!(block_on(store.async_tasks("s")).unwrap().is_empty());
}

#[tokio::test]
async fn profiles_are_kept_copied_by_forks_and_cleared_by_an_empty_one() {
    let store = InMemorySessions::new();
    assert_eq!(store.profile("s").await.unwrap(), None);
    store
        .save_history("s", &[Message::user("a"), Message::assistant("b")])
        .await
        .unwrap();
    let profile = BehaviorProfile::new("terse", 2);
    store.save_profile("s", &profile).await.unwrap();
    assert_eq!(store.profile("s").await.unwrap(), Some(profile));
    store.fork("s", 1, "f").await.unwrap();
    // The branch keeps one message: the profile has read that one.
    let forked = BehaviorProfile::new("terse", 1);
    assert_eq!(store.profile("f").await.unwrap(), Some(forked));
    store
        .save_profile("s", &BehaviorProfile::new("", 9))
        .await
        .unwrap();
    assert_eq!(store.profile("s").await.unwrap(), None);
    assert_eq!(
        store.history("s").await.unwrap().len(),
        2,
        "the history stays"
    );
}

#[tokio::test]
async fn a_profile_for_a_session_not_saved_is_not_kept() {
    let store = InMemorySessions::new();
    store
        .save_profile("gone", &BehaviorProfile::new("p", 2))
        .await
        .unwrap();
    assert_eq!(store.profile("gone").await.unwrap(), None);
    let listed = store.query("", &SessionQuery::default()).await.unwrap();
    assert_eq!(listed, []);
}

#[tokio::test]
async fn a_fork_s_profile_has_read_no_more_than_the_fork_keeps() {
    let store = InMemorySessions::new();
    let msgs = [
        Message::user("a"),
        Message::assistant("b"),
        Message::user("c"),
    ];
    store.save_history("s", &msgs).await.unwrap();
    store
        .save_profile("s", &BehaviorProfile::new("p", 3))
        .await
        .unwrap();
    store.fork("s", 2, "f").await.unwrap();
    assert_eq!(
        store.profile("f").await.unwrap(),
        Some(BehaviorProfile::new("p", 2))
    );
}
