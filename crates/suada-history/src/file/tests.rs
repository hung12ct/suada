use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::{Value, json};
use suada_core::{
    AsyncTask, BehaviorProfile, InvalidKeyReason, Message, SessionError, SessionManager,
};

use super::*;
use crate::{SessionCatalog, SessionQuery};

/// A directory removed when dropped, created on demand by the store.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "suada-file-{}-{:016x}",
            std::process::id(),
            fastrand::u64(..)
        )))
    }

    fn file(&self, key: &str) -> PathBuf {
        self.0.join(format!("{key}.json"))
    }

    fn json(&self, key: &str) -> Value {
        serde_json::from_slice(&std::fs::read(self.file(key)).unwrap()).unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tasks() -> BTreeMap<String, AsyncTask> {
    BTreeMap::from([("t1".to_owned(), AsyncTask::running("t1", "worker"))])
}

async fn keys(store: &FileSessions) -> Vec<String> {
    let query = SessionQuery {
        order: crate::SessionOrder::Key,
        include_deleted: true,
        ..SessionQuery::default()
    };
    let listed = store.query("", &query).await.unwrap();
    listed.into_iter().map(|m| m.key).collect()
}

#[tokio::test]
async fn keys_that_could_leave_the_directory_are_refused() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    for key in ["", "../escape", "a/b", r"a\b", "nul\0"] {
        let err = store
            .save_history(key, &[Message::user("x")])
            .await
            .unwrap_err();
        assert!(
            matches!(err, SessionError::InvalidKey { .. }),
            "{key:?}: {err}"
        );
        let err = store.history(key).await.unwrap_err();
        assert!(
            matches!(err, SessionError::InvalidKey { .. }),
            "{key:?}: {err}"
        );
    }
    assert!(!dir.0.exists(), "nothing was written");
    let allowed = if cfg!(windows) {
        "user-1 .x"
    } else {
        "user:1 .x"
    };
    store
        .save_history(allowed, &[Message::user("x")])
        .await
        .unwrap();
    assert!(dir.file(allowed).exists());
}

#[test]
fn windows_names_are_checked_on_every_platform_s_logic() {
    for reserved in [
        "CON",
        "con.backup",
        "nul",
        "COM1",
        "lpt9.x",
        "a.",
        "a ",
        "CONIN$",
    ] {
        assert!(is_reserved_on_windows(reserved), "{reserved:?}");
    }
    for fine in ["CONSOLE", "COM", "COM10", "user-1", ".hidden", "a.b"] {
        assert!(!is_reserved_on_windows(fine), "{fine:?}");
    }
    assert_eq!(check_key(""), Err(InvalidKeyReason::Empty));
    assert_eq!(
        check_key("a/b"),
        Err(InvalidKeyReason::ForbiddenCharacter('/'))
    );
    let colon = check_key("user:1");
    if cfg!(windows) {
        assert_eq!(colon, Err(InvalidKeyReason::ForbiddenCharacter(':')));
    } else {
        assert_eq!(colon, Ok(()));
    }
}

#[tokio::test(start_paused = true)]
async fn keys_differing_only_in_case_share_a_write_lock() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    let held = store.lock("Bob").await;
    let waited = tokio::time::timeout(std::time::Duration::ZERO, store.lock("bOB")).await;
    assert!(
        waited.is_err(),
        "a case-folded key must wait on the same lock"
    );
    drop(held);
    let _free = store.lock("bOB").await;
}

/// Departure from Go, whose file store starts from an empty session on a
/// cache miss, so a fresh process saving tasks wipes the stored messages,
/// title and tombstone.
#[tokio::test]
async fn a_fresh_store_saving_tasks_keeps_what_the_file_holds() {
    let dir = TempDir::new();
    let first = FileSessions::new(&dir.0);
    first
        .save_history("s", &[Message::user("hi")])
        .await
        .unwrap();
    first.set_title("s", Some("keep")).await.unwrap();
    first.soft_delete("s").await.unwrap();

    let fresh = FileSessions::new(&dir.0);
    fresh.save_async_tasks("s", &tasks()).await.unwrap();
    assert_eq!(fresh.history("s").await.unwrap(), [Message::user("hi")]);
    let file = dir.json("s");
    assert_eq!(file["title"], "keep");
    assert!(file["deleted_at"].is_string(), "{file}");
}

#[tokio::test]
async fn a_fork_index_counts_the_prompt_read_in_front_of_a_record() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0).with_system_prompt("p");
    let mut record = Message::system("earlier");
    record.compaction = Some(suada_core::Compaction::new(3));
    let stored = [
        record,
        Message::user("a"),
        Message::assistant("b"),
        Message::user("c"),
    ];
    store.save_history("s", &stored).await.unwrap();
    store.fork("s", 4, "f").await.unwrap();
    let mut want = vec![Message::system("p")];
    want.extend_from_slice(&stored[..3]);
    assert_eq!(store.history("f").await.unwrap(), want);
}

/// Departure from Go, whose file store drops the tasks when it writes
/// (`persist` snapshots the messages only), so a restart loses them.
#[tokio::test]
async fn tasks_survive_a_new_store_and_a_history_save() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    store.save_async_tasks("s", &tasks()).await.unwrap();
    store
        .save_history("s", &[Message::user("hi")])
        .await
        .unwrap();
    let reopened = FileSessions::new(&dir.0);
    assert_eq!(reopened.async_tasks("s").await.unwrap(), tasks());
    assert_eq!(reopened.history("s").await.unwrap(), [Message::user("hi")]);
    assert_eq!(
        dir.json("s")["session"]["async_tasks"]["t1"]["status"],
        "running"
    );
}

#[tokio::test]
async fn a_session_with_only_tasks_or_a_title_is_not_listed_or_read() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0).with_system_prompt("p");
    store.save_async_tasks("tasks", &tasks()).await.unwrap();
    assert_eq!(dir.json("tasks")["session"]["messages"], Value::Null);
    assert_eq!(keys(&store).await, Vec::<String>::new());
    assert_eq!(
        store.history("tasks").await.unwrap(),
        [Message::system("p")]
    );
    // A file with tasks exists: the title goes into it.
    store.set_title("tasks", Some("T")).await.unwrap();
    assert_eq!(dir.json("tasks")["title"], "T");
    let err = store.fork("tasks", 1, "f").await.unwrap_err();
    assert!(matches!(err, SessionError::NotFound { .. }), "{err}");
}

/// Departure from Go, whose legacy fallback never runs: the bare
/// `Session` decodes as the wrapper without error, so it reads as empty.
#[tokio::test]
async fn a_legacy_bare_session_is_read_and_rewritten_as_the_wrapper() {
    let dir = TempDir::new();
    std::fs::create_dir_all(&dir.0).unwrap();
    let legacy = json!({
        "key": "old",
        "messages": [{"role": "system", "content": "stale"}, {"role": "user", "content": "hi"}],
        "async_tasks": {"t1": {"task_id": "t1", "agent_name": "worker", "status": "running"}}
    });
    std::fs::write(dir.file("old"), legacy.to_string()).unwrap();
    let store = FileSessions::new(&dir.0).with_system_prompt("p");
    assert_eq!(
        store.history("old").await.unwrap(),
        [Message::system("p"), Message::user("hi")]
    );
    assert_eq!(store.async_tasks("old").await.unwrap(), tasks());
    assert_eq!(keys(&store).await, ["old"]);

    store
        .save_history("old", &[Message::user("again")])
        .await
        .unwrap();
    let file = dir.json("old");
    assert_eq!(file["session"]["key"], "old");
    assert_eq!(file["session"]["messages"][0]["content"], "again");
    assert_eq!(file["session"]["async_tasks"]["t1"]["task_id"], "t1");
    assert!(file.get("messages").is_none(), "{file}");
}

#[tokio::test]
async fn a_corrupt_file_fails_its_reads_and_is_skipped_in_listings() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    store
        .save_history("good", &[Message::user("hi")])
        .await
        .unwrap();
    std::fs::write(dir.file("bad"), "{\"session\": {\"messages\": [tru").unwrap();
    std::fs::write(dir.0.join(".session-0123.tmp"), "partial").unwrap();
    std::fs::write(dir.0.join("notes.txt"), "not a session").unwrap();

    let err = store.history("bad").await.unwrap_err();
    assert!(matches!(err, SessionError::Storage { .. }), "{err}");
    // A save does not overwrite what it cannot read.
    assert!(store.save_history("bad", &[]).await.is_err());
    assert_eq!(keys(&store).await, ["good"]);
}

/// Departure from Go, which keeps such a title in memory: a restart
/// before the first save forgets it there.
#[tokio::test]
async fn titles_set_before_the_first_save_survive_a_restart_and_join_it() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0).with_system_prompt("p");
    store.set_title("s", Some("Named first")).await.unwrap();
    store.set_title("never", None).await.unwrap();
    assert!(!dir.file("never").exists(), "clearing creates nothing");
    assert_eq!(dir.json("s")["session"]["messages"], Value::Null);
    assert_eq!(keys(&store).await, Vec::<String>::new());

    let reopened = FileSessions::new(&dir.0).with_system_prompt("p");
    assert_eq!(reopened.history("s").await.unwrap(), [Message::system("p")]);
    reopened
        .save_history("s", &[Message::user("hi")])
        .await
        .unwrap();
    let metas = reopened.query("", &SessionQuery::default()).await.unwrap();
    assert_eq!(metas[0].title.as_deref(), Some("Named first"));

    reopened.set_title("s", None).await.unwrap();
    assert!(dir.json("s").get("title").is_none());
}

#[tokio::test]
async fn what_go_keeps_beside_the_messages_survives_and_a_fork_copies_the_behavior() {
    let dir = TempDir::new();
    std::fs::create_dir_all(&dir.0).unwrap();
    let go = json!({
        "session": {"key": "s", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
        "behavior": "Prefers short answers.",
        "updated_at": "2026-01-01T00:00:00Z",
        "title": "Greeting"
    });
    std::fs::write(dir.file("s"), go.to_string()).unwrap();
    let store = FileSessions::new(&dir.0);
    let mut history = store.history("s").await.unwrap();
    history.push(Message::user("again"));
    store.save_history("s", &history).await.unwrap();
    let file = dir.json("s");
    assert_eq!(file["behavior"], "Prefers short answers.");
    assert_eq!(file["title"], "Greeting");
    assert_ne!(file["updated_at"], "2026-01-01T00:00:00Z");

    store.fork("s", 2, "f").await.unwrap();
    let fork = dir.json("f");
    assert_eq!(fork["behavior"], "Prefers short answers.");
    assert_eq!(fork.get("title"), None);
    assert_eq!(fork["session"]["messages"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn restore_and_purge_act_on_files() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    for key in ["a", "b"] {
        store
            .save_history(key, &[Message::user(key)])
            .await
            .unwrap();
        store.soft_delete(key).await.unwrap();
    }
    store.restore("b").await.unwrap();
    assert!(dir.json("b").get("deleted_at").is_none());
    let before = SystemTime::now() + std::time::Duration::from_secs(1);
    assert_eq!(store.purge_deleted_before(before).await.unwrap(), 1);
    assert!(!dir.file("a").exists());
    assert_eq!(keys(&store).await, ["b"]);
    store.delete("b").await.unwrap();
    store.delete("b").await.unwrap();
    assert_eq!(keys(&store).await, Vec::<String>::new());
}

#[cfg(unix)]
#[tokio::test]
async fn files_are_private_to_their_owner_and_leave_no_temporaries() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    for n in 0..3 {
        store
            .save_history("s", &[Message::user(format!("{n}"))])
            .await
            .unwrap();
    }
    let mode = std::fs::metadata(dir.file("s"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
    let names: Vec<_> = std::fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["s.json"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn title_and_task_writes_racing_keep_the_messages() {
    let dir = TempDir::new();
    let store = Arc::new(FileSessions::new(&dir.0));
    store
        .save_history("s", &[Message::user("hi")])
        .await
        .unwrap();
    let mut writes = tokio::task::JoinSet::new();
    for n in 0..16 {
        let store = Arc::clone(&store);
        writes.spawn(async move {
            if n % 2 == 0 {
                let task = AsyncTask::running(format!("t{n}"), "w");
                let mut tasks = store.async_tasks("s").await.unwrap();
                tasks.insert(format!("t{n}"), task);
                store.save_async_tasks("s", &tasks).await.unwrap();
            } else {
                store
                    .set_title("s", Some(&format!("title {n}")))
                    .await
                    .unwrap();
            }
        });
    }
    while let Some(done) = writes.join_next().await {
        done.unwrap();
    }
    // Titles and tasks rewrite the file around the messages: every write
    // kept them.
    assert_eq!(store.history("s").await.unwrap(), [Message::user("hi")]);
    assert!(
        dir.json("s")["title"]
            .as_str()
            .unwrap()
            .starts_with("title ")
    );
}

#[tokio::test]
async fn profiles_live_in_go_s_behavior_field() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    store
        .save_history("s", &[Message::user("a")])
        .await
        .unwrap();
    let before = dir.json("s")["updated_at"].clone();
    store
        .save_profile("s", &BehaviorProfile::new("terse", 1))
        .await
        .unwrap();
    let file = dir.json("s");
    assert_eq!(file["behavior"], "terse");
    assert_eq!(file["behavior_covered"], 1);
    assert_eq!(file["updated_at"], before, "a profile is not activity");

    store.fork("s", 1, "f").await.unwrap();
    let forked = FileSessions::new(&dir.0).profile("f").await.unwrap();
    assert_eq!(forked, Some(BehaviorProfile::new("terse", 1)));

    store
        .save_profile("s", &BehaviorProfile::new("", 3))
        .await
        .unwrap();
    let file = dir.json("s");
    assert!(
        file.get("behavior").is_none() && file.get("behavior_covered").is_none(),
        "{file}"
    );
}

#[tokio::test]
async fn a_go_behavior_reads_as_a_profile_that_has_read_nothing() {
    let dir = TempDir::new();
    std::fs::create_dir_all(&dir.0).unwrap();
    let go = r#"{"session": {"key": "s", "messages": []}, "behavior": "Likes Go.", "updated_at": "2026-01-01T00:00:00Z"}"#;
    std::fs::write(dir.file("s"), go).unwrap();
    let profile = FileSessions::new(&dir.0).profile("s").await.unwrap();
    assert_eq!(profile, Some(BehaviorProfile::new("Likes Go.", 0)));
}

#[tokio::test]
async fn a_profile_for_a_deleted_session_writes_no_file() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
    store
        .save_history("s", &[Message::user("a")])
        .await
        .unwrap();
    store.delete("s").await.unwrap();
    store
        .save_profile("s", &BehaviorProfile::new("p", 1))
        .await
        .unwrap();
    assert!(!dir.file("s").exists());
    // A title-only file has no history either.
    store.set_title("t", Some("x")).await.unwrap();
    store
        .save_profile("t", &BehaviorProfile::new("p", 1))
        .await
        .unwrap();
    assert!(dir.json("t").get("behavior").is_none());
}

#[tokio::test]
async fn a_fork_s_profile_has_read_no_more_than_the_fork_keeps() {
    let dir = TempDir::new();
    let store = FileSessions::new(&dir.0);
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
