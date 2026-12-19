//! Phase 6 gate: session stores against Go's `pkg/history`. The safe
//! boundary a fork cuts at, what a fork copies, listing, titles and soft
//! deletion over the in-memory and file stores, the files Go's file store
//! writes (read here, and written the same way), and the prompt version
//! stamp.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde_json::{Value, json};
use suada_conformance::{Fixture, fixtures_root, load_dir, normalize};
use suada_core::{AsyncTask, Message, SessionManager, TaskStatus, safe_prefix_len};
use suada_history::{FileSessions, InMemorySessions, SessionCatalog, SessionOrder, SessionQuery};

fn fixture(kind: &str) -> Fixture {
    load_dir(&fixtures_root().join("history"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap_or_else(|| panic!("no {kind} fixture; run the Go harness"))
}

fn decode<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_str(&value.to_string()).unwrap()
}

/// `value` with Go's encoding quirks normalized, for comparing.
fn norm(mut value: Value) -> Value {
    normalize(&mut value);
    value
}

fn messages_json(messages: &[Message]) -> Value {
    norm(serde_json::to_value(messages).unwrap())
}

/// A directory removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "suada-history-{name}-{}-{:x}",
            std::process::id(),
            fastrand::u64(..)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn safe_prefix_matches_go_at_every_cut() {
    let f = fixture("history.fork");
    let tables = f.payload["safe_truncate"].as_array().unwrap();
    assert!(tables.len() >= 9, "{} shapes", tables.len());
    for table in tables {
        // Go writes the empty shape's nil slice as null.
        let messages: Vec<Message> = match &table["messages"] {
            Value::Null => Vec::new(),
            messages => decode(messages),
        };
        for cut in table["cuts"].as_array().unwrap() {
            let at = usize::try_from(cut["at"].as_u64().unwrap()).unwrap();
            let want = cut["end"].as_u64().unwrap();
            let got = safe_prefix_len(&messages, at) as u64;
            assert_eq!(got, want, "{} at {at}", table["name"]);
        }
    }
}

/// Forks the fixture's source at each recorded cut and compares what the
/// branch reads, its tasks and its title with Go's.
async fn check_forks<S: SessionCatalog>(store: &S, payload: &Value, name: &str) {
    let source: Vec<Message> = decode(&payload["source"]);
    store.save_history("s", &source).await.unwrap();
    let task = AsyncTask::running("t1", "worker");
    store
        .save_async_tasks("s", &BTreeMap::from([("t1".to_owned(), task)]))
        .await
        .unwrap();
    store.set_title("s", Some("Trip")).await.unwrap();
    let forks = payload["forks"].as_array().unwrap();
    assert_eq!(forks.len(), 6);
    for (i, case) in forks.iter().enumerate() {
        let at = usize::try_from(case["at"].as_u64().unwrap()).unwrap();
        let to = format!("s-fork-{i}");
        store.fork("s", at, &to).await.unwrap();
        let read = store.history(&to).await.unwrap();
        assert_eq!(
            messages_json(&read),
            norm(case["history"].clone()),
            "{name}: fork at {at}"
        );
        let tasks = serde_json::to_value(store.async_tasks(&to).await.unwrap()).unwrap();
        assert_eq!(
            tasks, case["async_tasks"],
            "{name}: tasks stay with the source"
        );
        let listed = store.query(&to, &SessionQuery::default()).await.unwrap();
        assert_eq!(listed.len(), 1, "{name}");
        let title = listed[0].title.as_deref().unwrap_or_default();
        assert_eq!(
            title, case["title"],
            "{name}: the title stays with the source"
        );
    }
    assert!(payload["missing_source_errors"].as_bool().unwrap());
    let missing = store.fork("missing", 1, "m-fork").await.unwrap_err();
    assert!(
        matches!(missing, suada_core::SessionError::NotFound { ref key, .. } if key == "missing"),
        "{name}: {missing}"
    );
}

#[tokio::test]
async fn forks_copy_what_go_copies() {
    let f = fixture("history.fork");
    let prompt = f.payload["system_prompt"].as_str().unwrap();
    check_forks(
        &InMemorySessions::new().with_system_prompt(prompt),
        &f.payload,
        "memory",
    )
    .await;
    let dir = TempDir::new("fork");
    check_forks(
        &FileSessions::new(&dir.0).with_system_prompt(prompt),
        &f.payload,
        "file",
    )
    .await;
}

/// Go's `SessionQueryOpts`, as the harness encodes it (no JSON tags).
fn query_of(opts: &Value) -> SessionQuery {
    let limit = opts["Limit"].as_u64().unwrap();
    SessionQuery {
        limit: (limit > 0).then(|| usize::try_from(limit).unwrap()),
        offset: usize::try_from(opts["Offset"].as_u64().unwrap()).unwrap(),
        order: match opts["OrderBy"].as_str().unwrap() {
            "" | "updated_at_desc" => SessionOrder::Recent,
            "updated_at_asc" => SessionOrder::Oldest,
            "key_asc" => SessionOrder::Key,
            other => panic!("order {other}"),
        },
        include_deleted: opts["IncludeDeleted"].as_bool().unwrap(),
    }
}

/// Replays the catalog steps Go recorded on `store`, checking every query
/// and every history read against Go's.
async fn replay_catalog<S: SessionCatalog>(store: &S, steps: &[Value], name: &str) {
    for (i, step) in steps.iter().enumerate() {
        let key = step["key"].as_str().unwrap_or_default();
        let at = format!("{name} step {i} ({})", step["op"]);
        match step["op"].as_str().unwrap() {
            "save" => {
                let count = step["count"].as_u64().unwrap();
                let mut messages = vec![Message::system("old")];
                messages.extend((1..count).map(|n| Message::user(format!("{key} #{n}"))));
                store.save_history(key, &messages).await.unwrap();
            }
            "set_title" => store.set_title(key, step["title"].as_str()).await.unwrap(),
            "soft_delete" => store.soft_delete(key).await.unwrap(),
            "restore" => store.restore(key).await.unwrap(),
            "delete" => store.delete(key).await.unwrap(),
            "save_async_tasks" => {
                let mut task = AsyncTask::running("t1", "worker");
                task.status = TaskStatus::Success;
                task.result = "ok".into();
                let tasks = BTreeMap::from([("t1".to_owned(), task)]);
                store.save_async_tasks(key, &tasks).await.unwrap();
            }
            "purge_deleted_before_now" => {
                let before = SystemTime::now() + Duration::from_secs(1);
                let purged = store.purge_deleted_before(before).await.unwrap();
                assert_eq!(purged as u64, step["count"].as_u64().unwrap(), "{at}");
            }
            "query" => {
                let prefix = step["prefix"].as_str().unwrap_or_default();
                let listed = store.query(prefix, &query_of(&step["opts"])).await.unwrap();
                let got: Vec<Value> = listed
                    .iter()
                    .map(|m| {
                        let mut row = json!({"key": m.key, "message_count": m.message_count});
                        if let Some(title) = &m.title {
                            row["title"] = json!(title);
                        }
                        if m.deleted_at.is_some() {
                            row["deleted"] = json!(true);
                        }
                        row
                    })
                    .collect();
                let want = step["result"].as_array().cloned().unwrap_or_default();
                assert_eq!(got, want, "{at}");
            }
            other => panic!("{at}: unknown op {other}"),
        }
        if let Some(want) = step.get("history") {
            let read = store.history(key).await.unwrap();
            assert_eq!(messages_json(&read), norm(want.clone()), "{at}: history");
        }
    }
}

#[tokio::test]
async fn catalog_steps_match_go_in_memory() {
    let f = fixture("history.catalog");
    let prompt = f.payload["system_prompt"].as_str().unwrap();
    let steps = f.payload["inmem"].as_array().unwrap();
    assert!(steps.len() >= 26, "{} steps", steps.len());
    replay_catalog(
        &InMemorySessions::new().with_system_prompt(prompt),
        steps,
        "memory",
    )
    .await;
}

#[tokio::test]
async fn catalog_steps_match_go_on_files_and_write_go_s_files() {
    let f = fixture("history.catalog");
    let prompt = f.payload["system_prompt"].as_str().unwrap();
    let dir = TempDir::new("catalog");
    let store = FileSessions::new(&dir.0).with_system_prompt(prompt);
    replay_catalog(&store, f.payload["file"].as_array().unwrap(), "file").await;
    assert_eq!(session_files(&dir.0), norm(f.payload["files"].clone()));
}

/// Every session file in `dir` by name, each timestamp replaced by
/// 2026-01-01T00:00:<rank>Z as the harness does, so files written at
/// other times compare.
fn session_files(dir: &Path) -> Value {
    let mut files = BTreeMap::new();
    let mut stamps = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(
            path.extension().is_some_and(|e| e == "json"),
            "stray file {name}"
        );
        let value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        for field in ["updated_at", "deleted_at"] {
            if let Some(stamp) = value[field].as_str() {
                stamps.push(parse_time(stamp));
            }
        }
        files.insert(name, value);
    }
    // As the harness ranks: sorted with repeats, a repeated time taking
    // the last of its places.
    stamps.sort_unstable();
    let rank: BTreeMap<SystemTime, usize> = stamps.into_iter().zip(0..).collect();
    for value in files.values_mut() {
        for field in ["updated_at", "deleted_at"] {
            if let Some(stamp) = value[field].as_str() {
                let n = rank[&parse_time(stamp)];
                value[field] = json!(format!("2026-01-01T00:00:{n:02}Z"));
            }
        }
    }
    norm(serde_json::to_value(files).unwrap())
}

fn parse_time(stamp: &str) -> SystemTime {
    #[derive(serde::Deserialize)]
    struct At(#[serde(with = "suada_core::rfc3339")] Option<SystemTime>);
    serde_json::from_value::<At>(json!(stamp))
        .unwrap()
        .0
        .unwrap()
}

#[tokio::test]
async fn files_go_wrote_read_back_alike() {
    let f = fixture("history.file_formats");
    let prompt = f.payload["system_prompt"].as_str().unwrap();
    let dir = TempDir::new("formats");
    for (name, content) in f.payload["files"].as_object().unwrap() {
        std::fs::write(dir.0.join(name), content.to_string()).unwrap();
    }
    let store = FileSessions::new(&dir.0).with_system_prompt(prompt);
    let reads = f.payload["reads"].as_object().unwrap();
    assert_eq!(reads.len(), 2);
    for (key, want) in reads {
        let read = store.history(key).await.unwrap();
        assert_eq!(messages_json(&read), norm(want.clone()), "{key}");
    }
    // A save keeps what Go wrote around the messages.
    let full = store.history("full").await.unwrap();
    store.save_history("full", &full[1..]).await.unwrap();
    let rewritten: Value =
        serde_json::from_slice(&std::fs::read(dir.0.join("full.json")).unwrap()).unwrap();
    assert_eq!(rewritten["session"]["key"], "full");
    assert_eq!(
        rewritten["session"]["messages"].as_array().unwrap().len(),
        5
    );
}

async fn check_prompt_version<S: SessionManager>(store: &S, p: &Value, name: &str) {
    let reads = p["reads"].as_object().unwrap();
    assert_eq!(reads.len(), 3);
    for (key, case) in reads {
        if let Some(stored) = case["stored"].as_array() {
            let stored: Vec<Message> = decode(&Value::Array(stored.clone()));
            store.save_history(key, &stored).await.unwrap();
        }
        let read = store.history(key).await.unwrap();
        assert_eq!(
            messages_json(&read),
            norm(case["read"].clone()),
            "{name}: {key}"
        );
    }
}

#[tokio::test]
async fn prompt_version_stamps_as_go_does() {
    let f = fixture("history.prompt_version");
    let p = &f.payload;
    let (prompt, version) = (
        p["system_prompt"].as_str().unwrap(),
        p["version"].as_str().unwrap(),
    );
    let memory = InMemorySessions::new()
        .with_system_prompt(prompt)
        .with_prompt_version(version);
    check_prompt_version(&memory, p, "memory").await;
    let dir = TempDir::new("version");
    let file = FileSessions::new(&dir.0)
        .with_system_prompt(prompt)
        .with_prompt_version(version);
    check_prompt_version(&file, p, "file").await;
}

/// The files Go's catalog run left behind (titles, a restored tombstone,
/// times), listed by the Rust store as Go listed them at the end, and
/// kept whole when a write changes only the tasks.
#[tokio::test]
async fn catalog_files_go_wrote_list_and_survive_a_write() {
    let f = fixture("history.catalog");
    let dir = TempDir::new("go-catalog");
    let files = f.payload["files"].as_object().unwrap();
    for (name, content) in files {
        std::fs::write(dir.0.join(name), content.to_string()).unwrap();
    }
    let store = FileSessions::new(&dir.0);
    let steps = f.payload["file"].as_array().unwrap();
    let last = steps.iter().rev().find(|s| s["op"] == "query").unwrap();
    let listed = store.query("", &query_of(&last["opts"])).await.unwrap();
    let got: Vec<(&str, usize, Option<&str>)> = listed
        .iter()
        .map(|m| (m.key.as_str(), m.message_count, m.title.as_deref()))
        .collect();
    let want: Vec<(&str, usize, Option<&str>)> = last["result"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let count = usize::try_from(r["message_count"].as_u64().unwrap()).unwrap();
            (r["key"].as_str().unwrap(), count, r["title"].as_str())
        })
        .collect();
    assert_eq!(got, want);

    let task = AsyncTask::running("t9", "worker");
    for (name, before) in files {
        let key = name.strip_suffix(".json").unwrap();
        store
            .save_async_tasks(key, &BTreeMap::from([("t9".to_owned(), task.clone())]))
            .await
            .unwrap();
        let after: Value =
            serde_json::from_slice(&std::fs::read(dir.0.join(name)).unwrap()).unwrap();
        for field in ["title", "updated_at", "deleted_at", "behavior"] {
            assert_eq!(after.get(field), before.get(field), "{name}: {field}");
        }
        assert_eq!(
            norm(after["session"]["messages"].clone()),
            norm(before["session"]["messages"].clone()),
            "{name}"
        );
    }
}
