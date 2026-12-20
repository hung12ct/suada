//! Every store answers as `InMemorySessions` does: the same random
//! operations on both, and the same reads after each.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::pin;
use std::task::Poll;
use std::time::{Duration, SystemTime};

use fastrand::Rng;
use suada_core::{AsyncTask, BehaviorProfile, Message, SessionError, TaskStatus, ToolCall};
use suada_history::{InMemorySessions, SessionCatalog, SessionMeta, SessionOrder, SessionQuery};

/// Keys that a wrong comparison confuses: case, accents, the wildcards and
/// escapes of `LIKE`, and one key the prefix of another.
const KEYS: [&str; 9] = [
    "bob:1", "Bob:1", "bob:10", "b_b:1", "b%b:1", "b!b\\:1", "bób:1", "猫:1", "bob",
];
const PREFIXES: [&str; 8] = ["", "bob", "Bob", "b_", "b%", "b!b\\", "bó", "nobody"];

/// Runs `steps` random operations on `store`, empty, and on `model`, an
/// in-memory store with the same prompt. A failure prints `seed`, which
/// repeats it.
pub(crate) async fn agrees_with_the_in_memory_store(
    store: &dyn SessionCatalog,
    model: &InMemorySessions,
    seed: u64,
    steps: usize,
) {
    let mut rng = Rng::with_seed(seed);
    for step in 0..steps {
        let key = KEYS[rng.usize(..KEYS.len())];
        let op = apply(&mut rng, key, store, model).await;
        let at = format!("seed {seed}, step {step}: {op}");
        compare(&mut rng, store, model, &at).await;
    }
}

/// Runs `work`, dropping it at its `polls`th wait; whether it ended first.
/// Counting waits reaches every point of it, at any speed.
pub(crate) async fn ends_within<F: Future>(work: F, polls: usize) -> bool {
    let mut work = pin!(work);
    let mut waits = 0;
    std::future::poll_fn(|cx| {
        if work.as_mut().poll(cx).is_ready() {
            return Poll::Ready(true);
        }
        waits += 1;
        if waits >= polls {
            return Poll::Ready(false);
        }
        Poll::Pending
    })
    .await
}

/// Waits until `ready` answers true, for 20 seconds at most.
pub(crate) async fn until<F: Future<Output = bool>>(mut ready: impl FnMut() -> F) -> bool {
    for _ in 0..2000 {
        if ready().await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// One operation on both stores; what it was.
async fn apply(
    rng: &mut Rng,
    key: &str,
    store: &dyn SessionCatalog,
    model: &dyn SessionCatalog,
) -> String {
    match rng.u8(..15) {
        0..=2 => {
            // A turn more, mostly.
            let mut history = model.history(key).await.unwrap();
            for _ in 0..rng.usize(1..4) {
                history.push(message(rng));
            }
            if rng.bool() {
                // A tool turn, which a fork must not cut in two.
                let id = format!("call-{}", history.len());
                let call = ToolCall::new(&id, "look", r#"{"at": "it"}"#);
                history.push(Message::assistant_tool_calls(text(rng), vec![call]));
                history.push(Message::tool_result(&id, text(rng)));
            }
            save(store, model, key, &history).await;
            format!("append to {key}")
        }
        3 => {
            // An edit, a cut, or both.
            let mut history = model.history(key).await.unwrap();
            history.truncate(rng.usize(..=history.len()));
            if !history.is_empty() {
                let at = rng.usize(..history.len());
                history[at] = message(rng);
            }
            save(store, model, key, &history).await;
            format!("rewrite {key} to {}", history.len())
        }
        4 | 5 => {
            let profile = BehaviorProfile::new(text(rng), rng.usize(..9));
            store.save_profile(key, &profile).await.unwrap();
            model.save_profile(key, &profile).await.unwrap();
            format!("profile {key}: {profile:?}")
        }
        6 => {
            let id = text(rng);
            let tasks = BTreeMap::from([(id.clone(), AsyncTask::running(id, text(rng)))]);
            store.save_async_tasks(key, &tasks).await.unwrap();
            model.save_async_tasks(key, &tasks).await.unwrap();
            format!("tasks of {key}")
        }
        13 => {
            // One that is there, mostly: running, or finished before.
            let stored = model.async_tasks(key).await.unwrap().into_values().next();
            let mut task = stored.unwrap_or_else(|| AsyncTask::running("gone", "w"));
            task.status = TaskStatus::Success;
            task.result = text(rng);
            let ours = store.finish_async_task(key, &task).await.unwrap();
            let theirs = model.finish_async_task(key, &task).await.unwrap();
            assert_eq!(ours, theirs, "finish {task:?} of {key}");
            format!("finish a task of {key}: {ours}")
        }
        7 => {
            let title = rng.bool().then(|| text(rng));
            store.set_title(key, title.as_deref()).await.unwrap();
            model.set_title(key, title.as_deref()).await.unwrap();
            format!("title {key}: {title:?}")
        }
        8 | 9 => {
            store.soft_delete(key).await.unwrap();
            model.soft_delete(key).await.unwrap();
            format!("soft-delete {key}")
        }
        10 => {
            store.restore(key).await.unwrap();
            model.restore(key).await.unwrap();
            format!("restore {key}")
        }
        11 => {
            store.delete(key).await.unwrap();
            model.delete(key).await.unwrap();
            format!("delete {key}")
        }
        12 => {
            let to = KEYS[rng.usize(..KEYS.len())];
            let at = rng.usize(..9);
            let (ours, theirs) = (store.fork(key, at, to).await, model.fork(key, at, to).await);
            match (&ours, &theirs) {
                (Ok(()), Ok(()))
                | (Err(SessionError::NotFound { .. }), Err(SessionError::NotFound { .. })) => {}
                _ => panic!("fork {key} at {at} to {to}: {ours:?}, in memory {theirs:?}"),
            }
            format!("fork {key} at {at} to {to}")
        }
        _ => {
            let hour = Duration::from_secs(3600);
            let before = if rng.bool() {
                SystemTime::now() + hour
            } else {
                SystemTime::now() - hour
            };
            assert_eq!(
                store.purge_deleted_before(before).await.unwrap(),
                model.purge_deleted_before(before).await.unwrap(),
                "purged before {before:?}"
            );
            "purge".to_owned()
        }
    }
}

async fn save(
    store: &dyn SessionCatalog,
    model: &dyn SessionCatalog,
    key: &str,
    history: &[Message],
) {
    store.save_history(key, history).await.unwrap();
    model.save_history(key, history).await.unwrap();
}

async fn compare(rng: &mut Rng, store: &dyn SessionCatalog, model: &dyn SessionCatalog, at: &str) {
    for key in KEYS {
        assert_eq!(
            store.history(key).await.unwrap(),
            model.history(key).await.unwrap(),
            "history of {key} after {at}"
        );
        assert_eq!(
            store.profile(key).await.unwrap(),
            model.profile(key).await.unwrap(),
            "profile of {key} after {at}"
        );
        assert_eq!(
            store.async_tasks(key).await.unwrap(),
            model.async_tasks(key).await.unwrap(),
            "tasks of {key} after {at}"
        );
    }
    let prefix = PREFIXES[rng.usize(..PREFIXES.len())];
    let query = SessionQuery {
        limit: rng.bool().then(|| rng.usize(..5)),
        offset: rng.usize(..3),
        order: [
            SessionOrder::Recent,
            SessionOrder::Oldest,
            SessionOrder::Key,
        ][rng.usize(..3)],
        include_deleted: rng.bool(),
    };
    for (prefix, query) in [("", SessionQuery::default()), (prefix, query)] {
        assert_eq!(
            listed(store, prefix, &query).await,
            listed(model, prefix, &query).await,
            "{prefix:?} {query:?} after {at}"
        );
    }
}

/// A listing without its times, which the stores' clocks tell apart.
async fn listed(
    store: &dyn SessionCatalog,
    prefix: &str,
    query: &SessionQuery,
) -> Vec<(SessionMeta, bool, bool)> {
    let metas = store.query(prefix, query).await.unwrap();
    metas
        .into_iter()
        .map(|mut meta| {
            let updated = meta.updated_at.take().is_some();
            let deleted = meta.deleted_at.take().is_some();
            (meta, updated, deleted)
        })
        .collect()
}

fn message(rng: &mut Rng) -> Message {
    match rng.u8(..4) {
        0 => Message::system(text(rng)),
        1 => Message::assistant(text(rng)),
        _ => Message::user(text(rng)),
    }
}

/// Text a column or an encoding may spoil, sometimes empty.
fn text(rng: &mut Rng) -> String {
    const TEXTS: [&str; 6] = [
        "",
        "it's \"quoted\"",
        "back\\slash",
        "🦀 crab",
        "$1 ? %s",
        "two\nlines",
    ];
    let base = TEXTS[rng.usize(..TEXTS.len())];
    if base.is_empty() {
        return String::new();
    }
    format!("{base} {}", rng.u8(..4))
}
