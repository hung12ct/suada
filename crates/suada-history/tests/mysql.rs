//! `MySqlSessions` against a live MySQL 8: the departures from Go and the
//! guarantees the fixtures do not show (atomic saves, shared stores, rows
//! written only when changed).
//!
//! Needs `SUADA_MYSQL_URL` (for example
//! `mysql://root@127.0.0.1:3306/suada_test`); each test makes and drops
//! its own tables. Without it the tests pass with a notice, except in CI.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(
    clippy::unwrap_used,
    clippy::print_stderr,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime};

use sqlx::mysql::MySqlPool;
use sqlx::{AssertSqlSafe, Row as _};
use suada_core::{
    AsyncTask, BehaviorProfile, InvalidKeyReason, Message, SessionError, SessionManager,
};
use suada_history::{
    InMemorySessions, MySqlSessions, SessionCatalog, SessionOrder, SessionQuery, TableName,
};

/// A database and two fresh tables, dropped with it (a failed test's too).
struct Db {
    url: String,
    pool: MySqlPool,
    sessions: String,
    messages: String,
    /// The stores made keep a row per message.
    rows: bool,
}

impl Db {
    async fn open() -> Option<Self> {
        let Ok(url) = std::env::var("SUADA_MYSQL_URL") else {
            assert!(
                std::env::var_os("CI").is_none(),
                "CI must set SUADA_MYSQL_URL"
            );
            eprintln!("skipped: set SUADA_MYSQL_URL to a MySQL 8 database to run");
            return None;
        };
        // The process ID keeps parallel test processes apart: fastrand
        // seeds from the clock and thread ID, which they can share.
        let id = format!("{:x}_{:08x}", std::process::id(), fastrand::u32(..));
        Some(Self {
            pool: MySqlPool::connect(&url).await.unwrap(),
            url,
            sessions: format!("hist_s_{id}"),
            messages: format!("hist_m_{id}"),
            rows: false,
        })
    }

    /// A migrated store; `rows` keeps a row per message.
    async fn store(&mut self, rows: bool) -> MySqlSessions {
        self.rows = rows;
        let mut store = MySqlSessions::new(self.pool.clone())
            .with_table(TableName::new(&self.sessions).unwrap());
        if rows {
            store = store.with_message_table(TableName::new(&self.messages).unwrap());
        }
        store.migrate().await.unwrap();
        store
    }

    async fn exec(&self, sql: String) {
        sqlx::raw_sql(AssertSqlSafe(sql))
            .execute(&self.pool)
            .await
            .unwrap();
    }

    async fn message_rows(&self, key: &str) -> Vec<(u32, String)> {
        let sql = format!(
            "SELECT idx, CAST(payload AS CHAR) FROM {} WHERE session_key = ? ORDER BY idx",
            self.messages
        );
        sqlx::query(AssertSqlSafe(sql))
            .bind(key)
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .iter()
            .map(|r| (r.get(0), r.get(1)))
            .collect()
    }
}

impl Drop for Db {
    fn drop(&mut self) {
        drop_tables(&self.url, [&self.sessions, &self.messages]);
    }
}

/// Drops `tables` on a thread of its own, so it works from `Drop` in an
/// async test and while a failed test unwinds.
fn drop_tables(url: &str, tables: [&String; 2]) {
    let url = url.to_owned();
    // A failed test may leave a transaction open on a connection no one
    // drives any more: report the tables left behind, never wait for it.
    let sql = format!(
        "SET SESSION lock_wait_timeout = 5; DROP TABLE IF EXISTS {}, {}",
        tables[0], tables[1]
    );
    let done = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let pool = MySqlPool::connect(&url).await.unwrap();
            sqlx::raw_sql(AssertSqlSafe(sql))
                .execute(&pool)
                .await
                .unwrap();
        });
    })
    .join();
    if done.is_err() {
        eprintln!("could not drop {} and {}", tables[0], tables[1]);
    }
}

/// Runs each named `async fn(&Db, &MySqlSessions)` on a JSON-column store
/// and on a row-per-message store.
macro_rules! both_modes {
    ($($name:ident),* $(,)?) => {$(
        mod $name {
            use super::*;

            #[tokio::test]
            async fn json_column() {
                let Some(mut db) = Db::open().await else { return };
                let store = db.store(false).await;
                super::$name(&db, &store).await;
            }

            #[tokio::test]
            async fn message_rows() {
                let Some(mut db) = Db::open().await else { return };
                let store = db.store(true).await;
                super::$name(&db, &store).await;
            }
        }
    )*};
}

both_modes!(
    stores_share_what_they_write,
    a_stored_history_that_is_not_one_fails_to_read,
    a_title_before_the_first_save_is_listed_after_it,
    a_profile_needs_a_saved_session,
    keys_are_exact_and_prefixes_literal,
    titles_profiles_and_deletes_do_not_reorder,
    purge_takes_only_what_was_deleted_before,
    forks_replace_the_target_and_may_fork_into_themselves,
    a_key_longer_than_the_column_is_refused,
    concurrent_saves_leave_one_whole_history,
    a_dropped_save_leaves_the_old_or_the_new_history,
    a_profile_rewritten_by_go_has_read_nothing,
    agrees_with_the_in_memory_store,
    saves_racing_deletes_leave_no_rows_behind,
);

async fn agrees_with_the_in_memory_store(_: &Db, store: &MySqlSessions) {
    let store = store.clone().with_system_prompt("Be terse.");
    let model = InMemorySessions::new().with_system_prompt("Be terse.");
    common::agrees_with_the_in_memory_store(&store, &model, fastrand::u64(..), 200).await;
}

fn turn(n: usize) -> Vec<Message> {
    (0..n)
        .map(|i| {
            if i % 2 == 0 {
                Message::user(format!("question {i}"))
            } else {
                Message::assistant(format!("answer {i}"))
            }
        })
        .collect()
}

fn by_key() -> SessionQuery {
    SessionQuery {
        order: SessionOrder::Key,
        ..SessionQuery::default()
    }
}

async fn keys(store: &MySqlSessions, prefix: &str) -> Vec<String> {
    let listed = store.query(prefix, &by_key()).await.unwrap();
    listed.into_iter().map(|m| m.key).collect()
}

/// Go caches per process, so a second store misses the first's writes.
async fn stores_share_what_they_write(_: &Db, a: &MySqlSessions) {
    let b = a.clone().with_system_prompt("Only on b's reads.");
    let mut first = turn(2);
    first.insert(0, Message::system("stored"));
    a.save_history("k", &first).await.unwrap();
    let read = b.history("k").await.unwrap();
    assert_eq!(read[0], Message::system("Only on b's reads."));
    assert_eq!(read[1..], first[1..]);
    b.save_history("k", &turn(4)).await.unwrap();
    assert_eq!(a.history("k").await.unwrap(), turn(4));
}

/// Go reads it as the prompt alone, and its next save overwrites it. The
/// error names the session, not the content.
async fn a_stored_history_that_is_not_one_fails_to_read(db: &Db, store: &MySqlSessions) {
    store.save_history("bad", &turn(1)).await.unwrap();
    let corrupt = if db.rows {
        format!(
            "UPDATE {} SET payload = '[\"secret\"]' WHERE session_key = 'bad'",
            db.messages
        )
    } else {
        format!(
            "UPDATE {} SET messages = '{{\"x\": \"secret\"}}' WHERE session_key = 'bad'",
            db.sessions
        )
    };
    db.exec(corrupt).await;
    let err = store.history("bad").await.unwrap_err();
    assert!(matches!(err, SessionError::Storage { .. }), "{err:?}");
    let text = err_chain(&err);
    assert!(
        text.contains("\"bad\"") && !text.contains("secret"),
        "{text}"
    );
}

/// Go drops a title set before the first save.
async fn a_title_before_the_first_save_is_listed_after_it(_: &Db, store: &MySqlSessions) {
    store.set_title("t", Some("Named first")).await.unwrap();
    assert_eq!(keys(store, "").await, Vec::<String>::new());
    assert_eq!(store.history("t").await.unwrap(), []);
    store.save_history("t", &turn(1)).await.unwrap();
    let listed = store.query("", &SessionQuery::default()).await.unwrap();
    assert_eq!(listed[0].title.as_deref(), Some("Named first"));
    assert_eq!(listed[0].message_count, 1);
    store.set_title("t", Some("")).await.unwrap();
    let listed = store.query("", &SessionQuery::default()).await.unwrap();
    assert_eq!(listed[0].title, None, "an empty title clears it");
}

async fn a_profile_needs_a_saved_session(_: &Db, store: &MySqlSessions) {
    let profile = BehaviorProfile::new("likes cats", 2);
    store.save_profile("none", &profile).await.unwrap();
    assert_eq!(store.profile("none").await.unwrap(), None);
    store.set_title("titled", Some("x")).await.unwrap();
    store.save_profile("titled", &profile).await.unwrap();
    assert_eq!(
        store.profile("titled").await.unwrap(),
        None,
        "a title is no history"
    );
    store.save_history("s", &turn(2)).await.unwrap();
    store.save_profile("s", &profile).await.unwrap();
    assert_eq!(store.profile("s").await.unwrap(), Some(profile.clone()));
    store.delete("s").await.unwrap();
    store.save_profile("s", &profile).await.unwrap();
    assert_eq!(store.profile("s").await.unwrap(), None, "a delete is final");
    assert_eq!(store.history("s").await.unwrap(), []);
}

/// Go's tables ignore case and accents; tables this store makes compare
/// bytes, and a prefix's `_`, `%` and `!` match only themselves.
async fn keys_are_exact_and_prefixes_literal(_: &Db, store: &MySqlSessions) {
    for key in ["Bob", "bob", "bob ", "u_1", "ux1", "a%b", "a!b", "aXb"] {
        store
            .save_history(key, &[Message::user(key)])
            .await
            .unwrap();
    }
    assert_eq!(store.history("Bob").await.unwrap(), [Message::user("Bob")]);
    assert_eq!(
        store.history("bob ").await.unwrap(),
        [Message::user("bob ")]
    );
    assert_eq!(keys(store, "b").await, ["bob", "bob "]);
    assert_eq!(keys(store, "B").await, ["Bob"]);
    assert_eq!(keys(store, "u_").await, ["u_1"]);
    assert_eq!(keys(store, "a%").await, ["a%b"]);
    assert_eq!(keys(store, "a!").await, ["a!b"]);
    assert_eq!(
        keys(store, "").await,
        ["Bob", "a!b", "a%b", "aXb", "bob", "bob ", "u_1", "ux1"]
    );
}

async fn titles_profiles_and_deletes_do_not_reorder(_: &Db, store: &MySqlSessions) {
    for key in ["a", "b", "c"] {
        store.save_history(key, &turn(1)).await.unwrap();
    }
    let all = SessionQuery {
        include_deleted: true,
        ..SessionQuery::default()
    };
    let times = |metas: Vec<suada_history::SessionMeta>| {
        metas
            .into_iter()
            .map(|m| (m.key, m.updated_at))
            .collect::<Vec<_>>()
    };
    let before = times(store.query("", &all).await.unwrap());
    let order: Vec<&str> = before.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(order, ["c", "b", "a"]);
    store.set_title("a", Some("A")).await.unwrap();
    store
        .save_profile("a", &BehaviorProfile::new("p", 1))
        .await
        .unwrap();
    store.soft_delete("a").await.unwrap();
    store.restore("a").await.unwrap();
    store.save_async_tasks("a", &BTreeMap::new()).await.unwrap();
    assert_eq!(times(store.query("", &all).await.unwrap()), before);
    store.save_history("a", &turn(2)).await.unwrap();
    assert_eq!(keys(store, "").await.len(), 3);
    let recent = store.query("", &all).await.unwrap();
    assert_eq!(recent[0].key, "a", "a save is activity");
}

async fn purge_takes_only_what_was_deleted_before(db: &Db, store: &MySqlSessions) {
    store.save_history("old", &turn(3)).await.unwrap();
    store.save_history("live", &turn(1)).await.unwrap();
    store.soft_delete("old").await.unwrap();
    let past = SystemTime::now() - Duration::from_secs(3600);
    assert_eq!(store.purge_deleted_before(past).await.unwrap(), 0);
    let soon = SystemTime::now() + Duration::from_secs(5);
    assert_eq!(store.purge_deleted_before(soon).await.unwrap(), 1);
    assert_eq!(store.history("old").await.unwrap(), []);
    assert_eq!(store.history("live").await.unwrap(), turn(1));
    if db.rows {
        // Go's purge leaves the message rows behind.
        assert_eq!(db.message_rows("old").await, []);
    }
}

async fn forks_replace_the_target_and_may_fork_into_themselves(_: &Db, store: &MySqlSessions) {
    let not_found = |r: Result<(), SessionError>| matches!(r, Err(SessionError::NotFound { .. }));
    assert!(not_found(store.fork("missing", 1, "x").await));
    store.set_title("titled", Some("t")).await.unwrap();
    assert!(not_found(store.fork("titled", 1, "x").await));

    store.save_history("src", &turn(5)).await.unwrap();
    store
        .save_profile("src", &BehaviorProfile::new("p", 5))
        .await
        .unwrap();
    store.save_history("dst", &turn(1)).await.unwrap();
    store.set_title("dst", Some("old title")).await.unwrap();
    let tasks = BTreeMap::from([("t".to_owned(), AsyncTask::running("t", "w"))]);
    store.save_async_tasks("dst", &tasks).await.unwrap();
    store.soft_delete("dst").await.unwrap();
    store.fork("src", 3, "dst").await.unwrap();
    assert_eq!(store.history("dst").await.unwrap(), turn(3));
    assert_eq!(
        store.profile("dst").await.unwrap(),
        Some(BehaviorProfile::new("p", 3))
    );
    assert!(store.async_tasks("dst").await.unwrap().is_empty());
    let listed = store.query("dst", &SessionQuery::default()).await.unwrap();
    assert_eq!(listed.len(), 1, "the branch is not deleted");
    assert_eq!(listed[0].title, None);

    store.fork("src", 2, "src").await.unwrap();
    assert_eq!(store.history("src").await.unwrap(), turn(2));
}

async fn a_key_longer_than_the_column_is_refused(_: &Db, store: &MySqlSessions) {
    let long = "é".repeat(256);
    let err = store.save_history(&long, &turn(1)).await.unwrap_err();
    assert!(
        matches!(
            err,
            SessionError::InvalidKey {
                reason: InvalidKeyReason::TooLong { max_chars: 255 },
                ..
            }
        ),
        "{err:?}"
    );
    let fits = "é".repeat(255);
    store.save_history(&fits, &turn(1)).await.unwrap();
    assert_eq!(store.history(&fits).await.unwrap(), turn(1));
}

async fn concurrent_saves_leave_one_whole_history(_: &Db, store: &MySqlSessions) {
    let histories: Vec<Vec<Message>> = (1..=12)
        .map(|n| {
            (0..n)
                .map(|i| Message::user(format!("writer {n} message {i}")))
                .collect()
        })
        .collect();
    let mut tasks = tokio::task::JoinSet::new();
    for history in histories.clone() {
        let store = store.clone();
        tasks.spawn(async move { store.save_history("race", &history).await });
    }
    while let Some(done) = tasks.join_next().await {
        done.unwrap().unwrap();
    }
    let stored = store.history("race").await.unwrap();
    assert!(histories.contains(&stored), "a mix: {stored:?}");
}

async fn a_dropped_save_leaves_the_old_or_the_new_history(_: &Db, store: &MySqlSessions) {
    let old = turn(40);
    store.save_history("cut", &old).await.unwrap();
    let mut new = turn(80);
    new[0] = Message::user("changed");
    let mut polls = 1;
    loop {
        let ended = common::ends_within(store.save_history("cut", &new), polls).await;
        let stored = store.history("cut").await.unwrap();
        assert!(stored == old || stored == new, "a mix at wait {polls}");
        if ended {
            assert_eq!(stored, new);
            break;
        }
        store.save_history("cut", &old).await.unwrap();
        polls += 1;
    }
    assert!(polls > 1, "never dropped");
}

fn err_chain(err: &dyn std::error::Error) -> String {
    let mut text = err.to_string();
    let mut source = err.source();
    while let Some(next) = source {
        text.push_str(": ");
        text.push_str(&next.to_string());
        source = next.source();
    }
    text
}

// Go rewrites only the last stored row and the new ones, so an edit to an
// earlier message is lost.
#[tokio::test]
async fn an_edit_to_an_earlier_message_is_saved() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("k", &turn(4)).await.unwrap();
    let mut edited = turn(6);
    edited[1] = Message::assistant("rewritten");
    store.save_history("k", &edited).await.unwrap();
    assert_eq!(store.history("k").await.unwrap(), edited);
}

#[tokio::test]
async fn a_save_writes_only_the_rows_that_changed() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("k", &turn(2)).await.unwrap();
    // Changed behind the store's back as if by the store, digest kept: a
    // row the store does not rewrite keeps this.
    let marker = r#"{"role": "user", "content": "untouched"}"#;
    db.exec(format!(
        "UPDATE {} SET payload = '{marker}', rewritten_at = NULL \
         WHERE session_key = 'k' AND idx = 0",
        db.messages
    ))
    .await;
    store.save_history("k", &turn(3)).await.unwrap();
    let rows = db.message_rows("k").await;
    assert_eq!(rows.len(), 3);
    assert!(rows[0].1.contains("untouched"), "row 0 was rewritten");

    let mut changed = turn(3);
    changed[0] = Message::user("new first");
    store.save_history("k", &changed).await.unwrap();
    assert_eq!(store.history("k").await.unwrap(), changed);
}

// Go's append-only Query counts the `[]` in the session row: always 0.
#[tokio::test]
async fn listings_count_message_rows() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("k", &turn(7)).await.unwrap();
    let listed = store.query("", &SessionQuery::default()).await.unwrap();
    assert_eq!(listed[0].message_count, 7);
}

#[tokio::test]
async fn migrations_run_concurrently_and_again() {
    let Some(db) = Db::open().await else { return };
    let store = MySqlSessions::new(db.pool.clone())
        .with_table(TableName::new(&db.sessions).unwrap())
        .with_message_table(TableName::new(&db.messages).unwrap());
    let runs = (0..4).map(|_| store.migrate());
    for done in futures_util::future::join_all(runs).await {
        done.unwrap();
    }
    store.migrate().await.unwrap();
    store.save_history("k", &turn(1)).await.unwrap();
}

// Go rewrites payloads without knowing the digests: the store must not
// take its stale digest for the row.
#[tokio::test]
async fn a_message_rewritten_by_go_is_saved_again() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("k", &turn(2)).await.unwrap();
    db.exec(format!(
        "INSERT INTO {} (session_key, idx, payload) VALUES ('k', 1, '{}') \
         ON DUPLICATE KEY UPDATE payload = VALUES(payload)",
        db.messages, r#"{"role": "assistant", "content": "by go"}"#
    ))
    .await;
    store.save_history("k", &turn(3)).await.unwrap();
    assert_eq!(store.history("k").await.unwrap(), turn(3));
}

/// Go saves the profile it holds, its own summary or `''`: the count the
/// store kept is for another profile.
async fn a_profile_rewritten_by_go_has_read_nothing(db: &Db, store: &MySqlSessions) {
    store.save_history("k", &turn(4)).await.unwrap();
    let ours = BehaviorProfile::new("terse", 4);
    store.save_profile("k", &ours).await.unwrap();
    assert_eq!(store.profile("k").await.unwrap(), Some(ours));
    db.exec(format!(
        "UPDATE {} SET behavior = 'from go' WHERE session_key = 'k'",
        db.sessions
    ))
    .await;
    let theirs = BehaviorProfile::new("from go", 0);
    assert_eq!(store.profile("k").await.unwrap(), Some(theirs.clone()));
    store.fork("k", 4, "branch").await.unwrap();
    assert_eq!(store.profile("branch").await.unwrap(), Some(theirs));
}

// A store switched to message rows keeps the histories saved in the column.
#[tokio::test]
async fn a_history_in_the_column_moves_to_rows() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let column = db.store(false).await;
    column.save_history("k", &turn(3)).await.unwrap();
    let rows = db.store(true).await;
    assert_eq!(rows.history("k").await.unwrap(), turn(3));
    rows.fork("k", 2, "branch").await.unwrap();
    assert_eq!(rows.history("branch").await.unwrap(), turn(2));
    assert_eq!(db.message_rows("branch").await.len(), 2);
    rows.save_history("k", &turn(4)).await.unwrap();
    assert_eq!(db.message_rows("k").await.len(), 4);
    assert_eq!(rows.history("k").await.unwrap(), turn(4));
}

// Deleting one session's rows must not lock the gap where the session
// before it in key order appends (REPEATABLE READ's next-key locks do).
#[tokio::test]
async fn a_write_to_one_session_does_not_wait_on_another() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("a", &turn(2)).await.unwrap();
    store.save_history("b", &turn(3)).await.unwrap();
    // Holds b's last row, so deleting b stops part way, its locks held.
    let mut held = db.pool.begin().await.unwrap();
    sqlx::query(AssertSqlSafe(format!(
        "SELECT 1 FROM {} WHERE session_key = 'b' AND idx = 2 FOR UPDATE",
        db.messages
    )))
    .execute(&mut *held)
    .await
    .unwrap();
    let deleter = store.clone();
    let delete = tokio::spawn(async move { deleter.delete("b").await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let delete_waited = !delete.is_finished();
    let longer = turn(4);
    let save = tokio::time::timeout(Duration::from_secs(3), store.save_history("a", &longer)).await;
    // Released before any assertion: a test failing with the row held
    // would leave the tables locked against their drop.
    held.rollback().await.unwrap();
    delete.await.unwrap().unwrap();
    assert!(delete_waited, "the delete should wait on the held row");
    save.expect("a save of a waited on b's delete").unwrap();
    assert_eq!(store.history("a").await.unwrap(), turn(4));
    assert_eq!(keys(&store, "").await, ["a"]);
}

// A table Go made compares keys ignoring case: reads and writes share a
// session across case, listings match bytes.
#[tokio::test]
async fn listings_match_bytes_in_a_case_insensitive_table() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    db.exec(format!(
        "CREATE TABLE {} (session_key VARCHAR(255) NOT NULL PRIMARY KEY, \
         messages JSON NOT NULL, behavior TEXT, async_tasks JSON, \
         updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP) \
         DEFAULT CHARSET = utf8mb4 COLLATE utf8mb4_0900_ai_ci",
        db.sessions
    ))
    .await;
    let store = db.store(false).await;
    store.save_history("Bob:1", &turn(1)).await.unwrap();
    assert_eq!(store.history("bob:1").await.unwrap(), turn(1));
    assert_eq!(keys(&store, "Bob").await, ["Bob:1"]);
    assert_eq!(keys(&store, "bob").await, Vec::<String>::new());
}

// Reserved words are valid table names: every statement quotes them.
#[tokio::test]
async fn tables_may_be_named_by_reserved_words() {
    let Some(db) = Db::open().await else { return };
    // Fixed names: run once at a time, and dropped first and after.
    let (sessions, messages) = ("order".to_owned(), "rows".to_owned());
    let quoted = ["`order`".to_owned(), "`rows`".to_owned()];
    drop_tables(&db.url, [&quoted[0], &quoted[1]]);
    let store = MySqlSessions::new(db.pool.clone())
        .with_table(TableName::new(&sessions).unwrap())
        .with_message_table(TableName::new(&messages).unwrap());
    let run = async {
        store.migrate().await.unwrap();
        store.save_history("k", &turn(2)).await.unwrap();
        store
            .save_profile("k", &BehaviorProfile::new("p", 2))
            .await
            .unwrap();
        store.fork("k", 1, "f").await.unwrap();
        assert_eq!(store.history("f").await.unwrap(), turn(1));
        assert_eq!(keys(&store, "").await, ["f", "k"]);
        store.soft_delete("k").await.unwrap();
        let soon = SystemTime::now() + Duration::from_secs(5);
        assert_eq!(store.purge_deleted_before(soon).await.unwrap(), 1);
    };
    let outcome = futures_util::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(run)).await;
    drop_tables(&db.url, [&quoted[0], &quoted[1]]);
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

// The session row and the message rows are read by two statements: they
// must see one snapshot, or a source deleted in between forks as empty.
#[tokio::test]
async fn a_fork_reads_its_source_from_one_snapshot() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("from", &turn(4)).await.unwrap();
    // The fork reads the session row, then waits here for the messages.
    let mut held = db.pool.acquire().await.unwrap();
    let messages = &db.messages;
    let mut exec = async |sql: String| {
        sqlx::raw_sql(AssertSqlSafe(sql))
            .execute(&mut *held)
            .await
            .unwrap();
    };
    exec(format!("LOCK TABLES {messages} WRITE")).await;
    let forker = store.clone();
    let fork = tokio::spawn(async move { forker.fork("from", usize::MAX, "to").await });
    let fork_waited = common::until(async || {
        let waiting: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM information_schema.processlist \
             WHERE state = 'Waiting for table metadata lock' AND info LIKE CONCAT('%', ?, '%')",
        )
        .bind(messages)
        .fetch_one(&db.pool)
        .await
        .unwrap();
        waiting > 0
    })
    .await;
    exec(format!("DELETE FROM {messages} WHERE session_key = 'from'")).await;
    // Released before any assertion, so a failure can drop the tables.
    exec("UNLOCK TABLES".to_owned()).await;
    let outcome = fork.await.unwrap();
    assert!(fork_waited, "the fork should wait on the locked table");
    outcome.unwrap();
    assert_eq!(store.history("to").await.unwrap(), turn(4));
}

/// A delete that found no session row went on to the message rows with no
/// lock held: it deadlocked with a save made meanwhile.
async fn saves_racing_deletes_leave_no_rows_behind(_: &Db, store: &MySqlSessions) {
    let (four, two) = (turn(4), turn(2));
    let saving = async {
        for _ in 0..60 {
            store.save_history("k", &four).await.unwrap();
            store.save_history("k", &two).await.unwrap();
        }
    };
    let deleting = async || {
        for _ in 0..60 {
            store.delete("k").await.unwrap();
        }
    };
    futures_util::future::join3(saving, deleting(), deleting()).await;
    store.delete("k").await.unwrap();
    assert_eq!(store.history("k").await.unwrap(), []);
}

// Go's purge deletes the session row and leaves the messages.
#[tokio::test]
async fn a_delete_takes_messages_left_without_their_session() {
    let Some(mut db) = Db::open().await else {
        return;
    };
    let store = db.store(true).await;
    store.save_history("k", &turn(3)).await.unwrap();
    db.exec(format!("DELETE FROM {}", db.sessions)).await;
    store.delete("k").await.unwrap();
    assert_eq!(db.message_rows("k").await, []);
    let all = SessionQuery {
        include_deleted: true,
        ..SessionQuery::default()
    };
    assert_eq!(store.query("", &all).await.unwrap(), []);
}
