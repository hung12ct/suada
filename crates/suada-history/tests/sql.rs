//! `PostgresSessions` and `SqliteSessions` against live databases: they
//! answer as `InMemorySessions` does, and keep the guarantees one store in
//! one process cannot show (atomic saves, shared stores, snapshots).
//!
//! Postgres needs `SUADA_POSTGRES_URL` (for example
//! `postgres://postgres@127.0.0.1:5432/suada_test`); each test makes and
//! drops its own tables. Without it those tests pass with a notice, except
//! in CI. `SQLite` runs on a temporary file per test.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(
    clippy::unwrap_used,
    clippy::print_stderr,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::path::PathBuf;
use std::time::{Duration, SystemTime};

use sqlx::postgres::{PgConnectOptions, PgPool, PgPoolOptions, Postgres};
use sqlx::sqlite::{
    Sqlite, SqliteConnectOptions, SqliteJournalMode, SqlitePool, SqlitePoolOptions,
};
use sqlx::{AssertSqlSafe, Pool};
use suada_core::{BehaviorProfile, InvalidKeyReason, Message, SessionError, SessionManager as _};
use suada_history::{
    InMemorySessions, PostgresSessions, SessionCatalog as _, SessionOrder, SessionQuery,
    SqlBackend, SqlSessions, SqliteSessions, TableName,
};

/// A migrated store on fresh tables, gone when it is dropped.
struct Db<DB: TestBackend> {
    store: SqlSessions<DB>,
    sessions: String,
    messages: String,
    place: DB::Place,
}

trait TestBackend: SqlBackend {
    /// What names the database, and frees the tables when dropped.
    type Place;

    /// A place for tables of these names; `None` to skip the test.
    fn place(tables: [&str; 2]) -> Option<Self::Place>;
    async fn pool(place: &Self::Place) -> Pool<Self>;
    async fn exec(pool: &Pool<Self>, sql: String);
}

impl<DB: TestBackend> Db<DB> {
    async fn open() -> Option<Self> {
        // The process ID keeps parallel test processes apart: fastrand
        // seeds from the clock and thread ID, which they can share.
        let id = format!("{:x}_{:08x}", std::process::id(), fastrand::u32(..));
        let (sessions, messages) = (format!("hist_s_{id}"), format!("hist_m_{id}"));
        let place = DB::place([&sessions, &messages])?;
        let db = Self {
            store: store(DB::pool(&place).await, &sessions, &messages),
            sessions,
            messages,
            place,
        };
        db.store.migrate().await.unwrap();
        Some(db)
    }

    /// A store on the same tables, sharing no connection.
    async fn another(&self) -> SqlSessions<DB> {
        store(DB::pool(&self.place).await, &self.sessions, &self.messages)
    }

    async fn exec(&self, sql: String) {
        DB::exec(self.store.pool(), sql).await;
    }
}

fn store<DB: SqlBackend>(pool: Pool<DB>, sessions: &str, messages: &str) -> SqlSessions<DB> {
    SqlSessions::new(pool).with_tables(
        TableName::new(sessions).unwrap(),
        TableName::new(messages).unwrap(),
    )
}

struct PostgresPlace {
    url: String,
    tables: String,
}

impl Drop for PostgresPlace {
    /// On a thread of its own, so it works from `Drop` in an async test and
    /// while a failed test unwinds. A failed test may leave a transaction
    /// open that no one drives any more: report the tables, do not wait.
    fn drop(&mut self) {
        let url = std::mem::take(&mut self.url);
        let sql = format!(
            "SET lock_timeout = '5s'; DROP TABLE IF EXISTS {}",
            self.tables
        );
        let done = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let pool = PgPool::connect(&url).await.unwrap();
                Postgres::exec(&pool, sql).await;
            });
        })
        .join();
        if done.is_err() {
            eprintln!("could not drop {}", self.tables);
        }
    }
}

impl TestBackend for Postgres {
    type Place = PostgresPlace;

    fn place(tables: [&str; 2]) -> Option<PostgresPlace> {
        let Ok(url) = std::env::var("SUADA_POSTGRES_URL") else {
            assert!(
                std::env::var_os("CI").is_none(),
                "CI must set SUADA_POSTGRES_URL"
            );
            eprintln!("skipped: set SUADA_POSTGRES_URL to a Postgres database to run");
            return None;
        };
        let tables = tables.join(", ");
        Some(PostgresPlace { url, tables })
    }

    async fn pool(place: &PostgresPlace) -> PgPool {
        PgPoolOptions::new()
            .max_connections(5)
            .connect(&place.url)
            .await
            .unwrap()
    }

    async fn exec(pool: &PgPool, sql: String) {
        sqlx::raw_sql(AssertSqlSafe(sql))
            .execute(pool)
            .await
            .unwrap();
    }
}

struct SqlitePlace(PathBuf);

impl Drop for SqlitePlace {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm"] {
            let mut file = self.0.clone().into_os_string();
            file.push(suffix);
            let _ = std::fs::remove_file(file);
        }
    }
}

impl TestBackend for Sqlite {
    type Place = SqlitePlace;

    fn place(tables: [&str; 2]) -> Option<SqlitePlace> {
        Some(SqlitePlace(
            std::env::temp_dir().join(format!("{}.db", tables[0])),
        ))
    }

    async fn pool(place: &SqlitePlace) -> SqlitePool {
        let options = SqliteConnectOptions::new()
            .filename(&place.0)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .busy_timeout(Duration::from_secs(30));
        SqlitePoolOptions::new()
            .max_connections(5)
            .connect_with(options)
            .await
            .unwrap()
    }

    async fn exec(pool: &SqlitePool, sql: String) {
        sqlx::raw_sql(AssertSqlSafe(sql))
            .execute(pool)
            .await
            .unwrap();
    }
}

/// Runs each named `async fn(&Db<_>)` on both databases.
macro_rules! both {
    ($($name:ident),* $(,)?) => {$(
        mod $name {
            use super::*;

            #[tokio::test]
            async fn postgres() {
                let Some(db) = Db::<Postgres>::open().await else { return };
                super::$name(&db).await;
            }

            #[tokio::test]
            async fn sqlite() {
                let Some(db) = Db::<Sqlite>::open().await else { return };
                super::$name(&db).await;
            }
        }
    )*};
}

both!(
    agrees_with_the_in_memory_store,
    agrees_with_it_under_a_prompt,
    stores_share_what_they_write,
    a_save_writes_only_the_rows_that_changed,
    a_payload_without_a_digest_is_written_again,
    a_stored_message_that_is_not_one_fails_without_quoting_it,
    long_histories_are_written_in_batches_and_read_whole,
    concurrent_saves_leave_one_whole_history,
    saves_racing_deletes_leave_no_rows_behind,
    a_dropped_save_leaves_the_old_or_the_new_history,
    migrations_run_concurrently_and_again,
    purge_takes_any_time,
    purge_takes_more_than_one_batch,
    one_table_for_both_is_refused,
);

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

async fn agrees_with_the_in_memory_store<DB: TestBackend>(db: &Db<DB>) {
    let model = InMemorySessions::new();
    common::agrees_with_the_in_memory_store(&db.store, &model, fastrand::u64(..), 300).await;
}

async fn agrees_with_it_under_a_prompt<DB: TestBackend>(db: &Db<DB>) {
    let store = db.store.clone().with_system_prompt("Be terse.");
    let model = InMemorySessions::new().with_system_prompt("Be terse.");
    common::agrees_with_the_in_memory_store(&store, &model, fastrand::u64(..), 300).await;
}

async fn stores_share_what_they_write<DB: TestBackend>(db: &Db<DB>) {
    let other = db.another().await;
    db.store.save_history("k", &turn(2)).await.unwrap();
    assert_eq!(other.history("k").await.unwrap(), turn(2));
    other.save_history("k", &turn(5)).await.unwrap();
    assert_eq!(db.store.history("k").await.unwrap(), turn(5));
}

async fn a_save_writes_only_the_rows_that_changed<DB: TestBackend>(db: &Db<DB>) {
    db.store.save_history("k", &turn(2)).await.unwrap();
    // Changed behind the store's back, its digest kept: a row the store
    // does not write again keeps this.
    let marker = Message::user("untouched");
    db.exec(format!(
        "UPDATE {} SET payload = '{}' WHERE idx = 0",
        db.messages, r#"{"role": "user", "content": "untouched"}"#
    ))
    .await;
    db.store.save_history("k", &turn(3)).await.unwrap();
    let stored = db.store.history("k").await.unwrap();
    assert_eq!(stored[0], marker);
    assert_eq!(stored[1..], turn(3)[1..]);
}

async fn a_payload_without_a_digest_is_written_again<DB: TestBackend>(db: &Db<DB>) {
    db.store.save_history("k", &turn(2)).await.unwrap();
    db.exec(format!(
        "UPDATE {} SET payload = '{}', payload_digest = NULL WHERE idx = 0",
        db.messages, r#"{"role": "user", "content": "by hand"}"#
    ))
    .await;
    // Copied without one, so the branch is saved right too.
    db.store.fork("k", 9, "branch").await.unwrap();
    for key in ["k", "branch"] {
        db.store.save_history(key, &turn(2)).await.unwrap();
        assert_eq!(db.store.history(key).await.unwrap(), turn(2));
    }
}

async fn a_stored_message_that_is_not_one_fails_without_quoting_it<DB: TestBackend>(db: &Db<DB>) {
    db.store.save_history("bad", &turn(1)).await.unwrap();
    let secret = r#"{"role": 7, "content": "my card is 4111"}"#;
    db.exec(format!("UPDATE {} SET payload = '{secret}'", db.messages))
        .await;
    let err = db.store.history("bad").await.unwrap_err();
    assert!(matches!(err, SessionError::Storage { .. }), "{err:?}");
    let text = format!("{err:?}");
    assert!(text.contains("bad") && !text.contains("4111"), "{text}");
}

async fn long_histories_are_written_in_batches_and_read_whole<DB: TestBackend>(db: &Db<DB>) {
    // Over the rows one statement writes and the bytes decoded in place.
    let long = turn(2500);
    db.store.save_history("k", &long).await.unwrap();
    assert_eq!(db.store.history("k").await.unwrap(), long);
    db.store.fork("k", 1200, "branch").await.unwrap();
    assert_eq!(db.store.history("branch").await.unwrap(), turn(1200));
    db.store.save_history("k", &turn(1)).await.unwrap();
    assert_eq!(db.store.history("k").await.unwrap(), turn(1));
}

async fn concurrent_saves_leave_one_whole_history<DB: TestBackend>(db: &Db<DB>) {
    let other = db.another().await;
    let histories: Vec<Vec<Message>> = (1..=12)
        .map(|n| {
            let mut history = turn(n * 3);
            history[0] = Message::user(format!("writer {n}"));
            history
        })
        .collect();
    let saves = histories.iter().enumerate().map(|(i, history)| {
        let store = if i % 2 == 0 { &db.store } else { &other };
        store.save_history("race", history)
    });
    for saved in futures_util::future::join_all(saves).await {
        saved.unwrap();
    }
    let stored = db.store.history("race").await.unwrap();
    assert!(histories.contains(&stored), "a mix: {stored:?}");
}

async fn saves_racing_deletes_leave_no_rows_behind<DB: TestBackend>(db: &Db<DB>) {
    let other = db.another().await;
    let (four, two) = (turn(4), turn(2));
    let saving = async {
        for _ in 0..40 {
            db.store.save_history("k", &four).await.unwrap();
            db.store.save_history("k", &two).await.unwrap();
        }
    };
    let deleting = async {
        for _ in 0..40 {
            other.delete("k").await.unwrap();
        }
    };
    let reading = async {
        for _ in 0..80 {
            let stored = db.store.history("k").await.unwrap();
            assert!([0, 2, 4].contains(&stored.len()), "a mix: {stored:?}");
        }
    };
    futures_util::future::join3(saving, deleting, reading).await;
    other.delete("k").await.unwrap();
    assert_eq!(other.history("k").await.unwrap(), []);
}

async fn a_dropped_save_leaves_the_old_or_the_new_history<DB: TestBackend>(db: &Db<DB>) {
    let old = turn(40);
    db.store.save_history("cut", &old).await.unwrap();
    let mut new = turn(80);
    new[0] = Message::user("changed");
    let mut polls = 1;
    loop {
        let ended = common::ends_within(db.store.save_history("cut", &new), polls).await;
        let stored = db.store.history("cut").await.unwrap();
        assert!(stored == old || stored == new, "a mix at wait {polls}");
        if ended {
            assert_eq!(stored, new);
            break;
        }
        db.store.save_history("cut", &old).await.unwrap();
        polls += 1;
    }
    // How many waits there are varies: SQLite's thread can be done with a
    // statement before the save looks, which then does not wait for it.
    assert!(polls > 1, "never dropped");
}

async fn migrations_run_concurrently_and_again<DB: TestBackend>(db: &Db<DB>) {
    db.exec(format!("DROP TABLE {}", db.sessions)).await;
    db.exec(format!("DROP TABLE {}", db.messages)).await;
    let other = db.another().await;
    let runs = (0..6).map(|i| if i % 2 == 0 { &db.store } else { &other }.migrate());
    for done in futures_util::future::join_all(runs).await {
        done.unwrap();
    }
    db.store.save_history("k", &turn(1)).await.unwrap();
    db.store.migrate().await.unwrap();
    assert_eq!(db.store.history("k").await.unwrap(), turn(1));
}

async fn purge_takes_any_time<DB: TestBackend>(db: &Db<DB>) {
    db.store.save_history("k", &turn(1)).await.unwrap();
    db.store.soft_delete("k").await.unwrap();
    let listed = SessionQuery {
        include_deleted: true,
        ..SessionQuery::default()
    };
    let deleted = db.store.query("", &listed).await.unwrap()[0].deleted_at;
    let age = SystemTime::now().duration_since(deleted.unwrap());
    assert!(age.unwrap() < Duration::from_secs(60), "{deleted:?}");

    let ancient = SystemTime::UNIX_EPOCH - Duration::from_secs(1);
    assert_eq!(db.store.purge_deleted_before(ancient).await.unwrap(), 0);
    assert_eq!(
        db.store
            .purge_deleted_before(deleted.unwrap())
            .await
            .unwrap(),
        0
    );
    let far = SystemTime::UNIX_EPOCH + Duration::from_secs(1 << 40);
    assert_eq!(db.store.purge_deleted_before(far).await.unwrap(), 1);
}

async fn purge_takes_more_than_one_batch<DB: TestBackend>(db: &Db<DB>) {
    const DELETED: usize = 1100;
    db.store.save_history("live", &turn(2)).await.unwrap();
    db.store.save_history("gone-0", &turn(2)).await.unwrap();
    for i in 1..DELETED {
        let to = format!("gone-{i}");
        db.store.fork("gone-0", 2, &to).await.unwrap();
    }
    db.exec(format!(
        "UPDATE {0} SET deleted_at = updated_at WHERE session_key <> 'live'",
        db.sessions
    ))
    .await;
    let later = SystemTime::now() + Duration::from_secs(60);
    let purged = db.store.purge_deleted_before(later).await.unwrap();
    assert_eq!(purged, DELETED);
    assert_eq!(db.store.history("gone-7").await.unwrap(), []);
    assert_eq!(db.store.history("live").await.unwrap(), turn(2));
}

async fn one_table_for_both_is_refused<DB: TestBackend>(db: &Db<DB>) {
    let pool = db.store.pool().clone();
    let name = format!("{}_x", db.sessions);
    let err = store(pool, &name, &name.to_uppercase()).migrate().await;
    assert!(matches!(err, Err(SessionError::Storage { .. })), "{err:?}");
}

// The session row and its messages are read by two statements: they must
// see one snapshot, or a source deleted in between forks as empty.
#[tokio::test]
async fn a_postgres_fork_reads_its_source_from_one_snapshot() {
    let Some(db) = Db::<Postgres>::open().await else {
        return;
    };
    db.store.save_history("from", &turn(4)).await.unwrap();
    // The fork reads the session row, then waits here for the messages.
    let mut held = db.store.pool().begin().await.unwrap();
    for sql in [
        format!("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE", db.messages),
        format!("DELETE FROM {}", db.messages),
    ] {
        sqlx::query(AssertSqlSafe(sql))
            .execute(&mut *held)
            .await
            .unwrap();
    }
    let forker = db.store.clone();
    let fork = tokio::spawn(async move { forker.fork("from", usize::MAX, "to").await });
    let fork_waited = postgres_waits_for(&db).await;
    // Released before any assertion, so a failure can drop the tables.
    held.commit().await.unwrap();
    let outcome = fork.await.unwrap();
    assert!(fork_waited, "the fork should wait on the locked table");
    outcome.unwrap();
    assert_eq!(db.store.history("to").await.unwrap(), turn(4));
}

/// Waits until some statement waits for a lock on the message table.
async fn postgres_waits_for(db: &Db<Postgres>) -> bool {
    let sql = format!(
        "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = '{}'::regclass",
        db.messages
    );
    common::until(async || {
        let waiting: i64 = sqlx::query_scalar(AssertSqlSafe(sql.clone()))
            .fetch_one(db.store.pool())
            .await
            .unwrap();
        waiting > 0
    })
    .await
}

/// A store whose connections start with `setting` as `value`.
async fn postgres_with(db: &Db<Postgres>, setting: &str, value: &str) -> PostgresSessions {
    let options: PgConnectOptions = db.place.url.parse().unwrap();
    let pool = PgPool::connect_with(options.options([(setting, value)]))
        .await
        .unwrap();
    store(pool, &db.sessions, &db.messages)
}

// A statement alone runs at the server's default level; at these it fails
// when another write of the session commits while it waits.
#[tokio::test]
async fn postgres_writes_do_not_depend_on_the_default_isolation() {
    let Some(db) = Db::<Postgres>::open().await else {
        return;
    };
    for level in ["repeatable read", "serializable"] {
        let store = postgres_with(&db, "default_transaction_isolation", level).await;
        store.save_history("k", &turn(4)).await.unwrap();
        let history = turn(6);
        let profile = BehaviorProfile::new("terse", 2);
        let saves = async {
            for _ in 0..60 {
                store.save_history("k", &history).await.unwrap();
            }
        };
        let others = async {
            for _ in 0..60 {
                store.set_title("k", Some("t")).await.unwrap();
                store.save_profile("k", &profile).await.unwrap();
                store.soft_delete("k").await.unwrap();
                store.restore("k").await.unwrap();
            }
        };
        let tasks = async {
            for _ in 0..60 {
                store.save_async_tasks("k", &[].into()).await.unwrap();
                store.set_title("k", None).await.unwrap();
            }
        };
        futures_util::future::join3(saves, others, tasks).await;
    }
}

// Run at every start, next to agents saving: with nothing to make, it must
// not queue behind a long transaction, and every save behind it.
#[tokio::test]
async fn a_postgres_migration_with_nothing_to_do_waits_for_no_one() {
    let Some(db) = Db::<Postgres>::open().await else {
        return;
    };
    let mut held = db.store.pool().begin().await.unwrap();
    let insert = format!("INSERT INTO {} (session_key) VALUES ('busy')", db.sessions);
    sqlx::query(AssertSqlSafe(insert))
        .execute(&mut *held)
        .await
        .unwrap();
    let migrated = tokio::time::timeout(Duration::from_secs(5), db.store.migrate()).await;
    held.rollback().await.unwrap();
    migrated.expect("the migration waited").unwrap();
}

// Tables found through the `search_path` are the store's, wherever they
// are: making new ones in its first schema would hide every session.
#[tokio::test]
async fn a_postgres_migration_keeps_tables_found_in_another_schema() {
    let Some(db) = Db::<Postgres>::open().await else {
        return;
    };
    db.store.save_history("k", &turn(2)).await.unwrap();
    let schema = format!("{}_app", db.sessions);
    db.exec(format!("CREATE SCHEMA {schema}")).await;
    let store = postgres_with(&db, "search_path", &format!("{schema},public")).await;
    let migrated = store.migrate().await;
    let stored = store.history("k").await;
    db.exec(format!("DROP SCHEMA {schema} CASCADE")).await;
    migrated.unwrap();
    assert_eq!(stored.unwrap(), turn(2));
}

// The time of a soft delete that waited is when it happened: a purge
// compares it to the saves it waited for.
#[tokio::test]
async fn a_sqlite_soft_delete_is_timed_after_its_wait() {
    let Some(db) = Db::<Sqlite>::open().await else {
        return;
    };
    db.store.save_history("k", &turn(1)).await.unwrap();
    let mut held = db.store.pool().begin_with("BEGIN IMMEDIATE").await.unwrap();
    let other = db.another().await;
    let delete = tokio::spawn(async move { other.soft_delete("k").await });
    // Long enough to start waiting; if it is not, the test shows less.
    tokio::time::sleep(Duration::from_millis(200)).await;
    sqlx::query("SELECT 1").execute(&mut *held).await.unwrap();
    let released = SystemTime::now();
    held.rollback().await.unwrap();
    delete.await.unwrap().unwrap();
    let all = SessionQuery {
        include_deleted: true,
        ..SessionQuery::default()
    };
    let stamped = db.store.query("", &all).await.unwrap()[0]
        .deleted_at
        .unwrap();
    let early = released.duration_since(stamped).unwrap_or_default();
    assert!(early < Duration::from_millis(1), "{early:?} early");
}

#[tokio::test]
async fn postgres_refuses_keys_it_cannot_hold() {
    let Some(db) = Db::<Postgres>::open().await else {
        return;
    };
    let store: &PostgresSessions = &db.store;
    let refused = |outcome: Result<(), SessionError>| match outcome {
        Err(SessionError::InvalidKey { reason, .. }) => reason,
        other => panic!("{other:?}"),
    };
    let long = "é".repeat(256);
    assert_eq!(
        refused(store.save_history(&long, &turn(1)).await),
        InvalidKeyReason::TooLong { max_chars: 255 }
    );
    assert_eq!(
        refused(store.set_title("a\0b", Some("t")).await),
        InvalidKeyReason::ForbiddenCharacter('\0')
    );
    let all = SessionQuery::default();
    assert_eq!(store.query("a\0", &all).await.unwrap(), []);
    // Nothing can be saved under them: they read as sessions never saved.
    for key in [long.as_str(), "a\0b"] {
        assert_eq!(store.history(key).await.unwrap(), []);
        assert_eq!(store.profile(key).await.unwrap(), None);
        assert!(store.async_tasks(key).await.unwrap().is_empty());
        store.set_title(key, None).await.unwrap();
        store.soft_delete(key).await.unwrap();
        store.restore(key).await.unwrap();
        store.delete(key).await.unwrap();
        let fork = store.fork(key, 1, "to").await;
        assert!(
            matches!(fork, Err(SessionError::NotFound { .. })),
            "{fork:?}"
        );
    }
    // The widest key it takes, and a NUL where JSON can hold one.
    let widest = "猫".repeat(255);
    let nul = [Message::user("a\0b")];
    store.save_history(&widest, &nul).await.unwrap();
    assert_eq!(store.history(&widest).await.unwrap(), nul);
}

#[tokio::test]
async fn sqlite_keeps_any_key_and_tells_them_apart() {
    let Some(db) = Db::<Sqlite>::open().await else {
        return;
    };
    let long = "é".repeat(10_000);
    for key in ["", "a", "a\0b", "a\0c", &long] {
        db.store.save_history(key, &turn(1)).await.unwrap();
    }
    let by_key = SessionQuery {
        order: SessionOrder::Key,
        ..SessionQuery::default()
    };
    let keys = async |prefix: &str| -> Vec<String> {
        let listed = db.store.query(prefix, &by_key).await.unwrap();
        listed.into_iter().map(|meta| meta.key).collect()
    };
    assert_eq!(keys("").await, ["", "a", "a\0b", "a\0c", &long]);
    assert_eq!(keys("a\0").await, ["a\0b", "a\0c"]);
    assert_eq!(keys("a\0b").await, ["a\0b"]);
}

// A `sqlite::memory:` pool has one connection: no operation may hold it
// while waiting for another.
#[tokio::test]
async fn one_connection_is_enough_and_table_names_may_be_reserved_words() {
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .acquire_timeout(Duration::from_secs(5))
        .connect("sqlite::memory:")
        .await
        .unwrap();
    let store: SqliteSessions = store(pool, "order", "select");
    store.migrate().await.unwrap();
    let model = InMemorySessions::new();
    common::agrees_with_the_in_memory_store(&store, &model, 7, 300).await;
}
