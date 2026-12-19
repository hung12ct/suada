//! Phase 6c gate: the MySQL store against Go's `MySQLSessionManager`, with
//! histories in the JSON column and in a row per message. Rust replays
//! Go's script and must leave the rows Go left; and Rust reads Go's rows
//! from tables made by Go's own DDL.
//!
//! Needs a MySQL 8 database in `SUADA_MYSQL_URL` (for example
//! `mysql://root@127.0.0.1:3306/suada_test`); each test makes and drops
//! its own tables. Without it the tests pass with a notice, except in CI.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic, clippy::print_stderr)]

use std::collections::BTreeMap;

use serde_json::{Value, json};
use sqlx::mysql::MySqlPool;
use sqlx::{AssertSqlSafe, Row as _};
use suada_conformance::{Fixture, fixtures_root, load_dir, normalize};
use suada_core::{AsyncTask, BehaviorProfile, Message, SessionManager};
use suada_history::{MySqlSessions, SessionCatalog, SessionOrder, SessionQuery, TableName};

fn fixture() -> Fixture {
    load_dir(&fixtures_root().join("history"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "history.mysql")
        .unwrap_or_else(|| {
            panic!("no history.mysql fixture; run the Go harness with SUADA_MYSQL_DSN")
        })
}

fn decode<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_str(&value.to_string()).unwrap()
}

fn norm(mut value: Value) -> Value {
    normalize(&mut value);
    value
}

/// The test database, or `None` (with a notice) when there is none.
async fn database() -> Option<MySqlPool> {
    let Ok(url) = std::env::var("SUADA_MYSQL_URL") else {
        assert!(
            std::env::var_os("CI").is_none(),
            "CI must set SUADA_MYSQL_URL"
        );
        eprintln!("skipped: set SUADA_MYSQL_URL to a MySQL 8 database to run");
        return None;
    };
    Some(MySqlPool::connect(&url).await.unwrap())
}

/// Tables named for one test, dropped with it (a failed test's too).
struct Tables {
    url: String,
    sessions: String,
    messages: String,
}

impl Tables {
    fn new() -> Self {
        // The process ID keeps parallel test processes apart: fastrand
        // seeds from the clock and thread ID, which they can share.
        let id = format!("{:x}_{:08x}", std::process::id(), fastrand::u32(..));
        Self {
            url: std::env::var("SUADA_MYSQL_URL").unwrap_or_default(),
            sessions: format!("conf_s_{id}"),
            messages: format!("conf_m_{id}"),
        }
    }

    fn store(&self, pool: &MySqlPool, rows: bool) -> MySqlSessions {
        let store = MySqlSessions::new(pool.clone())
            .with_table(TableName::new(&self.sessions).unwrap())
            .with_system_prompt("You are terse.")
            .with_prompt_version("v3");
        if rows {
            store.with_message_table(TableName::new(&self.messages).unwrap())
        } else {
            store
        }
    }
}

impl Drop for Tables {
    /// Drops the tables on a thread of its own, so it works from an async
    /// test and while a failed one unwinds.
    fn drop(&mut self) {
        let url = std::mem::take(&mut self.url);
        let sql = format!(
            "SET SESSION lock_wait_timeout = 5; DROP TABLE IF EXISTS {}, {}",
            self.sessions, self.messages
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
            eprintln!("could not drop {} and {}", self.sessions, self.messages);
        }
    }
}

/// The payload part for one mode.
fn mode(f: &Fixture, rows: bool) -> &Value {
    &f.payload[if rows { "append_only" } else { "json_column" }]
}

async fn replay(store: &MySqlSessions, script: &[Value]) {
    for step in script {
        let key = step["key"].as_str().unwrap();
        let op = step["op"].as_str().unwrap();
        match op {
            "save" => {
                let messages: Vec<Message> = decode(&step["messages"]);
                store.save_history(key, &messages).await.unwrap();
            }
            "save_async_tasks" => {
                let tasks: BTreeMap<String, AsyncTask> = decode(&step["tasks"]);
                store.save_async_tasks(key, &tasks).await.unwrap();
            }
            "profile" => {
                let covered = usize::try_from(step["covered"].as_u64().unwrap()).unwrap();
                let profile = BehaviorProfile::new(step["text"].as_str().unwrap(), covered);
                store.save_profile(key, &profile).await.unwrap();
            }
            "set_title" => store.set_title(key, step["title"].as_str()).await.unwrap(),
            "soft_delete" => store.soft_delete(key).await.unwrap(),
            "delete" => store.delete(key).await.unwrap(),
            "fork" => {
                let at = usize::try_from(step["at"].as_u64().unwrap()).unwrap();
                let to = step["to"].as_str().unwrap();
                store.fork(key, at, to).await.unwrap();
            }
            other => panic!("unknown op {other}"),
        }
    }
}

/// Every row of the tables as the harness dumps them, with what Go and
/// Rust write differently but read alike made equal: Go stores `''` for no
/// profile, Rust `NULL`.
async fn dump(pool: &MySqlPool, t: &Tables, rows: bool) -> Value {
    let json_of = |text: Option<String>| -> Value {
        text.map_or(Value::Null, |t| serde_json::from_str(&t).unwrap())
    };
    let sql = format!(
        "SELECT session_key, CAST(messages AS CHAR), behavior, CAST(async_tasks AS CHAR), \
         title, CAST(deleted_at IS NOT NULL AS SIGNED) FROM {} \
         ORDER BY CAST(session_key AS BINARY)",
        t.sessions
    );
    let mut sessions = Vec::new();
    for row in sqlx::query(AssertSqlSafe(sql))
        .fetch_all(pool)
        .await
        .unwrap()
    {
        let behavior: Option<String> = row.get(2);
        sessions.push(json!({
            "session_key": row.get::<String, _>(0),
            "messages": json_of(row.get(1)),
            "behavior": behavior.filter(|b| !b.is_empty()),
            "async_tasks": json_of(row.get(3)),
            "title": row.get::<Option<String>, _>(4),
            "deleted": row.get::<i64, _>(5) == 1,
        }));
    }
    let mut out = json!({ "sessions": sessions });
    if rows {
        let sql = format!(
            "SELECT session_key, idx, CAST(payload AS CHAR) FROM {} \
             ORDER BY CAST(session_key AS BINARY), idx",
            t.messages
        );
        let messages: Vec<Value> = sqlx::query(AssertSqlSafe(sql))
            .fetch_all(pool)
            .await
            .unwrap()
            .iter()
            .map(|row| {
                json!({
                    "session_key": row.get::<String, _>(0),
                    "idx": row.get::<u32, _>(1),
                    "payload": json_of(row.get(2)),
                })
            })
            .collect();
        out["messages"] = Value::Array(messages);
    }
    norm(out)
}

/// Go's dump, `''` profiles as `NULL`, as [`dump`] reads Rust's.
fn go_dump(f: &Fixture, rows: bool) -> Value {
    let mut want = mode(f, rows)["rows"].clone();
    for session in want["sessions"].as_array_mut().unwrap() {
        if session["behavior"] == "" {
            session["behavior"] = Value::Null;
        }
    }
    norm(want)
}

async fn writes_the_rows_go_writes(rows: bool) {
    let Some(pool) = database().await else { return };
    let f = fixture();
    let t = Tables::new();
    let store = t.store(&pool, rows);
    store.migrate().await.unwrap();
    replay(&store, f.payload["script"].as_array().unwrap()).await;
    let got = dump(&pool, &t, rows).await;
    assert_eq!(got["sessions"].as_array().unwrap().len(), 4);
    assert_eq!(got, go_dump(&f, rows));
}

#[tokio::test]
async fn json_column_rows_match_go() {
    writes_the_rows_go_writes(false).await;
}

#[tokio::test]
async fn message_rows_match_go() {
    writes_the_rows_go_writes(true).await;
}

/// Makes Go's tables from its DDL and loads Go's rows into them.
async fn load_go_tables(pool: &MySqlPool, f: &Fixture, t: &Tables, rows: bool) {
    let schema = &f.payload["schema"];
    let mut ddl = vec![
        schema["sessions"]
            .as_str()
            .unwrap()
            .replace("{sessions}", &t.sessions),
    ];
    if rows {
        ddl.push(
            schema["messages"]
                .as_str()
                .unwrap()
                .replace("{messages}", &t.messages),
        );
    }
    for statement in ddl {
        sqlx::raw_sql(AssertSqlSafe(statement))
            .execute(pool)
            .await
            .unwrap();
    }
    let dumped = &mode(f, rows)["rows"];
    let insert = format!(
        "INSERT INTO {} (session_key, messages, behavior, async_tasks, title, deleted_at) \
         VALUES (?, ?, ?, ?, ?, IF(?, NOW(), NULL))",
        t.sessions
    );
    for s in dumped["sessions"].as_array().unwrap() {
        sqlx::query(AssertSqlSafe(insert.clone()))
            .bind(s["session_key"].as_str())
            .bind(s["messages"].to_string())
            .bind(s["behavior"].as_str())
            .bind(s["async_tasks"].to_string())
            .bind(s["title"].as_str())
            .bind(s["deleted"].as_bool())
            .execute(pool)
            .await
            .unwrap();
    }
    let insert = format!(
        "INSERT INTO {} (session_key, idx, payload) VALUES (?, ?, ?)",
        t.messages
    );
    for m in dumped["messages"].as_array().into_iter().flatten() {
        sqlx::query(AssertSqlSafe(insert.clone()))
            .bind(m["session_key"].as_str())
            .bind(m["idx"].as_u64())
            .bind(m["payload"].to_string())
            .execute(pool)
            .await
            .unwrap();
    }
}

fn query_rows(metas: &[suada_history::SessionMeta]) -> Value {
    let rows: Vec<Value> = metas
        .iter()
        .map(|m| {
            let mut row = json!({ "key": m.key, "message_count": m.message_count });
            if let Some(title) = &m.title {
                row["title"] = json!(title);
            }
            if m.deleted_at.is_some() {
                row["deleted"] = json!(true);
            }
            row
        })
        .collect();
    Value::Array(rows)
}

async fn reads_what_go_wrote(rows: bool) {
    let Some(pool) = database().await else { return };
    let f = fixture();
    let t = Tables::new();
    load_go_tables(&pool, &f, &t, rows).await;
    let store = t.store(&pool, rows);
    // Twice: adding to Go's tables is idempotent.
    store.migrate().await.unwrap();
    store.migrate().await.unwrap();

    let run = mode(&f, rows);
    let reads = run["reads"].as_object().unwrap();
    assert!(reads.len() >= 6, "{} reads", reads.len());
    for (key, want) in reads {
        let history = store.history(key).await.unwrap();
        assert_eq!(
            norm(serde_json::to_value(&history).unwrap()),
            norm(want["history"].clone()),
            "{key}"
        );
        let tasks = store.async_tasks(key).await.unwrap();
        let want_tasks: BTreeMap<String, AsyncTask> =
            serde_json::from_value(want["async_tasks"].clone()).unwrap_or_default();
        assert_eq!(tasks, want_tasks, "{key}");
    }
    // Go's summary, with no count of what it read.
    for key in ["s1", "s1-fork-XXXXXXXX"] {
        let profile = store.profile(key).await.unwrap();
        assert_eq!(
            profile,
            Some(BehaviorProfile::new("Prefers short answers.", 0)),
            "{key}"
        );
    }
    assert_eq!(store.profile("full").await.unwrap(), None, "Go's ''");

    let queries = [("all_by_key", "", true), ("s_live_by_key", "s", false)];
    for (name, prefix, include_deleted) in queries {
        let q = SessionQuery {
            order: SessionOrder::Key,
            include_deleted,
            ..SessionQuery::default()
        };
        let got = query_rows(&store.query(prefix, &q).await.unwrap());
        let mut want = run["queries"][name].clone();
        if rows {
            // Departure: Go counts the `[]` in the sessions row, so lists
            // every session with 0 messages; Rust counts the rows.
            for row in want.as_array_mut().unwrap() {
                assert_eq!(row["message_count"], 0, "Go's count");
                let key = row["key"].as_str().unwrap();
                row["message_count"] = json!(reads[key]["history"].as_array().unwrap().len());
            }
        }
        assert_eq!(got, want, "{name}");
    }

    // A save over Go's rows (no digests) writes the history whole.
    let mut s1 = store.history("s1").await.unwrap();
    s1.push(Message::user("e"));
    store.save_history("s1", &s1).await.unwrap();
    assert_eq!(store.history("s1").await.unwrap(), s1);
}

#[tokio::test]
async fn reads_go_json_column_tables() {
    reads_what_go_wrote(false).await;
}

#[tokio::test]
async fn reads_go_message_row_tables() {
    reads_what_go_wrote(true).await;
}
