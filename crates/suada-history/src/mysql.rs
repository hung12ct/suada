//! [`MySqlSessions`]: sessions in MySQL, in the tables of Go's
//! `MySQLSessionManager`.

mod rows;
mod statements;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::TryStreamExt as _;
use serde::de::DeserializeOwned;
use sqlx::mysql::{MySql, MySqlDatabaseError, MySqlPool, MySqlRow};
use sqlx::{AssertSqlSafe, Row as _, Transaction};
use suada_core::{
    AsyncTask, BehaviorProfile, BoxFuture, InvalidKeyReason, Message, SessionError, SessionManager,
};

use self::rows::RowDigest;
use self::statements::{LIKE_ESCAPE, Sql, Statements};
use crate::catalog::{SessionCatalog, SessionMeta, SessionQuery};
use crate::memory::stored_prefix;
use crate::prompt::SystemPrompt;
use crate::sql::TableName;

const BACKEND: &str = "mysql";

/// The width of the key column, in characters.
const MAX_KEY_CHARS: usize = 255;

/// MySQL's "duplicate column name" and "duplicate key name" errors.
const ER_DUP_FIELDNAME: u16 = 1060;
const ER_DUP_KEYNAME: u16 = 1061;

/// Sessions in MySQL 8.0.19 or later, in the tables of Go's
/// `MySQLSessionManager`: either library reads the sessions the other
/// saved. It is also a [`SessionCatalog`].
///
/// By default a session is one row of `agent_sessions`, its history a JSON
/// column rewritten by each save. [`with_message_rows`](Self::with_message_rows)
/// keeps each message in its own row instead (Go's
/// `MySQLAppendOnlyMessageStore`): a save sends and writes only the rows
/// that changed, which for an agent is the turn just taken. It still
/// encodes and digests the whole history, and reads each row's digest.
/// A session whose history is in the JSON column (saved by a JSON-column
/// store) reads from there, and its next save moves it to rows.
///
/// Run [`migrate`](Self::migrate) once before use: it creates the tables,
/// or adds to Go's what this store needs (columns for how much of the
/// history a [behavior profile](BehaviorProfile) has read, and for each
/// message row's digest), and leaves Go's columns and rows as they are.
/// Go may keep writing to them: a profile or a message Go rewrites is
/// taken as unread or unsaved, never as the one this store counted.
///
/// Every call reads the database, so stores in several processes share
/// the sessions and see each other's writes (Go's caches what it read and
/// does not). Each write is one statement or one transaction: a failure,
/// or a future dropped part way, leaves the old session or the new one.
/// Writes to one session wait on each other (the session row's lock);
/// they run at READ COMMITTED, so writes to different sessions do not.
/// Save times come from `SYSDATE(6)`: a server run with
/// `--sysdate-is-now` may order two quick saves the wrong way, and
/// statement-based binary logging cannot replicate them.
///
/// Session keys are at most 255 characters: a write under a longer one
/// fails with [`SessionError::InvalidKey`]. In tables this store creates
/// they compare as bytes; Go creates them ignoring case and accents, so in
/// a table of Go's, `Bob` and `bob` are one session to reads and writes.
/// Listings match prefixes and order keys as bytes in either table, so
/// there `bob` does not list `Bob:1`: one tenant's prefix never lists
/// another's sessions. A listing sorts the sessions it matches.
///
/// A title or tasks set before a session's first save get a row with no
/// history (`messages` is JSON `null`), which listings skip until the
/// save. Go lists such a row with one message and reads it with no system
/// prompt. A row Go makes for tasks before a save holds `[]`: a saved,
/// empty session to this store.
///
/// The [system prompt](Self::with_system_prompt) works as in
/// [`InMemorySessions`](crate::InMemorySessions). A read of a stored
/// history that is not one fails (Go reads it as empty, and its next save
/// overwrites it).
///
/// Saves encode the history on the calling task (as the file store
/// does); reads decode one over 64 KiB on the blocking pool.
///
/// This crate builds `sqlx` with neither TLS nor RSA. To connect with TLS,
/// or with a password to a MySQL 8 server's default `caching_sha2_password`
/// over plain TCP, enable one of `sqlx`'s `tls-*` features or `mysql-rsa`
/// in your own `sqlx` dependency (of the same version): Cargo builds one
/// `sqlx` with every feature asked for.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use suada_core::{Message, SessionManager};
/// use suada_history::MySqlSessions;
///
/// let pool = sqlx::MySqlPool::connect("mysql://app@localhost/app").await?;
/// let store = MySqlSessions::new(pool)
///     .with_message_rows()
///     .with_system_prompt("You are terse.");
/// store.migrate().await?;
/// store.save_history("user-1:a", &[Message::user("hi")]).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct MySqlSessions {
    pool: MySqlPool,
    sql: Arc<Statements>,
    prompt: SystemPrompt,
}

impl MySqlSessions {
    /// Go's default sessions table.
    pub const DEFAULT_TABLE: &str = "agent_sessions";
    /// Go's default message table, for
    /// [`with_message_rows`](Self::with_message_rows).
    pub const DEFAULT_MESSAGE_TABLE: &str = "agent_messages";

    /// A store of the sessions in `agent_sessions`, histories in its JSON
    /// column. Nothing is read until a call needs it.
    pub fn new(pool: MySqlPool) -> Self {
        Self {
            pool,
            sql: Arc::new(Statements::new(
                TableName::from_static(Self::DEFAULT_TABLE),
                None,
            )),
            prompt: SystemPrompt::default(),
        }
    }

    /// Keeps the sessions in `table` (Go's `WithMySQLTableName`), so
    /// agents sharing a database each have their own.
    #[must_use]
    pub fn with_table(mut self, table: TableName) -> Self {
        self.sql = Arc::new(Statements::new(table, self.sql.messages.clone()));
        self
    }

    /// Keeps each message in its own row of `agent_messages` (Go's
    /// `MySQLAppendOnlyMessageStore`), as
    /// [`with_message_table`](Self::with_message_table).
    #[must_use]
    pub fn with_message_rows(self) -> Self {
        self.with_message_table(TableName::from_static(Self::DEFAULT_MESSAGE_TABLE))
    }

    /// Keeps each message in its own row of `table`. The session's row
    /// keeps the rest, its `messages` column `[]`.
    #[must_use]
    pub fn with_message_table(mut self, table: TableName) -> Self {
        self.sql = Arc::new(Statements::new(self.sql.sessions.clone(), Some(table)));
        self
    }

    /// Starts every read with `prompt`, as
    /// [`InMemorySessions::with_system_prompt`](crate::InMemorySessions::with_system_prompt).
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt.set_text(prompt.into());
        self
    }

    /// Stamps the system prompt with `version`, as
    /// [`InMemorySessions::with_prompt_version`](crate::InMemorySessions::with_prompt_version).
    #[must_use]
    pub fn with_prompt_version(mut self, version: impl Into<String>) -> Self {
        self.prompt.set_version(version.into());
        self
    }

    /// The pool the store runs on.
    pub fn pool(&self) -> &MySqlPool {
        &self.pool
    }

    /// Creates the tables if they do not exist, and adds what this store
    /// needs to tables an older version or Go made. Safe to run every
    /// start, by several processes at once; it changes no row.
    ///
    /// # Errors
    ///
    /// [`SessionError::Storage`] when a statement fails, the user lacking
    /// the privilege to create or alter tables for one.
    pub async fn migrate(&self) -> Result<(), SessionError> {
        let sql = &self.sql;
        run_ddl(&self.pool, sql.create_sessions(), None).await?;
        if let Some(create) = sql.create_messages() {
            run_ddl(&self.pool, create, None).await?;
        }
        for add in sql.add_columns() {
            run_ddl(&self.pool, add, Some(ER_DUP_FIELDNAME)).await?;
        }
        for add in sql.add_indexes() {
            run_ddl(&self.pool, add, Some(ER_DUP_KEYNAME)).await?;
        }
        Ok(())
    }

    /// A transaction at READ COMMITTED. Every writer locks the session row
    /// first, which orders the writers of one session; REPEATABLE READ's
    /// gap locks would add nothing but waits between sessions (deleting
    /// one session's message rows locks the gap where the session before
    /// it appends, and a purge locks every soft-deleted row).
    async fn begin(&self) -> Result<Transaction<'static, MySql>, SessionError> {
        self.begin_with("SET TRANSACTION ISOLATION LEVEL READ COMMITTED; START TRANSACTION")
            .await
    }

    /// Starts a transaction with `statement`, in one round trip (`SET
    /// TRANSACTION` covers that transaction only).
    async fn begin_with(
        &self,
        statement: &'static str,
    ) -> Result<Transaction<'static, MySql>, SessionError> {
        // Begun on a task of its own, so it always finishes: sqlx 0.9 counts
        // a transaction only once `begin` returns, so one dropped after the
        // server started it stays open on the pooled connection, and the
        // next user's statements run inside it. A finished transaction no
        // one awaits is dropped, which rolls it back.
        let pool = self.pool.clone();
        tokio::spawn(async move { pool.begin_with(statement).await })
            .await
            .map_err(storage)?
            .map_err(storage)
    }

    /// The stored history of `key`, `None` when it has none.
    async fn stored_messages(&self, key: &str) -> Result<Option<Vec<Message>>, SessionError> {
        let marker: Option<String> = sqlx::query_scalar(sql(&self.sql.load_messages))
            .bind(key)
            .fetch_optional(&self.pool)
            .await
            .map_err(storage)?;
        let Some(marker) = marker else {
            return Ok(None);
        };
        // In per-row mode `[]` marks rows; any other value is a history in
        // the column (written by a JSON-column store), which this store's
        // next save moves to rows.
        if self.sql.messages.is_none() || !is_rows_marker(&marker) {
            return decode(key, marker).await;
        }
        // Collected, then decoded together: rows arrive buffered, so decoding
        // each as it comes would hold the worker for the whole history.
        let payloads: Vec<String> = sqlx::query_scalar(sql(&self.sql.load_payloads))
            .bind(key)
            .fetch_all(&self.pool)
            .await
            .map_err(storage)?;
        off_task(key, payloads, |key, payloads| {
            payloads.iter().map(|p| parse(key, p)).collect()
        })
        .await
        .map(Some)
    }

    async fn save_rows(&self, key: &str, messages: &[Message]) -> Result<(), SessionError> {
        let encoded = rows::encode(messages).map_err(|_| encode_error(key))?;
        let len = row_index(key, encoded.len())?;
        let mut tx = self.begin().await?;
        // Locks the session row first, as every writer does.
        sqlx::query(sql(&self.sql.save_messages))
            .bind(key)
            .bind("[]")
            .execute(&mut *tx)
            .await
            .map_err(storage)?;
        let mut planner = rows::Planner::new(&encoded);
        {
            let mut stored = sqlx::query(sql(&self.sql.load_digests))
                .bind(key)
                .fetch(&mut *tx);
            while let Some(row) = stored.try_next().await.map_err(storage)? {
                let (idx, digest) = idx_and_digest(&row)?;
                planner.see(idx, digest);
            }
        }
        let plan = planner.finish();
        let write: Vec<RowRef<'_>> = plan
            .write
            .iter()
            .filter_map(|&i| {
                let row = encoded.get(i)?;
                Some(RowRef {
                    idx: u32::try_from(i).ok()?,
                    payload: &row.payload,
                    digest: Some(row.digest),
                })
            })
            .collect();
        self.write_rows(&mut tx, key, &write).await?;
        if plan.truncate {
            sqlx::query(sql(&self.sql.truncate_rows))
                .bind(key)
                .bind(len)
                .execute(&mut *tx)
                .await
                .map_err(storage)?;
        }
        tx.commit().await.map_err(storage)
    }

    /// Upserts `rows` of `key`, a few statements of many rows each.
    async fn write_rows(
        &self,
        tx: &mut Transaction<'static, MySql>,
        key: &str,
        rows: &[RowRef<'_>],
    ) -> Result<(), SessionError> {
        let Some(table) = &self.sql.messages_quoted else {
            return Ok(());
        };
        for batch in rows::batches(rows, |row| row.payload.len()) {
            // Prepared and cached per text: a turn writes the same few rows
            // each time, so the text repeats.
            let mut query = sqlx::query(AssertSqlSafe(rows::upsert_sql(table, batch.len())));
            for row in batch {
                query = query
                    .bind(key)
                    .bind(row.idx)
                    .bind(row.payload)
                    .bind(row.digest.as_ref().map(<[u8; 16]>::as_slice));
            }
            query.execute(&mut **tx).await.map_err(storage)?;
        }
        Ok(())
    }

    /// What a fork of `from` copies, its row and message rows from one
    /// snapshot: at READ COMMITTED each statement would have its own, and a
    /// session deleted in between would read as saved but empty.
    async fn fork_source(&self, from: &str) -> Result<Option<ForkSource>, SessionError> {
        let mut tx = self
            .begin_with(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ; START TRANSACTION READ ONLY",
            )
            .await?;
        let row: Option<(String, Option<String>, Option<u32>)> =
            sqlx::query_as(sql(&self.sql.load_fork_source))
                .bind(from)
                .fetch_optional(&mut *tx)
                .await
                .map_err(storage)?;
        let rows = match &row {
            Some((marker, ..)) if self.sql.messages.is_some() && is_rows_marker(marker) => {
                sqlx::query_as(sql(&self.sql.load_rows))
                    .bind(from)
                    .fetch_all(&mut *tx)
                    .await
                    .map_err(storage)?
            }
            _ => Vec::new(),
        };
        tx.commit().await.map_err(storage)?;
        Ok(row.map(|(marker, behavior, covered)| ForkSource {
            marker,
            behavior: behavior.filter(|b| !b.is_empty()),
            covered,
            rows,
        }))
    }

    /// Branches `from` into `to`: the source read from one snapshot, then
    /// the branch written whole in one transaction.
    async fn fork_now(&self, from: &str, at: usize, to: &str) -> Result<(), SessionError> {
        check_key(to)?;
        let not_found = || SessionError::NotFound {
            backend: BACKEND.into(),
            key: from.to_owned(),
        };
        let ForkSource {
            marker,
            behavior,
            covered,
            rows: source_rows,
        } = self.fork_source(from).await?.ok_or_else(not_found)?;
        if self.sql.messages.is_none() || !is_rows_marker(&marker) {
            let stored: Vec<Message> = decode::<Option<_>>(from, marker)
                .await?
                .ok_or_else(not_found)?;
            let kept = stored_prefix(&self.prompt, &stored, at);
            let covered = cap_covered(behavior.as_deref(), covered, kept.len());
            let mut tx = self.begin().await?;
            if self.sql.messages.is_none() {
                let text = serde_json::to_string(kept).map_err(|_| encode_error(to))?;
                self.save_fork_row(&mut tx, to, &text, behavior.as_deref(), covered)
                    .await?;
            } else {
                // A history in the column, branched into rows.
                let encoded = rows::encode(kept).map_err(|_| encode_error(to))?;
                let copied = (0u32..)
                    .zip(&encoded)
                    .map(|(idx, row)| RowRef {
                        idx,
                        payload: &row.payload,
                        digest: Some(row.digest),
                    })
                    .collect::<Vec<_>>();
                self.replace_rows(&mut tx, to, behavior.as_deref(), covered, &copied)
                    .await?;
            }
            return tx.commit().await.map_err(storage);
        }
        let prompt = self.prompt.clone();
        // The rows are copied as read; they are decoded only to find the cut.
        let (source_rows, end) = off_task(from, source_rows, move |from, rows| {
            let stored = rows
                .iter()
                .map(|(payload, _)| parse(from, payload))
                .collect::<Result<Vec<Message>, _>>()?;
            let end = stored_prefix(&prompt, &stored, at).len();
            Ok((rows, end))
        })
        .await?;
        let covered = cap_covered(behavior.as_deref(), covered, end);
        let copied: Vec<RowRef<'_>> = (0u32..)
            .zip(source_rows.iter().take(end))
            .map(|(idx, (payload, digest))| RowRef {
                idx,
                payload,
                digest: digest.as_deref().and_then(|d| RowDigest::try_from(d).ok()),
            })
            .collect();
        let mut tx = self.begin().await?;
        self.replace_rows(&mut tx, to, behavior.as_deref(), covered, &copied)
            .await?;
        tx.commit().await.map_err(storage)
    }

    /// Per-row mode: makes `key` a branch of `rows` with that profile.
    async fn replace_rows(
        &self,
        tx: &mut Transaction<'static, MySql>,
        key: &str,
        behavior: Option<&str>,
        covered: Option<u32>,
        rows: &[RowRef<'_>],
    ) -> Result<(), SessionError> {
        self.save_fork_row(tx, key, "[]", behavior, covered).await?;
        sqlx::query(sql(&self.sql.delete_rows))
            .bind(key)
            .execute(&mut **tx)
            .await
            .map_err(storage)?;
        self.write_rows(tx, key, rows).await
    }

    async fn save_fork_row(
        &self,
        tx: &mut Transaction<'static, MySql>,
        key: &str,
        messages: &str,
        behavior: Option<&str>,
        covered: Option<u32>,
    ) -> Result<(), SessionError> {
        sqlx::query(sql(&self.sql.save_fork))
            .bind(key)
            .bind(messages)
            .bind(behavior)
            .bind(covered)
            .bind(behavior)
            .execute(&mut **tx)
            .await
            .map(drop)
            .map_err(storage)
    }

    async fn delete_now(&self, key: &str) -> Result<(), SessionError> {
        if self.sql.messages.is_none() {
            return self
                .execute_keyed(&self.sql.delete_session, key)
                .await
                .map(drop);
        }
        let mut tx = self.begin().await?;
        let locked = sqlx::query(sql(&self.sql.lock_session))
            .bind(key)
            .fetch_optional(&mut *tx)
            .await
            .map_err(storage)?;
        if locked.is_none() {
            // Going on would delete, with no lock held, the messages of a
            // save that commits meanwhile, and deadlock with the next.
            let left: Option<i64> = sqlx::query_scalar(sql(&self.sql.find_rows))
                .bind(key)
                .fetch_optional(&mut *tx)
                .await
                .map_err(storage)?;
            if left.is_none() {
                return tx.commit().await.map_err(storage);
            }
            // Messages Go's purge left without their session: a row to lock.
            sqlx::query(sql(&self.sql.hold_session))
                .bind(key)
                .execute(&mut *tx)
                .await
                .map_err(storage)?;
        }
        for statement in [&self.sql.delete_rows, &self.sql.delete_session] {
            sqlx::query(sql(statement))
                .bind(key)
                .execute(&mut *tx)
                .await
                .map_err(storage)?;
        }
        tx.commit().await.map_err(storage)
    }

    async fn purge_now(&self, before: SystemTime) -> Result<usize, SessionError> {
        let micros = before
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_micros()).unwrap_or(i64::MAX));
        if self.sql.messages.is_none() {
            let done = sqlx::query(sql(&self.sql.purge))
                .bind(micros)
                .execute(&self.pool)
                .await
                .map_err(storage)?;
            return Ok(usize::try_from(done.rows_affected()).unwrap_or(usize::MAX));
        }
        let mut tx = self.begin().await?;
        // Collected: the transaction's connection runs the deletes next.
        let keys: Vec<String> = sqlx::query_scalar(sql(&self.sql.lock_purgeable))
            .bind(micros)
            .fetch_all(&mut *tx)
            .await
            .map_err(storage)?;
        for key in &keys {
            for statement in [&self.sql.delete_rows, &self.sql.delete_session] {
                sqlx::query(sql(statement))
                    .bind(key)
                    .execute(&mut *tx)
                    .await
                    .map_err(storage)?;
            }
        }
        tx.commit().await.map_err(storage)?;
        Ok(keys.len())
    }

    async fn query_now(
        &self,
        prefix: &str,
        query: &SessionQuery,
    ) -> Result<Vec<SessionMeta>, SessionError> {
        let text = self.sql.listing(query.include_deleted, query.order);
        let pattern = like_prefix(prefix);
        let limit = query
            .limit
            .map_or(u64::MAX, |l| u64::try_from(l).unwrap_or(u64::MAX));
        let offset = u64::try_from(query.offset).unwrap_or(u64::MAX);
        let mut rows = sqlx::query_as::<_, MetaRow>(sql(text))
            .bind(&pattern)
            .bind(&pattern)
            .bind(limit)
            .bind(offset)
            .fetch(&self.pool);
        let mut out = Vec::with_capacity(query.limit.unwrap_or(16).min(256));
        while let Some((key, updated, deleted, title, count)) =
            rows.try_next().await.map_err(storage)?
        {
            let mut meta = SessionMeta::new(key);
            meta.updated_at = updated.map(from_micros);
            meta.deleted_at = deleted.map(from_micros);
            meta.title = title.filter(|t| !t.is_empty());
            meta.message_count = count.map_or(0, |c| usize::try_from(c).unwrap_or(0));
            out.push(meta);
        }
        Ok(out)
    }

    async fn execute_keyed(&self, statement: &Sql, key: &str) -> Result<u64, SessionError> {
        sqlx::query(sql(statement))
            .bind(key)
            .execute(&self.pool)
            .await
            .map(|done| done.rows_affected())
            .map_err(storage)
    }
}

/// A listing row: key, update and deletion times (µs), title, count.
type MetaRow = (
    String,
    Option<i64>,
    Option<i64>,
    Option<String>,
    Option<i64>,
);

/// What a fork copies.
struct ForkSource {
    /// The history, or the marker of one in `rows`.
    marker: String,
    behavior: Option<String>,
    covered: Option<u32>,
    /// Payloads and digests, in order.
    rows: Vec<(String, Option<Vec<u8>>)>,
}

/// One message row to write.
#[derive(Debug, Clone, Copy)]
struct RowRef<'a> {
    idx: u32,
    payload: &'a str,
    /// `None` for a row copied from one Go wrote: the next save writes it
    /// again.
    digest: Option<RowDigest>,
}

fn sql(statement: &Sql) -> AssertSqlSafe<Sql> {
    AssertSqlSafe(Arc::clone(statement))
}

/// Runs a DDL statement, taking MySQL error `allowed` as done.
async fn run_ddl(pool: &MySqlPool, text: String, allowed: Option<u16>) -> Result<(), SessionError> {
    match sqlx::raw_sql(AssertSqlSafe(text)).execute(pool).await {
        Ok(_) => Ok(()),
        Err(err) if allowed.is_some() && mysql_code(&err) == allowed => Ok(()),
        Err(err) => Err(storage(err)),
    }
}

fn mysql_code(err: &sqlx::Error) -> Option<u16> {
    err.as_database_error()?
        .try_downcast_ref::<MySqlDatabaseError>()
        .map(MySqlDatabaseError::number)
}

fn idx_and_digest(row: &MySqlRow) -> Result<(u32, Option<RowDigest>), SessionError> {
    let idx: u32 = row.try_get(0).map_err(storage)?;
    let digest: Option<&[u8]> = row.try_get(1).map_err(storage)?;
    Ok((idx, digest.and_then(|d| RowDigest::try_from(d).ok())))
}

/// `prefix` as a `LIKE` pattern matching the keys that start with it.
fn like_prefix(prefix: &str) -> String {
    let mut pattern = String::with_capacity(prefix.len() + 1);
    for c in prefix.chars() {
        if matches!(c, '%' | '_') || c == LIKE_ESCAPE {
            pattern.push(LIKE_ESCAPE);
        }
        pattern.push(c);
    }
    pattern.push('%');
    pattern
}

fn from_micros(micros: i64) -> SystemTime {
    UNIX_EPOCH + Duration::from_micros(u64::try_from(micros).unwrap_or(0))
}

/// How much of a branch of `kept` messages its profile has read.
fn cap_covered(behavior: Option<&str>, covered: Option<u32>, kept: usize) -> Option<u32> {
    behavior?;
    let kept = u32::try_from(kept).unwrap_or(u32::MAX);
    Some(covered.unwrap_or(0).min(kept))
}

/// Refuses a key the key column cannot hold, before a write reaches
/// MySQL (whose error would not say which limit).
fn check_key(key: &str) -> Result<(), SessionError> {
    // Bytes bound characters from above: most keys skip the count.
    if key.len() <= MAX_KEY_CHARS || key.chars().count() <= MAX_KEY_CHARS {
        return Ok(());
    }
    Err(SessionError::InvalidKey {
        backend: BACKEND.into(),
        key: key.to_owned(),
        reason: InvalidKeyReason::TooLong {
            max_chars: MAX_KEY_CHARS,
        },
    })
}

/// A row index for message `i` of `key`.
fn row_index(key: &str, i: usize) -> Result<u32, SessionError> {
    u32::try_from(i).map_err(|_| encode_error(key))
}

/// The `messages` of a session whose history is in the message table.
fn is_rows_marker(text: &str) -> bool {
    text.trim() == "[]"
}

/// Why a row could not be used. Display names the session, never the
/// content: a JSON error can quote what a user or the model wrote.
#[derive(Debug, thiserror::Error)]
enum RowError {
    #[error(
        "mysql: session {key:?} holds data that is not a session ({category} error at line {line}, column {column})"
    )]
    Corrupt {
        key: String,
        category: &'static str,
        line: usize,
        column: usize,
    },
    #[error("mysql: cannot encode the session {key:?}")]
    Encode { key: String },
}

fn storage(source: impl std::error::Error + Send + Sync + 'static) -> SessionError {
    SessionError::Storage {
        backend: BACKEND.into(),
        source: Box::new(source),
    }
}

fn encode_error(key: &str) -> SessionError {
    storage(RowError::Encode {
        key: key.to_owned(),
    })
}

fn parse<T: DeserializeOwned>(key: &str, text: &str) -> Result<T, SessionError> {
    serde_json::from_str(text).map_err(|err| {
        let category = match err.classify() {
            serde_json::error::Category::Io => "read",
            serde_json::error::Category::Syntax => "syntax",
            serde_json::error::Category::Data => "data",
            serde_json::error::Category::Eof => "truncation",
        };
        storage(RowError::Corrupt {
            key: key.to_owned(),
            category,
            line: err.line(),
            column: err.column(),
        })
    })
}

/// Decodes JSON read for `key`, a large history on the blocking pool.
async fn decode<T>(key: &str, text: String) -> Result<T, SessionError>
where
    T: DeserializeOwned + Send + 'static,
{
    off_task(key, text, |key, text| parse(key, &text)).await
}

/// Runs `work` on what was read for `key`: inline when that is small, else
/// on the blocking pool, so decoding a long history does not stall the
/// async workers (C7).
async fn off_task<D, T, F>(key: &str, data: D, work: F) -> Result<T, SessionError>
where
    D: ReadSize + Send + 'static,
    T: Send + 'static,
    F: FnOnce(&str, D) -> Result<T, SessionError> + Send + 'static,
{
    const INLINE: usize = 64 << 10;
    if data.read_size() <= INLINE {
        return work(key, data);
    }
    let key = key.to_owned();
    tokio::task::spawn_blocking(move || work(&key, data))
        .await
        .map_err(storage)?
}

/// How many bytes of JSON a read holds.
trait ReadSize {
    fn read_size(&self) -> usize;
}

impl ReadSize for String {
    fn read_size(&self) -> usize {
        self.len()
    }
}

impl ReadSize for Vec<String> {
    fn read_size(&self) -> usize {
        self.iter().map(String::len).sum()
    }
}

impl ReadSize for Vec<(String, Option<Vec<u8>>)> {
    fn read_size(&self) -> usize {
        self.iter().map(|(payload, _)| payload.len()).sum()
    }
}

impl SessionManager for MySqlSessions {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        Box::pin(async move {
            let mut history = self.stored_messages(key).await?.unwrap_or_default();
            self.prompt.apply(&mut history);
            Ok(history)
        })
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            check_key(key)?;
            if self.sql.messages.is_some() {
                return self.save_rows(key, messages).await;
            }
            // Encoded on the calling task, as the file store does: moving
            // the messages to the blocking pool would copy as much.
            let text = serde_json::to_string(messages).map_err(|_| encode_error(key))?;
            sqlx::query(sql(&self.sql.save_messages))
                .bind(key)
                .bind(&text)
                .execute(&self.pool)
                .await
                .map(drop)
                .map_err(storage)
        })
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
        Box::pin(async move {
            let text: Option<Option<String>> = sqlx::query_scalar(sql(&self.sql.load_tasks))
                .bind(key)
                .fetch_optional(&self.pool)
                .await
                .map_err(storage)?;
            match text.flatten() {
                Some(text) => Ok(parse::<Option<_>>(key, &text)?.unwrap_or_default()),
                None => Ok(BTreeMap::new()),
            }
        })
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            check_key(key)?;
            let text = serde_json::to_string(tasks).map_err(|_| encode_error(key))?;
            sqlx::query(sql(&self.sql.save_tasks))
                .bind(key)
                .bind(&text)
                .execute(&self.pool)
                .await
                .map(drop)
                .map_err(storage)
        })
    }

    fn profile<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<BehaviorProfile>, SessionError>> {
        Box::pin(async move {
            let row: Option<(Option<String>, Option<u32>)> =
                sqlx::query_as(sql(&self.sql.load_profile))
                    .bind(key)
                    .fetch_optional(&self.pool)
                    .await
                    .map_err(storage)?;
            let Some((Some(text), covered)) = row else {
                return Ok(None);
            };
            // Go writes `''` for a session without one.
            let covered = covered.map_or(0, |c| usize::try_from(c).unwrap_or(usize::MAX));
            Ok((!text.is_empty()).then(|| BehaviorProfile::new(text, covered)))
        })
    }

    /// Writes the profile to Go's `behavior` column, which Go reads into
    /// its prompt, and how much it has read to a column of ours. The update
    /// time stays: a profile is not activity in the session.
    fn save_profile<'a>(
        &'a self,
        key: &'a str,
        profile: &'a BehaviorProfile,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let (text, covered) = if profile.text.is_empty() {
                (None, None)
            } else {
                let covered = u32::try_from(profile.covered).unwrap_or(u32::MAX);
                (Some(profile.text.as_str()), Some(covered))
            };
            // Only for a saved session (the statement checks): a summary
            // that ends after a delete must not bring the session back.
            sqlx::query(sql(&self.sql.save_profile))
                .bind(text)
                .bind(covered)
                .bind(key)
                .execute(&self.pool)
                .await
                .map(drop)
                .map_err(storage)
        })
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(self.delete_now(key))
    }

    fn fork<'a>(
        &'a self,
        from: &'a str,
        at: usize,
        to: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(self.fork_now(from, at, to))
    }
}

impl SessionCatalog for MySqlSessions {
    fn query<'a>(
        &'a self,
        prefix: &'a str,
        query: &'a SessionQuery,
    ) -> BoxFuture<'a, Result<Vec<SessionMeta>, SessionError>> {
        Box::pin(self.query_now(prefix, query))
    }

    fn set_title<'a>(
        &'a self,
        key: &'a str,
        title: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let query = match title.filter(|t| !t.is_empty()) {
                // A title for a session not saved yet gets a row with no
                // history: listings skip it until the first save.
                Some(title) => {
                    check_key(key)?;
                    sqlx::query(sql(&self.sql.set_title)).bind(key).bind(title)
                }
                None => sqlx::query(sql(&self.sql.clear_title)).bind(key),
            };
            query.execute(&self.pool).await.map(drop).map_err(storage)
        })
    }

    fn soft_delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            self.execute_keyed(&self.sql.soft_delete, key)
                .await
                .map(drop)
        })
    }

    fn restore<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move { self.execute_keyed(&self.sql.restore, key).await.map(drop) })
    }

    fn purge_deleted_before(
        &self,
        before: SystemTime,
    ) -> BoxFuture<'_, Result<usize, SessionError>> {
        Box::pin(self.purge_now(before))
    }
}

impl fmt::Debug for MySqlSessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the pool's state says nothing about the store.
        f.debug_struct("MySqlSessions")
            .field("table", &self.sql.sessions)
            .field("message_table", &self.sql.messages)
            .field("system_prompt", &self.prompt.text())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_prefix_escapes_wildcards_and_its_escape() {
        assert_eq!(like_prefix(""), "%");
        assert_eq!(like_prefix("u1_a%b!c\\"), "u1!_a!%b!!c\\%");
    }

    #[test]
    fn covered_is_capped_by_the_branch_and_needs_a_profile() {
        let text = "likes".to_owned();
        assert_eq!(cap_covered(Some(&text), Some(9), 3), Some(3));
        assert_eq!(cap_covered(Some(&text), None, 3), Some(0));
        assert_eq!(cap_covered(None, Some(2), 3), None);
    }
}
