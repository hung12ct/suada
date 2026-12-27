//! [`MySqlSessions`]: sessions in MySQL, in the tables of Go's
//! `MySQLSessionManager`.

mod statements;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::SystemTime;

use futures_util::TryStreamExt as _;
use serde::de::DeserializeOwned;
use sqlx::mysql::{MySql, MySqlDatabaseError, MySqlPool, MySqlRow};
use sqlx::{AssertSqlSafe, Row as _, Transaction};
use suada_core::{AsyncTask, BehaviorProfile, BoxFuture, Message, SessionError, SessionManager};

use self::statements::{LIKE_ESCAPE, Sql, Statements, upsert_sql};
use crate::catalog::{SessionCatalog, SessionMeta, SessionQuery};
use crate::memory::stored_prefix;
use crate::prompt::SystemPrompt;
use crate::sql::TableName;
use crate::sql::codec::{Backend, cap_covered, from_micros, to_micros};
use crate::sql::rows::{self, RowDigest, RowRef, StoredRow};

const BACKEND: Backend = Backend("mysql");

/// The width of the key column, in characters.
const MAX_KEY_CHARS: usize = 255;

/// MySQL's "duplicate column name" and "duplicate key name" errors.
const ER_DUP_FIELDNAME: u16 = 1060;
const ER_DUP_KEYNAME: u16 = 1061;

/// Sessions in MySQL 8.0.19 or later, in the tables of
/// `MySQLSessionManager` in gopheragent, the Go library ("Go" below):
/// either library reads the sessions the other saved. It is also a
/// [`SessionCatalog`].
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
    /// The default sessions table, gopheragent's too.
    pub const DEFAULT_TABLE: &str = "agent_sessions";
    /// The default message table, gopheragent's too, for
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

    /// Keeps the sessions in `table`, so agents sharing a database each
    /// have their own.
    #[must_use]
    pub fn with_table(mut self, table: TableName) -> Self {
        self.sql = Arc::new(Statements::new(table, self.sql.messages.clone()));
        self
    }

    /// Keeps each message in its own row of `agent_messages`, as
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
    /// needs to tables an older version or gopheragent made. Safe to run
    /// every start, by several processes at once; it changes no row.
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
        BACKEND.decode_rows(key, payloads).await.map(Some)
    }

    async fn save_rows(&self, key: &str, messages: &[Message]) -> Result<(), SessionError> {
        let encoded = rows::encode(messages).map_err(|_| BACKEND.encode_error(key))?;
        let len = BACKEND.row_index(key, encoded.len())?;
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
        self.write_rows(&mut tx, key, &plan.write).await?;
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
            let mut query = sqlx::query(AssertSqlSafe(upsert_sql(table, batch.len())));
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
                let read: Vec<(String, Option<Vec<u8>>)> = sqlx::query_as(sql(&self.sql.load_rows))
                    .bind(from)
                    .fetch_all(&mut *tx)
                    .await
                    .map_err(storage)?;
                read.into_iter()
                    .map(|(payload, digest)| (payload, rows::stored_digest(digest.as_deref())))
                    .collect()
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
        BACKEND.check_len(to, MAX_KEY_CHARS)?;
        let not_found = || BACKEND.not_found(from);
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
                let text = serde_json::to_string(kept).map_err(|_| BACKEND.encode_error(to))?;
                self.save_fork_row(&mut tx, to, &text, behavior.as_deref(), covered)
                    .await?;
            } else {
                // A history in the column, branched into rows.
                let encoded = rows::encode(kept).map_err(|_| BACKEND.encode_error(to))?;
                let copied = rows::all(&encoded);
                self.replace_rows(&mut tx, to, behavior.as_deref(), covered, &copied)
                    .await?;
            }
            return tx.commit().await.map_err(storage);
        }
        let (source_rows, end) = BACKEND
            .fork_cut(from, source_rows, self.prompt.clone(), at)
            .await?;
        let covered = cap_covered(behavior.as_deref(), covered, end);
        let copied = rows::copied(&source_rows, end);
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
        let micros = to_micros(before);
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
        let text = self.sql.listings.get(query.include_deleted, query.order);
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
    rows: Vec<StoredRow>,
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
    Ok((idx, rows::stored_digest(digest)))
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

/// The `messages` of a session whose history is in the message table.
fn is_rows_marker(text: &str) -> bool {
    text.trim() == "[]"
}

/// Decodes a history in the JSON column, a large one on the blocking pool.
async fn decode<T>(key: &str, text: String) -> Result<T, SessionError>
where
    T: DeserializeOwned + Send + 'static,
{
    BACKEND
        .off_task(key, text, |key, text| BACKEND.parse(key, &text))
        .await
}

fn storage(source: impl std::error::Error + Send + Sync + 'static) -> SessionError {
    BACKEND.storage(source)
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
            BACKEND.check_len(key, MAX_KEY_CHARS)?;
            if self.sql.messages.is_some() {
                return self.save_rows(key, messages).await;
            }
            // Encoded on the calling task, as the file store does: moving
            // the messages to the blocking pool would copy as much.
            let text = serde_json::to_string(messages).map_err(|_| BACKEND.encode_error(key))?;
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
                Some(text) => Ok(BACKEND.parse::<Option<_>>(key, &text)?.unwrap_or_default()),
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
            BACKEND.check_len(key, MAX_KEY_CHARS)?;
            let text = serde_json::to_string(tasks).map_err(|_| BACKEND.encode_error(key))?;
            sqlx::query(sql(&self.sql.save_tasks))
                .bind(key)
                .bind(&text)
                .execute(&self.pool)
                .await
                .map(drop)
                .map_err(storage)
        })
    }

    fn finish_async_task<'a>(
        &'a self,
        key: &'a str,
        task: &'a AsyncTask,
    ) -> BoxFuture<'a, Result<bool, SessionError>> {
        Box::pin(async move {
            let mut tx = self.begin().await?;
            let stored: Option<Option<String>> = sqlx::query_scalar(sql(&self.sql.lock_tasks))
                .bind(key)
                .fetch_optional(&mut *tx)
                .await
                .map_err(storage)?;
            let Some(stored) = stored.flatten() else {
                return Ok(false);
            };
            let mut tasks = BACKEND
                .parse::<Option<BTreeMap<_, _>>>(key, &stored)?
                .unwrap_or_default();
            if !task.finish_in(&mut tasks) {
                return Ok(false);
            }
            let text = serde_json::to_string(&tasks).map_err(|_| BACKEND.encode_error(key))?;
            sqlx::query(sql(&self.sql.update_tasks))
                .bind(&text)
                .bind(key)
                .execute(&mut *tx)
                .await
                .map_err(storage)?;
            tx.commit().await.map_err(storage)?;
            Ok(true)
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
                    BACKEND.check_len(key, MAX_KEY_CHARS)?;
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
}
