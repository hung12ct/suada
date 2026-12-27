//! [`SqlSessions`]: sessions in Postgres or `SQLite`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::SystemTime;

use sqlx::{Pool, Transaction};
use suada_core::{
    AsyncTask, BehaviorProfile, BoxFuture, InvalidKeyReason, Message, SessionError, SessionManager,
};

use super::codec::{Backend, cap_covered, from_micros, to_micros};
use super::dialect::{Dialect, Param};
use super::rows::{self, Planner, RowRef, StoredRow};
use super::schema::{SchemaObject, Statements};
use super::{Sql, TableName};
use crate::catalog::{SessionCatalog, SessionMeta, SessionQuery};
use crate::clock::Clock;
use crate::prompt::SystemPrompt;

/// A database [`SqlSessions`] runs on: `sqlx::Postgres` (feature
/// `postgres`) or `sqlx::Sqlite` (feature `sqlite`). Sealed, and what it
/// extends is not part of the public API.
pub trait SqlBackend: Dialect {}

#[cfg(feature = "postgres")]
impl SqlBackend for sqlx::Postgres {}
#[cfg(feature = "sqlite")]
impl SqlBackend for sqlx::Sqlite {}

/// [`SqlSessions`] in Postgres 11 or later.
///
/// Histories are in `JSON` columns and times are `TIMESTAMPTZ`, from the
/// server's clock. Saving under a key over 255 characters, or one holding a
/// NUL (which Postgres text cannot), fails with
/// [`SessionError::InvalidKey`]; a title or profile holding one fails to
/// save. The tables are found through the connection's `search_path`.
///
/// This crate builds `sqlx` without TLS: to connect with it, enable one of
/// `sqlx`'s `tls-*` features in your own `sqlx` dependency (of the same
/// version).
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use suada_core::{Message, SessionManager};
/// use suada_history::PostgresSessions;
///
/// let pool = sqlx::PgPool::connect("postgres://app@localhost/app").await?;
/// let store = PostgresSessions::new(pool).with_system_prompt("You are terse.");
/// store.migrate().await?;
/// store.save_history("user-1:a", &[Message::user("hi")]).await?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "postgres")]
pub type PostgresSessions = SqlSessions<sqlx::Postgres>;

/// [`SqlSessions`] in `SQLite` 3.24 or later (this crate builds a current
/// one in).
///
/// `SQLite` takes one writer at a time: a save waits for another up to the
/// connection's `busy_timeout` (5 s by `sqlx`'s default), then fails. In
/// `WAL` journal mode reads do not wait on a write. The connections of a
/// `sqlite::memory:` pool share a database whose locks `busy_timeout` does
/// not wait for, and which is gone with the last of them: give such a pool
/// one connection that never times out. The database must be in UTF-8, as
/// it is by default.
///
/// ```
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePool};
/// use suada_core::{Message, SessionManager};
/// use suada_history::SqliteSessions;
///
/// # let path = std::env::temp_dir().join(format!("suada-doc-{}.db", std::process::id()));
/// let options = SqliteConnectOptions::new()
///     .filename(&path)
///     .create_if_missing(true)
///     .journal_mode(SqliteJournalMode::Wal);
/// let store = SqliteSessions::new(SqlitePool::connect_with(options).await?);
/// store.migrate().await?;
/// store.save_history("user-1:a", &[Message::user("hi")]).await?;
/// assert_eq!(store.history("user-1:a").await?.len(), 1);
/// # store.pool().close().await;
/// # std::fs::remove_file(path)?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "sqlite")]
pub type SqliteSessions = SqlSessions<sqlx::Sqlite>;

/// Sessions in a SQL database, by its alias: `PostgresSessions` (feature
/// `postgres`) or `SqliteSessions` (feature `sqlite`). It is also a
/// [`SessionCatalog`]. (MySQL has a store of its own, `MySqlSessions`, on
/// the tables of the Go library gopheragent.)
///
/// A session is a row of `agent_sessions`, and each of its messages a row
/// of `agent_messages`. A save sends and writes only the messages that
/// changed, which for an agent is the turn just taken; it still encodes and
/// digests the whole history, and reads each stored message's digest.
///
/// Run [`migrate`](Self::migrate) once before use: it creates the tables.
///
/// Every call reads the database, so stores in several processes share the
/// sessions and see each other's writes. Each write is one statement or one
/// transaction: a failure, or a future dropped part way, leaves the old
/// session or the new one.
///
/// Keys compare, match prefixes and order as bytes. A key the database
/// cannot hold names a session never saved: it reads as one, and saving
/// under it fails with [`SessionError::InvalidKey`]. A title or tasks set
/// before a session's first save are kept, and listed once it is saved. The
/// [system prompt](Self::with_system_prompt) works as in
/// [`InMemorySessions`](crate::InMemorySessions). Reading a stored message
/// that is not one fails.
///
/// Saves encode the history on the calling task (as the file store does);
/// reads decode one over 64 KiB on the blocking pool.
pub struct SqlSessions<DB: SqlBackend> {
    pool: Pool<DB>,
    sql: Arc<Statements<DB>>,
    /// The save times, where the database's clock is too coarse.
    clock: Arc<Clock>,
    prompt: SystemPrompt,
}

impl<DB: SqlBackend> Clone for SqlSessions<DB> {
    // By hand: a derive would ask that the database type be `Clone`.
    fn clone(&self) -> Self {
        Self {
            pool: self.pool.clone(),
            sql: Arc::clone(&self.sql),
            clock: Arc::clone(&self.clock),
            prompt: self.prompt.clone(),
        }
    }
}

impl<DB: SqlBackend> SqlSessions<DB> {
    /// The default sessions table.
    pub const DEFAULT_TABLE: &str = "agent_sessions";
    /// The default message table.
    pub const DEFAULT_MESSAGE_TABLE: &str = "agent_messages";

    /// A store of the sessions in `agent_sessions` and `agent_messages`.
    /// Nothing is read until a call needs it.
    pub fn new(pool: Pool<DB>) -> Self {
        Self {
            pool,
            sql: Arc::new(Statements::new(
                TableName::from_static(Self::DEFAULT_TABLE),
                TableName::from_static(Self::DEFAULT_MESSAGE_TABLE),
            )),
            clock: Arc::default(),
            prompt: SystemPrompt::default(),
        }
    }

    /// Keeps the sessions in `sessions` and their messages in `messages`,
    /// so agents sharing a database each have their own. Set together: two
    /// stores sharing one of the tables would mix their sessions. The names
    /// must differ, or [`migrate`](Self::migrate) fails.
    #[must_use]
    pub fn with_tables(mut self, sessions: TableName, messages: TableName) -> Self {
        self.sql = Arc::new(Statements::new(sessions, messages));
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
    pub fn pool(&self) -> &Pool<DB> {
        &self.pool
    }

    /// Creates the tables and indexes that do not exist. Safe to run every
    /// start, by several processes at once: with nothing missing it only
    /// looks, and takes no lock a save would wait for.
    ///
    /// # Errors
    ///
    /// [`SessionError::Storage`] when a statement fails, the user lacking
    /// the privilege to create tables for one, and when both tables have
    /// the same name.
    pub async fn migrate(&self) -> Result<(), SessionError> {
        let sql = &self.sql;
        // SQLite's names ignore case.
        if sql
            .sessions
            .as_str()
            .eq_ignore_ascii_case(sql.messages.as_str())
        {
            return Err(backend::<DB>().storage(SameTable(sql.sessions.clone())));
        }
        let schema = sql.schema();
        let mut conn = self.pool.acquire().await.map_err(storage::<DB>)?;
        let mut missing = false;
        for object in &schema {
            missing = missing || !exists::<DB>(&mut conn, object).await?;
        }
        drop(conn);
        if !missing {
            return Ok(());
        }
        let mut tx = self.begin(DB::BEGIN).await?;
        if let Some(lock) = DB::LOCK_MIGRATION {
            self.execute(&mut tx, &lock.into(), &[]).await?;
        }
        for object in &schema {
            // Again: another process may have made it before the lock.
            if !exists::<DB>(&mut tx, object).await? {
                self.execute(&mut tx, &object.create, &[]).await?;
            }
        }
        commit(tx).await
    }

    /// Starts a transaction. Not on a task of its own, as `MySqlSessions`
    /// must: `sqlx` 0.9.1 rolls back one dropped part way on Postgres and
    /// `SQLite`.
    async fn begin(
        &self,
        statement: &'static str,
    ) -> Result<Transaction<'static, DB>, SessionError> {
        self.pool.begin_with(statement).await.map_err(storage::<DB>)
    }

    async fn execute(
        &self,
        tx: &mut Transaction<'static, DB>,
        sql: &Sql,
        params: &[Param<'_>],
    ) -> Result<u64, SessionError> {
        DB::execute(tx, sql, params).await.map_err(storage::<DB>)
    }

    /// Runs one statement that writes, in a transaction: alone it would run
    /// at the server's default isolation, and a stricter one than
    /// [`Dialect::BEGIN`] fails it when another write gets there first.
    async fn write(&self, sql: &Sql, params: &[Param<'_>]) -> Result<(), SessionError> {
        let mut tx = self.begin(DB::BEGIN).await?;
        self.execute(&mut tx, sql, params).await?;
        commit(tx).await
    }

    /// What `read` makes of each row `sql` returns.
    async fn fetch<T: Send>(
        &self,
        sql: &Sql,
        params: &[Param<'_>],
        read: fn(&DB::Row) -> sqlx::Result<T>,
    ) -> Result<Vec<T>, SessionError> {
        let mut conn = self.pool.acquire().await.map_err(storage::<DB>)?;
        fetch::<DB, T>(&mut conn, sql, params, read).await
    }

    /// `params`, and the time now if the statement takes it as a parameter.
    /// Called once the write lock is held, so times order as saves do.
    fn stamped<'p>(&self, params: &[Param<'p>]) -> Vec<Param<'p>> {
        let now = DB::BINDS_NOW.then(|| Param::Int(to_micros(self.clock.now_micros())));
        params.iter().copied().chain(now).collect()
    }

    async fn save_now(&self, key: &str, messages: &[Message]) -> Result<(), SessionError> {
        let encoded = rows::encode(messages).map_err(|_| backend::<DB>().encode_error(key))?;
        let len = backend::<DB>().row_index(key, encoded.len())?.into();
        let mut tx = self.begin(DB::BEGIN).await?;
        // Locks the session row first, as every writer does.
        let params = self.stamped(&[Param::Text(key), Param::Int(len)]);
        self.execute(&mut tx, &self.sql.save_session, &params)
            .await?;
        let mut planner = Planner::new(&encoded);
        DB::each(
            &mut tx,
            &self.sql.load_digests,
            &[Param::Text(key)],
            |row| {
                let idx = DB::int(row, 0)?.and_then(|i| u32::try_from(i).ok());
                planner.see(idx.unwrap_or(u32::MAX), DB::digest(row, 1)?);
                Ok(())
            },
        )
        .await
        .map_err(storage::<DB>)?;
        let plan = planner.finish();
        self.write_messages(&mut tx, key, &plan.write).await?;
        if plan.truncate {
            let params = [Param::Text(key), Param::Int(len)];
            self.execute(&mut tx, &self.sql.truncate, &params).await?;
        }
        commit(tx).await
    }

    /// Upserts `rows` of `key`, a few statements of many rows each.
    async fn write_messages(
        &self,
        tx: &mut Transaction<'static, DB>,
        key: &str,
        rows: &[RowRef<'_>],
    ) -> Result<(), SessionError> {
        let mut params = Vec::new();
        for batch in rows::batches(rows, |row| row.payload.len()) {
            params.clear();
            params.push(Param::Text(key));
            for row in batch {
                params.extend([
                    Param::Int(row.idx.into()),
                    Param::Text(row.payload),
                    Param::MaybeBytes(row.digest.as_ref().map(<[u8; 16]>::as_slice)),
                ]);
            }
            let sql = self.sql.upsert_messages(batch.len());
            self.execute(tx, &sql, &params).await?;
        }
        Ok(())
    }

    /// What a fork of `from` copies, its row and messages from one
    /// snapshot; `None` when it is not saved.
    async fn fork_source(&self, from: &str) -> Result<Option<ForkSource>, SessionError> {
        let mut tx = self.begin(DB::BEGIN_SNAPSHOT).await?;
        let key = [Param::Text(from)];
        let session = fetch::<DB, _>(&mut tx, &self.sql.load_fork_source, &key, |row| {
            profile_columns::<DB>(row)
        })
        .await?
        .pop();
        let Some((behavior, covered)) = session else {
            commit(tx).await?;
            return Ok(None);
        };
        let rows = fetch::<DB, _>(&mut tx, &self.sql.load_rows, &key, |row| {
            Ok((payload::<DB>(row)?, DB::digest(row, 1)?))
        })
        .await?;
        commit(tx).await?;
        Ok(Some(ForkSource {
            behavior,
            covered,
            rows,
        }))
    }

    /// Branches `from` into `to`: the source read from one snapshot, then
    /// the branch written whole in one transaction.
    async fn fork_now(&self, from: &str, at: usize, to: &str) -> Result<(), SessionError> {
        check_key::<DB>(to)?;
        if !holds::<DB>(from) {
            return Err(backend::<DB>().not_found(from));
        }
        let ForkSource {
            behavior,
            covered,
            rows,
        } = self
            .fork_source(from)
            .await?
            .ok_or_else(|| backend::<DB>().not_found(from))?;
        let (source, end) = backend::<DB>()
            .fork_cut(from, rows, self.prompt.clone(), at)
            .await?;
        let covered = cap_covered(behavior.as_deref(), covered, end);
        let copied = rows::copied(&source, end);
        let mut tx = self.begin(DB::BEGIN).await?;
        let params = self.stamped(&[
            Param::Text(to),
            Param::Int(backend::<DB>().row_index(to, end)?.into()),
            Param::MaybeText(behavior.as_deref()),
            Param::MaybeInt(covered.map(Into::into)),
        ]);
        self.execute(&mut tx, &self.sql.save_fork, &params).await?;
        self.execute(&mut tx, &self.sql.delete_messages, &[Param::Text(to)])
            .await?;
        self.write_messages(&mut tx, to, &copied).await?;
        commit(tx).await
    }

    async fn delete_now(&self, key: &str) -> Result<(), SessionError> {
        if !holds::<DB>(key) {
            return Ok(());
        }
        let mut tx = self.begin(DB::BEGIN).await?;
        let key = [Param::Text(key)];
        let locked = fetch::<DB, _>(&mut tx, &self.sql.lock_session, &key, |_| Ok(())).await?;
        // No row, no messages. Going on would delete, with no lock held,
        // those of a save that commits meanwhile, and deadlock with the next.
        if !locked.is_empty() {
            self.execute(&mut tx, &self.sql.delete_messages, &key)
                .await?;
            self.execute(&mut tx, &self.sql.delete_session, &key)
                .await?;
        }
        commit(tx).await
    }

    /// A batch at a time, each in a transaction, so saves wait for one batch
    /// at most. Dropped part way, it has purged some sessions, each whole.
    async fn purge_now(&self, before: SystemTime) -> Result<usize, SessionError> {
        // The year 2255: past it a Postgres interval loses microseconds.
        const LATEST: i64 = 1 << 53;
        let before = [
            Param::Int(to_micros(before).min(LATEST)),
            Param::Int(PURGE_BATCH),
        ];
        let mut purged = 0;
        loop {
            let mut tx = self.begin(DB::BEGIN).await?;
            let keys = fetch::<DB, _>(&mut tx, &self.sql.lock_purgeable, &before, |row| {
                payload::<DB>(row)
            })
            .await?;
            if keys.is_empty() {
                commit(tx).await?;
                return Ok(purged);
            }
            let params: Vec<_> = keys.iter().map(|key| Param::Text(key)).collect();
            for sql in self.sql.delete_many(keys.len()) {
                self.execute(&mut tx, &sql, &params).await?;
            }
            commit(tx).await?;
            purged += keys.len();
        }
    }

    async fn query_now(
        &self,
        prefix: &str,
        query: &SessionQuery,
    ) -> Result<Vec<SessionMeta>, SessionError> {
        if !DB::TEXT_HOLDS_NUL && prefix.contains('\0') {
            return Ok(Vec::new());
        }
        let offset = i64::try_from(query.offset).unwrap_or(i64::MAX);
        // All of them: the most whose sum with the offset is still one.
        let all = i64::MAX - offset;
        let limit = query
            .limit
            .map_or(all, |l| i64::try_from(l).unwrap_or(all).min(all));
        let end = prefix_end(prefix);
        let listings = match end {
            Some(_) => &self.sql.prefixed,
            None => &self.sql.listings,
        };
        let text = listings.get(query.include_deleted, query.order);
        let mut params = vec![Param::Text(prefix), Param::Int(limit), Param::Int(offset)];
        params.extend(end.as_deref().map(Param::Text));
        self.fetch(text, &params, |row| {
            let mut meta = SessionMeta::new(DB::text(row, 0)?.unwrap_or_default());
            meta.updated_at = DB::int(row, 1)?.map(from_micros);
            meta.deleted_at = DB::int(row, 2)?.map(from_micros);
            meta.title = DB::text(row, 3)?;
            let count = DB::int(row, 4)?.unwrap_or_default();
            meta.message_count = usize::try_from(count).unwrap_or_default();
            Ok(meta)
        })
        .await
    }
}

/// The most sessions one transaction of a purge deletes.
const PURGE_BATCH: i64 = 500;

/// Both tables were given one name.
#[derive(Debug, thiserror::Error)]
#[error("sessions and messages need a table each, both are {0}")]
struct SameTable(TableName);

/// Where the keys starting with `prefix` end, in byte order: the least text
/// above them all. `None` when nothing is (an empty prefix), so that every
/// key from `prefix` on starts with it.
fn prefix_end(prefix: &str) -> Option<String> {
    let head = prefix.trim_end_matches(char::MAX);
    let last = head.chars().next_back()?;
    // Stepping a `char` range skips the surrogates.
    let next = (last..=char::MAX).nth(1)?;
    let mut end = head.to_owned();
    end.pop();
    end.push(next);
    Some(end)
}

/// What a fork copies.
struct ForkSource {
    behavior: Option<String>,
    covered: Option<u32>,
    rows: Vec<StoredRow>,
}

/// What `read` makes of each row `sql` returns.
async fn fetch<DB: Dialect, T: Send>(
    conn: &mut DB::Connection,
    sql: &Sql,
    params: &[Param<'_>],
    read: fn(&DB::Row) -> sqlx::Result<T>,
) -> Result<Vec<T>, SessionError> {
    let mut out = Vec::new();
    DB::each(conn, sql, params, |row| {
        out.push(read(row)?);
        Ok(())
    })
    .await
    .map_err(storage::<DB>)?;
    Ok(out)
}

async fn exists<DB: Dialect>(
    conn: &mut DB::Connection,
    object: &SchemaObject,
) -> Result<bool, SessionError> {
    let found = fetch::<DB, _>(conn, &object.find, &[], |_| Ok(())).await?;
    Ok(!found.is_empty())
}

fn backend<DB: Dialect>() -> Backend {
    Backend(DB::BACKEND)
}

fn storage<DB: Dialect>(source: sqlx::Error) -> SessionError {
    backend::<DB>().storage(source)
}

async fn commit<DB: Dialect>(tx: Transaction<'static, DB>) -> Result<(), SessionError> {
    tx.commit().await.map_err(storage::<DB>)
}

/// Refuses a key the database cannot hold.
fn check_key<DB: Dialect>(key: &str) -> Result<(), SessionError> {
    if !DB::TEXT_HOLDS_NUL && key.contains('\0') {
        let reason = InvalidKeyReason::ForbiddenCharacter('\0');
        return Err(backend::<DB>().invalid_key(key, reason));
    }
    DB::MAX_KEY_CHARS.map_or(Ok(()), |max| backend::<DB>().check_len(key, max))
}

/// Whether the database could hold a session `key`: one it cannot was never
/// saved.
fn holds<DB: Dialect>(key: &str) -> bool {
    check_key::<DB>(key).is_ok()
}

/// A row's first column, a text that is never `NULL`.
fn payload<DB: Dialect>(row: &DB::Row) -> sqlx::Result<String> {
    DB::text(row, 0).map(Option::unwrap_or_default)
}

/// The profile in a row's first two columns, and how much it has read.
fn profile_columns<DB: Dialect>(row: &DB::Row) -> sqlx::Result<(Option<String>, Option<u32>)> {
    let covered = DB::int(row, 1)?.map(|c| u32::try_from(c).unwrap_or(u32::MAX));
    Ok((DB::text(row, 0)?, covered))
}

impl<DB: SqlBackend> SessionManager for SqlSessions<DB> {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        Box::pin(async move {
            let mut history = Vec::new();
            if holds::<DB>(key) {
                let payloads = self
                    .fetch(&self.sql.load_messages, &[Param::Text(key)], payload::<DB>)
                    .await?;
                history = backend::<DB>().decode_rows(key, payloads).await?;
            }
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
            check_key::<DB>(key)?;
            self.save_now(key, messages).await
        })
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
        Box::pin(async move {
            if !holds::<DB>(key) {
                return Ok(BTreeMap::new());
            }
            let text = self
                .fetch(&self.sql.load_tasks, &[Param::Text(key)], |row| {
                    DB::text(row, 0)
                })
                .await?
                .pop();
            match text.flatten() {
                Some(text) => backend::<DB>().parse(key, &text),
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
            check_key::<DB>(key)?;
            let text =
                serde_json::to_string(tasks).map_err(|_| backend::<DB>().encode_error(key))?;
            let params = [Param::Text(key), Param::Text(&text)];
            self.write(&self.sql.save_tasks, &params).await
        })
    }

    fn finish_async_task<'a>(
        &'a self,
        key: &'a str,
        task: &'a AsyncTask,
    ) -> BoxFuture<'a, Result<bool, SessionError>> {
        Box::pin(async move {
            if !holds::<DB>(key) {
                return Ok(false);
            }
            let mut tx = self.begin(DB::BEGIN).await?;
            let stored =
                fetch::<DB, _>(&mut tx, &self.sql.lock_tasks, &[Param::Text(key)], |row| {
                    DB::text(row, 0)
                })
                .await?
                .pop()
                .flatten();
            let Some(stored) = stored else {
                return Ok(false);
            };
            let mut tasks = backend::<DB>().parse(key, &stored)?;
            if !task.finish_in(&mut tasks) {
                return Ok(false);
            }
            let text =
                serde_json::to_string(&tasks).map_err(|_| backend::<DB>().encode_error(key))?;
            let params = [Param::Text(key), Param::Text(&text)];
            self.execute(&mut tx, &self.sql.update_tasks, &params)
                .await?;
            commit(tx).await?;
            Ok(true)
        })
    }

    fn profile<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<BehaviorProfile>, SessionError>> {
        Box::pin(async move {
            if !holds::<DB>(key) {
                return Ok(None);
            }
            let row = self
                .fetch(&self.sql.load_profile, &[Param::Text(key)], |row| {
                    profile_columns::<DB>(row)
                })
                .await?
                .pop();
            Ok(row.and_then(|(text, covered)| {
                let covered = covered.map_or(0, |c| usize::try_from(c).unwrap_or(usize::MAX));
                text.map(|text| BehaviorProfile::new(text, covered))
            }))
        })
    }

    fn save_profile<'a>(
        &'a self,
        key: &'a str,
        profile: &'a BehaviorProfile,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            if !holds::<DB>(key) {
                return Ok(());
            }
            // An empty profile is none, as in the other stores.
            let text = Some(profile.text.as_str()).filter(|t| !t.is_empty());
            let covered = text.map(|_| i64::try_from(profile.covered).unwrap_or(i64::MAX));
            let params = [
                Param::Text(key),
                Param::MaybeText(text),
                Param::MaybeInt(covered),
            ];
            // Only for a saved session (the statement checks): a summary
            // that ends after a delete must not bring the session back.
            self.write(&self.sql.save_profile, &params).await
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

impl<DB: SqlBackend> SessionCatalog for SqlSessions<DB> {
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
            match title.filter(|t| !t.is_empty()) {
                Some(title) => {
                    check_key::<DB>(key)?;
                    let params = [Param::Text(key), Param::Text(title)];
                    self.write(&self.sql.set_title, &params).await
                }
                None if holds::<DB>(key) => {
                    self.write(&self.sql.clear_title, &[Param::Text(key)]).await
                }
                None => Ok(()),
            }
        })
    }

    fn soft_delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            if !holds::<DB>(key) {
                return Ok(());
            }
            let mut tx = self.begin(DB::BEGIN).await?;
            let params = self.stamped(&[Param::Text(key)]);
            self.execute(&mut tx, &self.sql.soft_delete, &params)
                .await?;
            commit(tx).await
        })
    }

    fn restore<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            if !holds::<DB>(key) {
                return Ok(());
            }
            self.write(&self.sql.restore, &[Param::Text(key)]).await
        })
    }

    fn purge_deleted_before(
        &self,
        before: SystemTime,
    ) -> BoxFuture<'_, Result<usize, SessionError>> {
        Box::pin(self.purge_now(before))
    }
}

impl<DB: SqlBackend> fmt::Debug for SqlSessions<DB> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the pool's state says nothing about the store.
        f.debug_struct("SqlSessions")
            .field("backend", &DB::BACKEND)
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
    fn a_prefix_ends_at_the_next_text_after_its_keys() {
        assert_eq!(prefix_end("user-1:").as_deref(), Some("user-1;"));
        assert_eq!(prefix_end("bó").as_deref(), Some("bô"));
        // Past the surrogates, which no `char` is.
        assert_eq!(prefix_end("a\u{D7FF}").as_deref(), Some("a\u{E000}"));
        // Nothing follows the last character: the one before it steps.
        assert_eq!(prefix_end("a\u{10FFFF}").as_deref(), Some("b"));
        assert_eq!(prefix_end("\u{10FFFF}"), None);
        assert_eq!(prefix_end(""), None);
    }
}
