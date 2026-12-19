//! What differs between the databases a [`SqlSessions`](super::SqlSessions)
//! runs on: how a transaction starts, a few expressions, and how `sqlx`
//! binds and reads a value.
//!
//! The traits and [`Param`] are `pub` in a private module: they seal
//! [`SqlBackend`](super::SqlBackend), and are no part of the public API.

use std::future::Future;

use futures_util::TryStreamExt as _;
use sqlx::query::Query;
use sqlx::{AssertSqlSafe, Database, Row as _};

use super::rows::{RowDigest, stored_digest};
use super::{Sql, TableName};

/// A value to bind. The variant gives its type, `None` included: Postgres
/// types a parameter before it sees the value.
#[derive(Debug, Clone, Copy)]
pub enum Param<'a> {
    Text(&'a str),
    MaybeText(Option<&'a str>),
    Int(i64),
    MaybeInt(Option<i64>),
    MaybeBytes(Option<&'a [u8]>),
}

/// The SQL that differs. Both databases take `$1` placeholders, `ON
/// CONFLICT` upserts with `excluded`, and partial indexes.
#[doc(hidden)]
pub trait Dialect: Database + Io {
    /// The store's name, as its errors carry it.
    const BACKEND: &'static str;
    /// Starts a writing transaction.
    const BEGIN: &'static str;
    /// Starts a transaction whose reads all see one snapshot.
    const BEGIN_SNAPSHOT: &'static str;
    /// Run first by a migration, in its transaction: concurrent ones wait.
    const LOCK_MIGRATION: Option<&'static str>;
    /// Ends a `SELECT` that locks the rows it returns.
    const FOR_UPDATE: &'static str;
    /// The longest session key, in characters.
    const MAX_KEY_CHARS: Option<usize>;
    /// Whether text may hold a NUL.
    const TEXT_HOLDS_NUL: bool;
    /// Column types: a key (compared as bytes), a 64-bit integer, JSON kept
    /// as sent, bytes, a time.
    const KEY: &'static str;
    const INT: &'static str;
    const JSON: &'static str;
    const BYTES: &'static str;
    const TIME: &'static str;
    /// Follows a placeholder bound to JSON text.
    const AS_JSON: &'static str;
    /// Whether [`now`](Self::now) is a parameter, the store's clock, rather
    /// than the server's.
    const BINDS_NOW: bool;

    /// The time the expression is evaluated, after any lock wait; parameter
    /// `n` where [`BINDS_NOW`](Self::BINDS_NOW).
    fn now(n: usize) -> String;
    /// Time `column` as microseconds since the Unix epoch.
    fn micros(column: &str) -> String;
    /// Parameter `n`, such microseconds, as a time.
    fn time(n: usize) -> String;
    /// Returns a row if the table exists, as an unqualified name finds it.
    fn find_table(table: &TableName) -> String;
    /// Returns a row if `table` has the index `index`.
    fn find_index(table: &TableName, index: &str) -> String;
}

/// Running a statement, and reading its columns.
#[doc(hidden)]
pub trait Io: Database {
    /// Runs `sql`; how many rows it changed.
    fn execute<'a>(
        conn: &'a mut Self::Connection,
        sql: &'a Sql,
        params: &'a [Param<'a>],
    ) -> impl Future<Output = sqlx::Result<u64>> + Send + 'a;

    /// Hands `read` each row `sql` returns, as it arrives.
    fn each<'a>(
        conn: &'a mut Self::Connection,
        sql: &'a Sql,
        params: &'a [Param<'a>],
        read: impl FnMut(&Self::Row) -> sqlx::Result<()> + Send + 'a,
    ) -> impl Future<Output = sqlx::Result<()>> + Send + 'a;

    fn text(row: &Self::Row, i: usize) -> sqlx::Result<Option<String>>;
    fn int(row: &Self::Row, i: usize) -> sqlx::Result<Option<i64>>;
    fn digest(row: &Self::Row, i: usize) -> sqlx::Result<Option<RowDigest>>;
}

/// [`Io`] for a database: the same calls for each, as `sqlx`'s bounds for
/// doing it once for any would fill more than this.
macro_rules! impl_io {
    ($feature:literal, $Db:ty) => {
        #[cfg(feature = $feature)]
        const _: () = {
            fn bound<'a>(
                sql: &Sql,
                params: &'a [Param<'a>],
            ) -> Query<'a, $Db, <$Db as Database>::Arguments> {
                let query = sqlx::query(AssertSqlSafe(Sql::clone(sql)));
                params.iter().fold(query, |query, param| match *param {
                    Param::Text(v) => query.bind(v),
                    Param::MaybeText(v) => query.bind(v),
                    Param::Int(v) => query.bind(v),
                    Param::MaybeInt(v) => query.bind(v),
                    Param::MaybeBytes(v) => query.bind(v),
                })
            }

            impl Io for $Db {
                async fn execute<'a>(
                    conn: &'a mut Self::Connection,
                    sql: &'a Sql,
                    params: &'a [Param<'a>],
                ) -> sqlx::Result<u64> {
                    let done = bound(sql, params).execute(conn).await?;
                    Ok(done.rows_affected())
                }

                async fn each<'a>(
                    conn: &'a mut Self::Connection,
                    sql: &'a Sql,
                    params: &'a [Param<'a>],
                    mut read: impl FnMut(&Self::Row) -> sqlx::Result<()> + Send + 'a,
                ) -> sqlx::Result<()> {
                    let mut rows = bound(sql, params).fetch(conn);
                    while let Some(row) = rows.try_next().await? {
                        read(&row)?;
                    }
                    Ok(())
                }

                fn text(row: &Self::Row, i: usize) -> sqlx::Result<Option<String>> {
                    row.try_get(i)
                }

                fn int(row: &Self::Row, i: usize) -> sqlx::Result<Option<i64>> {
                    row.try_get(i)
                }

                fn digest(row: &Self::Row, i: usize) -> sqlx::Result<Option<RowDigest>> {
                    row.try_get(i).map(stored_digest)
                }
            }
        };
    };
}

impl_io!("postgres", sqlx::Postgres);
impl_io!("sqlite", sqlx::Sqlite);

#[cfg(feature = "postgres")]
impl Dialect for sqlx::Postgres {
    const BACKEND: &'static str = "postgres";
    // Whatever the server's default: a save waiting on another's lock goes
    // on from what that one left, where the stricter levels fail it.
    const BEGIN: &'static str = "BEGIN ISOLATION LEVEL READ COMMITTED";
    const BEGIN_SNAPSHOT: &'static str = "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY";
    // Two migrations would both find a table missing. Any number not used
    // for another lock: "suada" in ASCII.
    const LOCK_MIGRATION: Option<&'static str> = Some("SELECT pg_advisory_xact_lock(495874565217)");
    const FOR_UPDATE: &'static str = " FOR UPDATE";
    // The key's index holds up to 2704 bytes a row.
    const MAX_KEY_CHARS: Option<usize> = Some(255);
    const TEXT_HOLDS_NUL: bool = false;
    const KEY: &'static str = "TEXT COLLATE \"C\"";
    const INT: &'static str = "BIGINT";
    // Not JSONB, which refuses `\u0000` in a string.
    const JSON: &'static str = "JSON";
    const BYTES: &'static str = "BYTEA";
    const TIME: &'static str = "TIMESTAMPTZ";
    const AS_JSON: &'static str = "::json";
    const BINDS_NOW: bool = false;

    fn now(_: usize) -> String {
        // Not `now()`: that is the transaction's start, before any wait.
        "clock_timestamp()".to_owned()
    }

    fn micros(column: &str) -> String {
        format!("CAST(EXTRACT(EPOCH FROM {column}) * 1000000 AS BIGINT)")
    }

    fn time(n: usize) -> String {
        format!("to_timestamp(0) + ${n} * INTERVAL '1 microsecond'")
    }

    fn find_table(table: &TableName) -> String {
        // From `pg_class`: alone, `to_regclass` may answer from a cache that
        // predates the migration lock. Locking a table to read it renews it.
        format!("SELECT 1 FROM pg_class WHERE oid = to_regclass('\"{table}\"')")
    }

    fn find_index(table: &TableName, index: &str) -> String {
        format!(
            "SELECT 1 FROM pg_index JOIN pg_class ON pg_class.oid = indexrelid \
             WHERE indrelid = to_regclass('\"{table}\"') AND relname = '{index}'"
        )
    }
}

#[cfg(feature = "sqlite")]
impl Dialect for sqlx::Sqlite {
    const BACKEND: &'static str = "sqlite";
    // Takes the write lock first: a transaction that reads and then writes
    // fails at once when another wrote in between, without waiting.
    const BEGIN: &'static str = "BEGIN IMMEDIATE";
    const BEGIN_SNAPSHOT: &'static str = "BEGIN";
    const LOCK_MIGRATION: Option<&'static str> = None;
    const FOR_UPDATE: &'static str = "";
    const MAX_KEY_CHARS: Option<usize> = None;
    const TEXT_HOLDS_NUL: bool = true;
    const KEY: &'static str = "TEXT";
    const INT: &'static str = "INTEGER";
    const JSON: &'static str = "TEXT";
    const BYTES: &'static str = "BLOB";
    const TIME: &'static str = "INTEGER";
    const AS_JSON: &'static str = "";
    // SQLite's own clock counts milliseconds.
    const BINDS_NOW: bool = true;

    fn now(n: usize) -> String {
        format!("${n}")
    }

    fn micros(column: &str) -> String {
        column.to_owned()
    }

    fn time(n: usize) -> String {
        format!("${n}")
    }

    fn find_table(table: &TableName) -> String {
        format!(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = '{table}' COLLATE NOCASE"
        )
    }

    fn find_index(table: &TableName, index: &str) -> String {
        format!(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = '{index}' COLLATE NOCASE \
             AND tbl_name = '{table}' COLLATE NOCASE"
        )
    }
}
