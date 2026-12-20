//! The SQL a [`SqlSessions`](super::SqlSessions) runs, written once for its
//! tables.
//!
//! A session is a row of `T`, each of its messages a row of `M`.
//! `message_count` is `NULL` until the first save: such a row holds a title
//! or tasks set before it. Only a save or a fork sets `updated_at`.
//! `payload_digest` is of `payload`: to change a payload by hand, set it to
//! `NULL`.

use std::marker::PhantomData;

use super::dialect::Dialect;
use super::rows::digest;
use super::{Listings, Order, Sql, TableName};

/// The statements, by what they do. `key` is `$1` in each that takes one.
#[derive(Debug)]
pub(crate) struct Statements<DB> {
    pub(crate) sessions: TableName,
    pub(crate) messages: TableName,
    /// The payload of every message of `key`, in order.
    pub(crate) load_messages: Sql,
    /// The same with each digest.
    pub(crate) load_rows: Sql,
    /// The index and digest of every message of `key`.
    pub(crate) load_digests: Sql,
    /// Upserts `key`'s row, locking it: count `$2`, saved now (`$3`).
    pub(crate) save_session: Sql,
    /// Deletes the messages of `key` from index `$2` on.
    pub(crate) truncate: Sql,
    pub(crate) load_tasks: Sql,
    pub(crate) save_tasks: Sql,
    /// `load_tasks`, locking the session row.
    pub(crate) lock_tasks: Sql,
    pub(crate) update_tasks: Sql,
    pub(crate) load_profile: Sql,
    /// Profile `$2`, covering `$3`, for a saved session only.
    pub(crate) save_profile: Sql,
    /// Locks the row of `key`, if there is one.
    pub(crate) lock_session: Sql,
    pub(crate) delete_messages: Sql,
    pub(crate) delete_session: Sql,
    /// The profile of `key` if it is saved.
    pub(crate) load_fork_source: Sql,
    /// Replaces `key`'s row with a branch: count `$2`, profile `$3`,
    /// covering `$4`, saved now (`$5`).
    pub(crate) save_fork: Sql,
    pub(crate) set_title: Sql,
    pub(crate) clear_title: Sql,
    /// Deleted now (`$2`).
    pub(crate) soft_delete: Sql,
    pub(crate) restore: Sql,
    /// The first `$2` keys soft-deleted before `$1`, locked, in the order
    /// every purge locks them.
    pub(crate) lock_purgeable: Sql,
    /// Keys from `$1` on, limit `$2`, offset `$3`.
    pub(crate) listings: Listings,
    /// The same of the keys before `$4`.
    pub(crate) prefixed: Listings,
    db: PhantomData<fn() -> DB>,
}

impl<DB: Dialect> Statements<DB> {
    pub(crate) fn new(sessions: TableName, messages: TableName) -> Self {
        let t = &quoted(&sessions);
        let m = &quoted(&messages);
        let json = DB::AS_JSON;
        let lock = DB::FOR_UPDATE;
        let sql = |text: String| -> Sql { text.into() };
        Self {
            load_messages: sql(format!(
                "SELECT CAST(payload AS TEXT) FROM {m} WHERE session_key = $1 ORDER BY idx"
            )),
            load_rows: sql(format!(
                "SELECT CAST(payload AS TEXT), payload_digest FROM {m} \
                 WHERE session_key = $1 ORDER BY idx"
            )),
            load_digests: sql(format!(
                "SELECT idx, payload_digest FROM {m} WHERE session_key = $1"
            )),
            save_session: sql(format!(
                "INSERT INTO {t} (session_key, message_count, updated_at) VALUES ($1, $2, {now}) \
                 ON CONFLICT (session_key) DO UPDATE SET \
                 message_count = excluded.message_count, updated_at = {now}",
                now = DB::now(3)
            )),
            truncate: sql(format!(
                "DELETE FROM {m} WHERE session_key = $1 AND idx >= $2"
            )),
            load_tasks: sql(format!(
                "SELECT CAST(async_tasks AS TEXT) FROM {t} WHERE session_key = $1"
            )),
            save_tasks: sql(format!(
                "INSERT INTO {t} (session_key, async_tasks) VALUES ($1, $2{json}) \
                 ON CONFLICT (session_key) DO UPDATE SET async_tasks = excluded.async_tasks"
            )),
            lock_tasks: sql(format!(
                "SELECT CAST(async_tasks AS TEXT) FROM {t} WHERE session_key = $1{lock}"
            )),
            update_tasks: sql(format!(
                "UPDATE {t} SET async_tasks = $2{json} WHERE session_key = $1"
            )),
            load_profile: sql(format!(
                "SELECT behavior, behavior_covered FROM {t} WHERE session_key = $1"
            )),
            save_profile: sql(format!(
                "UPDATE {t} SET behavior = $2, behavior_covered = $3 \
                 WHERE session_key = $1 AND message_count IS NOT NULL"
            )),
            lock_session: sql(format!(
                "SELECT session_key FROM {t} WHERE session_key = $1{lock}"
            )),
            delete_messages: sql(format!("DELETE FROM {m} WHERE session_key = $1")),
            delete_session: sql(format!("DELETE FROM {t} WHERE session_key = $1")),
            load_fork_source: sql(format!(
                "SELECT behavior, behavior_covered FROM {t} \
                 WHERE session_key = $1 AND message_count IS NOT NULL"
            )),
            save_fork: sql(format!(
                "INSERT INTO {t} \
                 (session_key, message_count, behavior, behavior_covered, updated_at) \
                 VALUES ($1, $2, $3, $4, {now}) ON CONFLICT (session_key) DO UPDATE SET \
                 message_count = excluded.message_count, behavior = excluded.behavior, \
                 behavior_covered = excluded.behavior_covered, updated_at = {now}, \
                 async_tasks = NULL, title = NULL, deleted_at = NULL",
                now = DB::now(5)
            )),
            set_title: sql(format!(
                "INSERT INTO {t} (session_key, title) VALUES ($1, $2) \
                 ON CONFLICT (session_key) DO UPDATE SET title = excluded.title"
            )),
            clear_title: sql(format!(
                "UPDATE {t} SET title = NULL WHERE session_key = $1"
            )),
            soft_delete: sql(format!(
                "UPDATE {t} SET deleted_at = {now} WHERE session_key = $1 \
                 AND deleted_at IS NULL AND message_count IS NOT NULL",
                now = DB::now(2)
            )),
            restore: sql(format!(
                "UPDATE {t} SET deleted_at = NULL WHERE session_key = $1"
            )),
            lock_purgeable: sql(format!(
                "SELECT session_key FROM {t} WHERE deleted_at < {before} \
                 ORDER BY deleted_at, session_key LIMIT $2{lock}",
                before = DB::time(1)
            )),
            listings: Listings::new(|deleted, order| listing::<DB>(t, "", deleted, order)),
            prefixed: Listings::new(|deleted, order| {
                listing::<DB>(t, " AND session_key < $4", deleted, order)
            }),
            sessions,
            messages,
            db: PhantomData,
        }
    }

    /// The upsert of `n` messages of `key`: an index, payload and digest
    /// each, from `$2`.
    pub(crate) fn upsert_messages(&self, n: usize) -> Sql {
        use std::fmt::Write as _;

        let json = DB::AS_JSON;
        let mut sql = String::with_capacity(240 + n * 40);
        sql.push_str("INSERT INTO ");
        sql.push_str(&quoted(&self.messages));
        sql.push_str(" (session_key, idx, payload, payload_digest) VALUES ");
        for i in 0..n {
            let comma = if i > 0 { ", " } else { "" };
            let at = i * 3 + 2;
            // Writing to a `String` does not fail.
            let _ = write!(sql, "{comma}($1, ${at}, ${}{json}, ${})", at + 1, at + 2);
        }
        sql.push_str(
            " ON CONFLICT (session_key, idx) DO UPDATE SET \
             payload = excluded.payload, payload_digest = excluded.payload_digest",
        );
        sql.into()
    }

    /// Deletes the messages, then the rows, of the `n` keys bound.
    pub(crate) fn delete_many(&self, n: usize) -> [Sql; 2] {
        let keys: Vec<String> = (1..=n).map(|i| format!("${i}")).collect();
        let keys = keys.join(", ");
        [&self.messages, &self.sessions].map(|table| {
            let table = quoted(table);
            format!("DELETE FROM {table} WHERE session_key IN ({keys})").into()
        })
    }

    /// What [`migrate`](super::SqlSessions::migrate) makes, in order.
    pub(crate) fn schema(&self) -> [SchemaObject; 4] {
        let t = quoted(&self.sessions);
        let (key, int, json) = (DB::KEY, DB::INT, DB::JSON);
        let (bytes, time) = (DB::BYTES, DB::TIME);
        let table = |name, columns: String| SchemaObject {
            find: DB::find_table(name).into(),
            create: format!("CREATE TABLE {} ({columns})", quoted(name)).into(),
        };
        let index = |what, on: &str| {
            let name = index_name(&self.sessions, what);
            SchemaObject {
                find: DB::find_index(&self.sessions, &name).into(),
                create: format!("CREATE INDEX \"{name}\" ON {t} {on}").into(),
            }
        };
        [
            table(
                &self.sessions,
                format!(
                    "session_key {key} NOT NULL PRIMARY KEY, \
                     message_count {int}, \
                     behavior TEXT, \
                     behavior_covered {int}, \
                     async_tasks {json}, \
                     title TEXT, \
                     updated_at {time}, \
                     deleted_at {time}"
                ),
            ),
            table(
                &self.messages,
                format!(
                    "session_key {key} NOT NULL, \
                     idx {int} NOT NULL, \
                     payload {json} NOT NULL, \
                     payload_digest {bytes}, \
                     PRIMARY KEY (session_key, idx)"
                ),
            ),
            index("updated", "(updated_at DESC, session_key)"),
            index(
                "deleted",
                "(deleted_at, session_key) WHERE deleted_at IS NOT NULL",
            ),
        ]
    }
}

/// A table or an index.
#[derive(Debug)]
pub(crate) struct SchemaObject {
    /// Returns a row if it exists.
    pub(crate) find: Sql,
    pub(crate) create: Sql,
}

/// `name` as a quoted identifier (it holds no quote).
fn quoted(name: &TableName) -> String {
    format!("\"{name}\"")
}

/// The index of `table` named for `what`. Index names share one
/// namespace, and Postgres cuts one past 63 bytes short: two long tables
/// would get one name, and the second no index. A long table gives its
/// digest instead.
fn index_name(table: &TableName, what: &str) -> String {
    let name = format!("{table}_{what}_idx");
    if name.len() <= TableName::MAX_LEN {
        return name;
    }
    let id = u128::from_be_bytes(digest(table.as_str()));
    format!("suada_{id:032x}_{what}_idx")
}

/// A listing of table `t`, of keys from `$1` on and, with `before`, up to an
/// end: a range, which the key's index serves on any plan. Keys order as bytes (code points in UTF-8), as
/// Rust orders strings.
fn listing<DB: Dialect>(t: &str, before: &str, include_deleted: bool, order: Order) -> String {
    let deleted = if include_deleted {
        ""
    } else {
        " AND deleted_at IS NULL"
    };
    let order = match order {
        Order::Recent => "updated_at DESC, session_key",
        Order::Oldest => "updated_at, session_key",
        Order::Key => "session_key",
    };
    format!(
        "SELECT session_key, {updated}, {deleted_at}, title, message_count FROM {t} \
         WHERE session_key >= $1{before} AND message_count IS NOT NULL{deleted} \
         ORDER BY {order} LIMIT $2 OFFSET $3",
        updated = DB::micros("updated_at"),
        deleted_at = DB::micros("deleted_at"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_names_fit_and_stay_apart_for_long_tables() {
        let table = |last| TableName::new(format!("{}{last}", "t".repeat(62))).unwrap();
        let (a, b) = (
            index_name(&table('a'), "updated"),
            index_name(&table('b'), "updated"),
        );
        assert_ne!(a, b);
        assert!(a.len() <= TableName::MAX_LEN, "{a}");
        let short = TableName::new("agent_sessions").unwrap();
        assert_eq!(index_name(&short, "deleted"), "agent_sessions_deleted_idx");
    }
}
