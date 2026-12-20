//! The SQL a [`MySqlSessions`](super::MySqlSessions) runs, written once for
//! its tables.
//!
//! Every write that is not a history save sets `updated_at` to itself:
//! Go's tables update it on any change (`ON UPDATE CURRENT_TIMESTAMP`), and
//! a title or a profile is not activity in the session. Save times come
//! from `SYSDATE(6)`, read when the statement runs, after the row lock is
//! held (`NOW()` is the statement's start, before any wait), so a later
//! save never stores an earlier time. A row whose `messages` is JSON
//! `null` holds a title or tasks set before the first save: no history.
//!
//! Table names are quoted (`` `order` `` is a valid [`TableName`]).
//! Two columns of ours detect writes by code that does not know them (Go):
//! `behavior_digest` is the MD5 of the profile `behavior_covered` counts
//! for, so a profile rewritten by Go counts as having read nothing; and
//! MySQL stamps a message row's `rewritten_at` on any update that does not
//! clear it, so a payload rewritten by Go has no digest and is written
//! again by the next save.

pub(super) use crate::sql::Sql;
use crate::sql::{Listings, Order, TableName};

/// `messages` holds a history (`'[]'` in per-row mode).
pub(super) const HAS_HISTORY: &str = "JSON_TYPE(messages) <> 'NULL'";

/// The escape character of `LIKE` patterns: not `\`, whose meaning in a
/// literal depends on `NO_BACKSLASH_ESCAPES`.
pub(super) const LIKE_ESCAPE: char = '!';

/// How much of the history the stored profile has read, `NULL` when the
/// profile is not the one it was counted for.
const COVERED: &str = "IF(behavior_digest <=> UNHEX(MD5(behavior)), behavior_covered, NULL)";

/// A message row's digest, `NULL` when the payload was rewritten since.
const DIGEST: &str = "IF(rewritten_at IS NULL, payload_digest, NULL)";

/// `name` quoted as a MySQL identifier (the name holds no backtick).
pub(super) fn quoted(name: &TableName) -> String {
    format!("`{name}`")
}

/// The statements, by what they do. `T` is the sessions table, `M` the
/// message table.
#[derive(Debug)]
pub(super) struct Statements {
    pub(super) sessions: TableName,
    pub(super) messages: Option<TableName>,
    /// The message table, quoted, in per-row mode.
    pub(super) messages_quoted: Option<String>,
    /// Messages, `null` or `[]` of `key` (JSON as text).
    pub(super) load_messages: Sql,
    /// Every message of `key` in order, a row each.
    pub(super) load_payloads: Sql,
    /// Every message row of `key` in order: payload, digest.
    pub(super) load_rows: Sql,
    /// The digest of every message row of `key`. Not a locking read: a
    /// writer holds the session row's lock, taken first, and its snapshot
    /// starts at this read, after the lock; `FOR UPDATE` would also lock
    /// the gap before the next session's rows and stall its saves.
    pub(super) load_digests: Sql,
    /// Upserts `key`'s messages (the history, or `[]` in per-row mode)
    /// and stamps the save.
    pub(super) save_messages: Sql,
    /// Deletes `key`'s message rows from index `?` on.
    pub(super) truncate_rows: Sql,
    pub(super) load_tasks: Sql,
    pub(super) save_tasks: Sql,
    /// `load_tasks`, locking the session row.
    pub(super) lock_tasks: Sql,
    pub(super) update_tasks: Sql,
    pub(super) load_profile: Sql,
    pub(super) save_profile: Sql,
    /// Locks the session row of `key`, if there is one.
    pub(super) lock_session: Sql,
    /// A row if `key` has message rows.
    pub(super) find_rows: Sql,
    /// Locks the session row of `key`, made if there is none.
    pub(super) hold_session: Sql,
    pub(super) delete_rows: Sql,
    pub(super) delete_session: Sql,
    /// What a fork reads: messages (or the marker), profile, covered.
    pub(super) load_fork_source: Sql,
    /// Replaces `key`'s row with a branch: messages, profile, covered.
    pub(super) save_fork: Sql,
    pub(super) set_title: Sql,
    pub(super) clear_title: Sql,
    pub(super) soft_delete: Sql,
    pub(super) restore: Sql,
    /// JSON-column mode: deletes every session soft-deleted before `?`
    /// microseconds.
    pub(super) purge: Sql,
    /// Per-row mode: those sessions' keys, locked.
    pub(super) lock_purgeable: Sql,
    /// The listings. The prefix is bound twice (the `LIKE` pattern, for the
    /// index, then again compared as bytes: a table of Go's compares keys
    /// ignoring case), then the limit and offset.
    pub(super) listings: Listings,
}

/// A listing's message count: `JSON_LENGTH`, or the rows of the message
/// table `m`.
fn message_count(m: Option<&str>) -> String {
    match m {
        Some(m) => format!("(SELECT COUNT(*) FROM {m} AS m WHERE m.session_key = s.session_key)"),
        None => "CAST(JSON_LENGTH(s.messages) AS SIGNED)".to_owned(),
    }
}

/// A listing of table `t`. Keys order in byte order (code point order in
/// UTF-8), as Rust orders strings, whatever the column's collation; on
/// Go's tables that cast keeps `idx_updated_at` from serving the order,
/// so a listing sorts the matching sessions (as Go's does).
fn listing(t: &str, count: &str, include_deleted: bool, order: Order) -> String {
    let deleted = if include_deleted {
        ""
    } else {
        " AND s.deleted_at IS NULL"
    };
    let order = match order {
        Order::Oldest => "s.updated_at ASC, CAST(s.session_key AS BINARY) ASC",
        Order::Key => "CAST(s.session_key AS BINARY) ASC",
        Order::Recent => "s.updated_at DESC, CAST(s.session_key AS BINARY) ASC",
    };
    let e = LIKE_ESCAPE;
    format!(
        "SELECT s.session_key, \
         CAST(UNIX_TIMESTAMP(s.updated_at) * 1000000 AS SIGNED), \
         CAST(UNIX_TIMESTAMP(s.deleted_at) * 1000000 AS SIGNED), \
         s.title, {count} \
         FROM {t} AS s \
         WHERE s.session_key LIKE ? ESCAPE '{e}' \
         AND CAST(s.session_key AS BINARY) LIKE CAST(? AS BINARY) ESCAPE '{e}' \
         AND JSON_TYPE(s.messages) <> 'NULL'{deleted} \
         ORDER BY {order} LIMIT ? OFFSET ?"
    )
}

impl Statements {
    pub(super) fn new(sessions: TableName, messages: Option<TableName>) -> Self {
        let t = &quoted(&sessions);
        let messages_quoted = messages.as_ref().map(quoted);
        // Statements on `M` are only run in per-row mode.
        let m = messages_quoted.as_deref().unwrap_or("`agent_messages`");
        let sql = |text: String| -> Sql { text.into() };
        let deleted_before = "deleted_at IS NOT NULL AND UNIX_TIMESTAMP(deleted_at) * 1000000 < ?";
        Self {
            load_messages: sql(format!(
                "SELECT CAST(messages AS CHAR) FROM {t} WHERE session_key = ?"
            )),
            load_payloads: sql(format!(
                "SELECT CAST(payload AS CHAR) FROM {m} WHERE session_key = ? ORDER BY idx"
            )),
            load_rows: sql(format!(
                "SELECT CAST(payload AS CHAR), {DIGEST} FROM {m} \
                 WHERE session_key = ? ORDER BY idx"
            )),
            load_digests: sql(format!(
                "SELECT idx, {DIGEST} FROM {m} WHERE session_key = ?"
            )),
            save_messages: sql(format!(
                "INSERT INTO {t} (session_key, messages, updated_at) VALUES (?, ?, SYSDATE(6)) \
                 AS new ON DUPLICATE KEY UPDATE messages = new.messages, updated_at = SYSDATE(6)"
            )),
            truncate_rows: sql(format!(
                "DELETE FROM {m} WHERE session_key = ? AND idx >= ?"
            )),
            load_tasks: sql(format!(
                "SELECT CAST(async_tasks AS CHAR) FROM {t} WHERE session_key = ?"
            )),
            save_tasks: sql(format!(
                "INSERT INTO {t} (session_key, messages, async_tasks) VALUES (?, 'null', ?) \
                 AS new ON DUPLICATE KEY UPDATE async_tasks = new.async_tasks, updated_at = updated_at"
            )),
            lock_tasks: sql(format!(
                "SELECT CAST(async_tasks AS CHAR) FROM {t} WHERE session_key = ? FOR UPDATE"
            )),
            update_tasks: sql(format!(
                "UPDATE {t} SET async_tasks = ?, updated_at = updated_at WHERE session_key = ?"
            )),
            load_profile: sql(format!(
                "SELECT behavior, {COVERED} FROM {t} WHERE session_key = ?"
            )),
            // Assignments run in order: the digest is of the new profile.
            save_profile: sql(format!(
                "UPDATE {t} SET behavior = ?, behavior_covered = ?, \
                 behavior_digest = UNHEX(MD5(behavior)), updated_at = updated_at \
                 WHERE session_key = ? AND {HAS_HISTORY}"
            )),
            lock_session: sql(format!(
                "SELECT 1 FROM {t} WHERE session_key = ? FOR UPDATE"
            )),
            find_rows: sql(format!("SELECT 1 FROM {m} WHERE session_key = ? LIMIT 1")),
            hold_session: sql(format!(
                "INSERT INTO {t} (session_key, messages) VALUES (?, 'null') \
                 ON DUPLICATE KEY UPDATE updated_at = updated_at"
            )),
            delete_rows: sql(format!("DELETE FROM {m} WHERE session_key = ?")),
            delete_session: sql(format!("DELETE FROM {t} WHERE session_key = ?")),
            load_fork_source: sql(format!(
                "SELECT CAST(messages AS CHAR), behavior, {COVERED} FROM {t} \
                 WHERE session_key = ?"
            )),
            save_fork: sql(format!(
                "INSERT INTO {t} (session_key, messages, behavior, behavior_covered, \
                 behavior_digest, updated_at) VALUES (?, ?, ?, ?, UNHEX(MD5(?)), SYSDATE(6)) \
                 AS new ON DUPLICATE KEY UPDATE \
                 messages = new.messages, behavior = new.behavior, \
                 behavior_covered = new.behavior_covered, behavior_digest = new.behavior_digest, \
                 async_tasks = NULL, title = NULL, deleted_at = NULL, updated_at = SYSDATE(6)"
            )),
            set_title: sql(format!(
                "INSERT INTO {t} (session_key, messages, title) VALUES (?, 'null', ?) \
                 AS new ON DUPLICATE KEY UPDATE title = new.title, updated_at = updated_at"
            )),
            clear_title: sql(format!(
                "UPDATE {t} SET title = NULL, updated_at = updated_at WHERE session_key = ?"
            )),
            soft_delete: sql(format!(
                "UPDATE {t} SET deleted_at = SYSDATE(6), updated_at = updated_at \
                 WHERE session_key = ? AND deleted_at IS NULL AND {HAS_HISTORY}"
            )),
            restore: sql(format!(
                "UPDATE {t} SET deleted_at = NULL, updated_at = updated_at \
                 WHERE session_key = ? AND deleted_at IS NOT NULL"
            )),
            purge: sql(format!("DELETE FROM {t} WHERE {deleted_before}")),
            lock_purgeable: sql(format!(
                "SELECT session_key FROM {t} WHERE {deleted_before} FOR UPDATE"
            )),
            listings: {
                let count = message_count(messages_quoted.as_deref());
                Listings::new(|deleted, order| listing(t, &count, deleted, order))
            },
            sessions,
            messages,
            messages_quoted,
        }
    }

    /// The DDL [`migrate`](super::MySqlSessions::migrate) runs: tables as
    /// Go makes them, plus what this store adds; keys compare as bytes.
    pub(super) fn create_sessions(&self) -> String {
        let t = quoted(&self.sessions);
        format!(
            "CREATE TABLE IF NOT EXISTS {t} (\
             session_key VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin NOT NULL, \
             messages JSON NOT NULL, \
             behavior TEXT, \
             behavior_covered INT UNSIGNED NULL, \
             behavior_digest BINARY(16) NULL, \
             async_tasks JSON, \
             updated_at TIMESTAMP(6) NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6), \
             deleted_at TIMESTAMP(6) NULL DEFAULT NULL, \
             title VARCHAR(512) NULL DEFAULT NULL, \
             PRIMARY KEY (session_key), \
             INDEX idx_deleted_at (deleted_at), \
             INDEX idx_updated_at (updated_at)\
             ) DEFAULT CHARSET = utf8mb4"
        )
    }

    pub(super) fn create_messages(&self) -> Option<String> {
        let m = self.messages_quoted.as_ref()?;
        Some(format!(
            "CREATE TABLE IF NOT EXISTS {m} (\
             session_key VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin NOT NULL, \
             idx INT UNSIGNED NOT NULL, \
             payload JSON NOT NULL, \
             payload_digest BINARY(16) NULL, \
             rewritten_at TIMESTAMP(6) NULL DEFAULT NULL ON UPDATE CURRENT_TIMESTAMP(6), \
             created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP, \
             PRIMARY KEY (session_key, idx), \
             INDEX idx_session_created (session_key, created_at)\
             ) DEFAULT CHARSET = utf8mb4"
        ))
    }

    /// Columns a table made by Go or an older version may lack, as
    /// `ALTER TABLE` statements; each fails with 1060 when the column is
    /// there.
    pub(super) fn add_columns(&self) -> Vec<String> {
        let t = quoted(&self.sessions);
        let mut out = vec![
            format!("ALTER TABLE {t} ADD COLUMN deleted_at TIMESTAMP NULL DEFAULT NULL"),
            format!("ALTER TABLE {t} ADD COLUMN title VARCHAR(512) NULL DEFAULT NULL"),
            format!("ALTER TABLE {t} ADD COLUMN behavior_covered INT UNSIGNED NULL"),
            format!("ALTER TABLE {t} ADD COLUMN behavior_digest BINARY(16) NULL"),
        ];
        if let Some(m) = &self.messages_quoted {
            out.push(format!(
                "ALTER TABLE {m} ADD COLUMN payload_digest BINARY(16) NULL"
            ));
            out.push(format!(
                "ALTER TABLE {m} ADD COLUMN rewritten_at TIMESTAMP(6) NULL DEFAULT NULL \
                 ON UPDATE CURRENT_TIMESTAMP(6)"
            ));
        }
        out
    }

    /// Indexes a table made by an older version may lack; each fails with
    /// 1061 when the index is there.
    pub(super) fn add_indexes(&self) -> [String; 2] {
        let t = quoted(&self.sessions);
        [
            format!("ALTER TABLE {t} ADD INDEX idx_deleted_at (deleted_at)"),
            format!("ALTER TABLE {t} ADD INDEX idx_updated_at (updated_at)"),
        ]
    }
}

/// The text of an upsert of `n` rows into `table`, already quoted.
pub(super) fn upsert_sql(table: &str, n: usize) -> String {
    const ROW: &str = "(?, ?, ?, ?)";
    let mut sql = String::with_capacity(160 + n * (ROW.len() + 2));
    sql.push_str("INSERT INTO ");
    sql.push_str(table);
    sql.push_str(" (session_key, idx, payload, payload_digest) VALUES ");
    for i in 0..n {
        if i > 0 {
            sql.push_str(", ");
        }
        sql.push_str(ROW);
    }
    sql.push_str(
        " AS new ON DUPLICATE KEY UPDATE payload = new.payload, \
         payload_digest = new.payload_digest, rewritten_at = NULL",
    );
    sql
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_upsert_has_four_placeholders_a_row() {
        let sql = upsert_sql("m", 3);
        assert_eq!(sql.matches('?').count(), 12);
        assert!(sql.starts_with(
            "INSERT INTO m (session_key, idx, payload, payload_digest) VALUES (?, ?, ?, ?), (?"
        ));
    }
}
