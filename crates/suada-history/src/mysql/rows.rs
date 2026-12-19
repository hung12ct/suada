//! Per-row mode: which message rows a save writes.
//!
//! Each row keeps a digest of the JSON this store sent for it
//! (`payload_digest`; MySQL rewrites the JSON it stores, so the stored text
//! cannot be compared). A save sends only the rows whose digest differs:
//! the new messages of a turn, and any earlier one that changed. A row
//! written by Go has no digest and is written again once.

use sha2::{Digest as _, Sha256};
use suada_core::Message;

/// The first 16 bytes of the SHA-256 of a row's JSON: collisions need
/// 2^64 work, and the column stays small.
pub(super) type RowDigest = [u8; 16];

/// One message, encoded for its row.
#[derive(Debug)]
pub(super) struct EncodedRow {
    pub(super) payload: String,
    pub(super) digest: RowDigest,
}

/// Encodes every message and digests it.
pub(super) fn encode(messages: &[Message]) -> Result<Vec<EncodedRow>, serde_json::Error> {
    messages
        .iter()
        .map(|message| {
            let payload = serde_json::to_string(message)?;
            let digest = digest(&payload);
            Ok(EncodedRow { payload, digest })
        })
        .collect()
}

pub(super) fn digest(payload: &str) -> RowDigest {
    let full = Sha256::digest(payload.as_bytes());
    let mut out = RowDigest::default();
    for (to, from) in out.iter_mut().zip(full) {
        *to = from;
    }
    out
}

/// What a save of `len` messages does to the stored rows.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Plan {
    /// Indexes to write, ascending.
    pub(super) write: Vec<usize>,
    /// Whether rows at `len` or past it are stored and must go.
    pub(super) truncate: bool,
}

/// Builds the [`Plan`] for writing `rows` as the stored rows stream in.
#[derive(Debug)]
pub(super) struct Planner<'r> {
    rows: &'r [EncodedRow],
    /// Whether the stored row at each index already holds that message.
    same: Vec<bool>,
    truncate: bool,
}

impl<'r> Planner<'r> {
    pub(super) fn new(rows: &'r [EncodedRow]) -> Self {
        Self {
            rows,
            same: vec![false; rows.len()],
            truncate: false,
        }
    }

    /// The stored row `idx` has `digest`.
    pub(super) fn see(&mut self, idx: u32, digest: Option<RowDigest>) {
        let i = usize::try_from(idx).unwrap_or(usize::MAX);
        match (self.rows.get(i), self.same.get_mut(i)) {
            (Some(row), Some(same)) => *same = digest == Some(row.digest),
            _ => self.truncate = true,
        }
    }

    pub(super) fn finish(self) -> Plan {
        Plan {
            write: self
                .same
                .iter()
                .enumerate()
                .filter_map(|(i, &same)| (!same).then_some(i))
                .collect(),
            truncate: self.truncate,
        }
    }
}

/// The most rows one `INSERT` writes: four placeholders each, under
/// MySQL's 65 535 per statement.
pub(super) const MAX_ROWS_PER_INSERT: usize = 1000;

/// The most payload bytes one `INSERT` carries, well under MySQL's default
/// `max_allowed_packet` (64 MiB); a single larger message is sent alone.
pub(super) const MAX_BYTES_PER_INSERT: usize = 4 << 20;

/// Splits `rows` into the batches of one `INSERT` each, by the caps and
/// the payload size `size` gives.
pub(super) fn batches<T>(rows: &[T], size: impl Fn(&T) -> usize) -> impl Iterator<Item = &[T]> {
    let mut rest = rows;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let mut bytes = 0;
        let mut n = 0;
        for row in rest.iter().take(MAX_ROWS_PER_INSERT) {
            let size = size(row);
            if n > 0 && bytes + size > MAX_BYTES_PER_INSERT {
                break;
            }
            bytes += size;
            n += 1;
        }
        let (batch, tail) = rest.split_at_checked(n)?;
        rest = tail;
        Some(batch)
    })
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

    fn rows(texts: &[&str]) -> Vec<EncodedRow> {
        encode(&texts.iter().map(|t| Message::user(*t)).collect::<Vec<_>>()).unwrap()
    }

    fn plan(
        rows: &[EncodedRow],
        stored: impl IntoIterator<Item = (u32, Option<RowDigest>)>,
    ) -> Plan {
        let mut planner = Planner::new(rows);
        for (idx, digest) in stored {
            planner.see(idx, digest);
        }
        planner.finish()
    }

    fn stored(rows: &[EncodedRow]) -> Vec<(u32, Option<RowDigest>)> {
        (0u32..).zip(rows.iter().map(|r| Some(r.digest))).collect()
    }

    #[test]
    fn an_appended_turn_writes_only_the_new_rows() {
        let before = rows(&["a", "b"]);
        let after = rows(&["a", "b", "c", "d"]);
        let plan = plan(&after, stored(&before));
        assert_eq!(plan.write, [2, 3]);
        assert!(!plan.truncate);
    }

    #[test]
    fn a_changed_earlier_row_is_written_and_a_shorter_history_truncates() {
        let before = rows(&["a", "b", "c"]);
        let after = rows(&["A", "b"]);
        let plan = plan(&after, stored(&before));
        assert_eq!(plan.write, [0]);
        assert!(plan.truncate);
    }

    #[test]
    fn rows_without_a_digest_or_missing_are_written() {
        let after = rows(&["a", "b", "c"]);
        let plan = plan(&after, [(0, None), (2, Some(after[2].digest))]);
        assert_eq!(plan.write, [0, 1]);
        assert!(!plan.truncate);
    }

    #[test]
    fn batches_respect_the_row_and_byte_caps() {
        let size = |row: &EncodedRow| row.payload.len();
        let many = rows(&vec!["x"; MAX_ROWS_PER_INSERT + 1]);
        let sizes: Vec<usize> = batches(&many, size).map(<[_]>::len).collect();
        assert_eq!(sizes, [MAX_ROWS_PER_INSERT, 1]);

        // Each payload is half the cap plus its JSON wrapping: one a batch.
        let big = "y".repeat(MAX_BYTES_PER_INSERT / 2);
        let large = rows(&[&big, &big, &big]);
        let sizes: Vec<usize> = batches(&large, size).map(<[_]>::len).collect();
        assert_eq!(sizes, [1, 1, 1]);
        // A single row over the cap still goes, alone.
        let huge = rows(&[&"z".repeat(MAX_BYTES_PER_INSERT + 1), "a"]);
        let sizes: Vec<usize> = batches(&huge, size).map(<[_]>::len).collect();
        assert_eq!(sizes, [1, 1]);
    }

    #[test]
    fn the_upsert_has_four_placeholders_a_row() {
        let sql = upsert_sql("m", 3);
        assert_eq!(sql.matches('?').count(), 12);
        assert!(sql.starts_with(
            "INSERT INTO m (session_key, idx, payload, payload_digest) VALUES (?, ?, ?, ?), (?"
        ));
    }
}
