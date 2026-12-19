//! A row per message: which rows a save writes.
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
pub(crate) type RowDigest = [u8; 16];

/// One message, encoded for its row.
#[derive(Debug)]
pub(crate) struct EncodedRow {
    pub(crate) payload: String,
    pub(crate) digest: RowDigest,
}

/// Encodes every message and digests it.
pub(crate) fn encode(messages: &[Message]) -> Result<Vec<EncodedRow>, serde_json::Error> {
    messages
        .iter()
        .map(|message| {
            let payload = serde_json::to_string(message)?;
            let digest = digest(&payload);
            Ok(EncodedRow { payload, digest })
        })
        .collect()
}

pub(crate) fn digest(payload: &str) -> RowDigest {
    let full = Sha256::digest(payload.as_bytes());
    let mut out = RowDigest::default();
    for (to, from) in out.iter_mut().zip(full) {
        *to = from;
    }
    out
}

/// One message row to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowRef<'a> {
    pub(crate) idx: u32,
    pub(crate) payload: &'a str,
    /// `None` for a row copied from one without a digest: the next save
    /// writes it again.
    pub(crate) digest: Option<RowDigest>,
}

/// A message row as read: its payload and digest.
pub(crate) type StoredRow = (String, Option<RowDigest>);

/// `digest` as stored; one of another width is none.
pub(crate) fn stored_digest(digest: Option<&[u8]>) -> Option<RowDigest> {
    digest.and_then(|d| RowDigest::try_from(d).ok())
}

/// Every row of `encoded`, to write.
pub(crate) fn all(encoded: &[EncodedRow]) -> Vec<RowRef<'_>> {
    (0u32..)
        .zip(encoded)
        .map(|(idx, row)| RowRef {
            idx,
            payload: &row.payload,
            digest: Some(row.digest),
        })
        .collect()
}

/// The first `end` of `stored`, to write under another session.
pub(crate) fn copied(stored: &[StoredRow], end: usize) -> Vec<RowRef<'_>> {
    (0u32..)
        .zip(stored.iter().take(end))
        .map(|(idx, (payload, digest))| RowRef {
            idx,
            payload,
            digest: *digest,
        })
        .collect()
}

/// What a save does to the stored rows.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan<'r> {
    /// The rows to write, in order.
    pub(crate) write: Vec<RowRef<'r>>,
    /// Whether rows at `len` or past it are stored and must go.
    pub(crate) truncate: bool,
}

/// Builds the [`Plan`] for writing `rows` as the stored rows stream in.
#[derive(Debug)]
pub(crate) struct Planner<'r> {
    rows: &'r [EncodedRow],
    /// Whether the stored row at each index already holds that message.
    same: Vec<bool>,
    truncate: bool,
}

impl<'r> Planner<'r> {
    pub(crate) fn new(rows: &'r [EncodedRow]) -> Self {
        Self {
            rows,
            same: vec![false; rows.len()],
            truncate: false,
        }
    }

    /// The stored row `idx` has `digest`.
    pub(crate) fn see(&mut self, idx: u32, digest: Option<RowDigest>) {
        let i = usize::try_from(idx).unwrap_or(usize::MAX);
        match (self.rows.get(i), self.same.get_mut(i)) {
            (Some(row), Some(same)) => *same = digest == Some(row.digest),
            _ => self.truncate = true,
        }
    }

    pub(crate) fn finish(self) -> Plan<'r> {
        let mut write = all(self.rows);
        let mut same = self.same.iter();
        write.retain(|_| same.next() == Some(&false));
        Plan {
            write,
            truncate: self.truncate,
        }
    }
}

/// The most rows one `INSERT` writes: at most four placeholders each, under
/// the 65 535 of MySQL and Postgres and the 32 766 of `SQLite`.
pub(crate) const MAX_ROWS_PER_INSERT: usize = 1000;

/// The most payload bytes one `INSERT` carries, well under MySQL's default
/// `max_allowed_packet` (64 MiB); a single larger message is sent alone.
pub(crate) const MAX_BYTES_PER_INSERT: usize = 4 << 20;

/// Splits `rows` into the batches of one `INSERT` each, by the caps and
/// the payload size `size` gives.
pub(crate) fn batches<T>(rows: &[T], size: impl Fn(&T) -> usize) -> impl Iterator<Item = &[T]> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(texts: &[&str]) -> Vec<EncodedRow> {
        encode(&texts.iter().map(|t| Message::user(*t)).collect::<Vec<_>>()).unwrap()
    }

    /// The indexes written, and whether rows go.
    fn plan(
        rows: &[EncodedRow],
        stored: impl IntoIterator<Item = (u32, Option<RowDigest>)>,
    ) -> (Vec<u32>, bool) {
        let mut planner = Planner::new(rows);
        for (idx, digest) in stored {
            planner.see(idx, digest);
        }
        let plan = planner.finish();
        (plan.write.iter().map(|r| r.idx).collect(), plan.truncate)
    }

    fn stored(rows: &[EncodedRow]) -> Vec<(u32, Option<RowDigest>)> {
        (0u32..).zip(rows.iter().map(|r| Some(r.digest))).collect()
    }

    #[test]
    fn an_appended_turn_writes_only_the_new_rows() {
        let before = rows(&["a", "b"]);
        let after = rows(&["a", "b", "c", "d"]);
        assert_eq!(plan(&after, stored(&before)), (vec![2, 3], false));
    }

    #[test]
    fn a_changed_earlier_row_is_written_and_a_shorter_history_truncates() {
        let before = rows(&["a", "b", "c"]);
        let after = rows(&["A", "b"]);
        assert_eq!(plan(&after, stored(&before)), (vec![0], true));
    }

    #[test]
    fn rows_without_a_digest_or_missing_are_written() {
        let after = rows(&["a", "b", "c"]);
        assert_eq!(
            plan(&after, [(0, None), (2, Some(after[2].digest))]),
            (vec![0, 1], false)
        );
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
}
