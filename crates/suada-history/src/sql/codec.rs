//! Rows to sessions and back: decoding off the async workers, errors that
//! name the session and never quote it, and the columns' plain values.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use suada_core::{InvalidKeyReason, Message, SessionError};

use super::rows::StoredRow;
use crate::memory::stored_prefix;
use crate::prompt::SystemPrompt;

/// A store's name, as its errors carry it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Backend(pub(crate) &'static str);

/// Why a row could not be used. Display names the session, never the
/// content: a JSON error can quote what a user or the model wrote.
#[derive(Debug, thiserror::Error)]
enum RowError {
    #[error(
        "{backend}: session {key:?} holds data that is not a session ({category} error at line {line}, column {column})"
    )]
    Corrupt {
        backend: &'static str,
        key: String,
        category: &'static str,
        line: usize,
        column: usize,
    },
    #[error("{backend}: cannot encode the session {key:?}")]
    Encode { backend: &'static str, key: String },
}

impl Backend {
    pub(crate) fn storage(
        self,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> SessionError {
        SessionError::Storage {
            backend: self.0.into(),
            source: Box::new(source),
        }
    }

    pub(crate) fn encode_error(self, key: &str) -> SessionError {
        self.storage(RowError::Encode {
            backend: self.0,
            key: key.to_owned(),
        })
    }

    pub(crate) fn not_found(self, key: &str) -> SessionError {
        SessionError::NotFound {
            backend: self.0.into(),
            key: key.to_owned(),
        }
    }

    pub(crate) fn invalid_key(self, key: &str, reason: InvalidKeyReason) -> SessionError {
        SessionError::InvalidKey {
            backend: self.0.into(),
            key: key.to_owned(),
            reason,
        }
    }

    /// Refuses a key the key column cannot hold, before a write reaches
    /// the database (whose error would not say which limit).
    pub(crate) fn check_len(self, key: &str, max_chars: usize) -> Result<(), SessionError> {
        // Bytes bound characters from above: most keys skip the count.
        if key.len() <= max_chars || key.chars().count() <= max_chars {
            return Ok(());
        }
        Err(self.invalid_key(key, InvalidKeyReason::TooLong { max_chars }))
    }

    /// A row index for message `i` of `key`.
    pub(crate) fn row_index(self, key: &str, i: usize) -> Result<u32, SessionError> {
        u32::try_from(i).map_err(|_| self.encode_error(key))
    }

    pub(crate) fn parse<T: DeserializeOwned>(
        self,
        key: &str,
        text: &str,
    ) -> Result<T, SessionError> {
        serde_json::from_str(text).map_err(|err| {
            let category = match err.classify() {
                serde_json::error::Category::Io => "read",
                serde_json::error::Category::Syntax => "syntax",
                serde_json::error::Category::Data => "data",
                serde_json::error::Category::Eof => "truncation",
            };
            self.storage(RowError::Corrupt {
                backend: self.0,
                key: key.to_owned(),
                category,
                line: err.line(),
                column: err.column(),
            })
        })
    }

    /// Decodes a history read as one payload a row.
    pub(crate) async fn decode_rows(
        self,
        key: &str,
        payloads: Vec<String>,
    ) -> Result<Vec<Message>, SessionError> {
        self.off_task(key, payloads, move |key, payloads| {
            payloads.iter().map(|p| self.parse(key, p)).collect()
        })
        .await
    }

    /// How many of `rows` a fork at `at` copies. The rows come back as
    /// read: they are decoded only to find the cut.
    pub(crate) async fn fork_cut(
        self,
        key: &str,
        rows: Vec<StoredRow>,
        prompt: SystemPrompt,
        at: usize,
    ) -> Result<(Vec<StoredRow>, usize), SessionError> {
        self.off_task(key, rows, move |key, rows| {
            let stored = rows
                .iter()
                .map(|(payload, _)| self.parse(key, payload))
                .collect::<Result<Vec<Message>, _>>()?;
            let end = stored_prefix(&prompt, &stored, at).len();
            Ok((rows, end))
        })
        .await
    }

    /// Runs `work` on what was read for `key`: inline when that is small,
    /// else on the blocking pool, so decoding a long history does not stall
    /// the async workers (C7).
    pub(crate) async fn off_task<D, T, F>(
        self,
        key: &str,
        data: D,
        work: F,
    ) -> Result<T, SessionError>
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
            .map_err(|err| self.storage(err))?
    }
}

/// How many bytes of JSON a read holds.
pub(crate) trait ReadSize {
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

impl ReadSize for Vec<StoredRow> {
    fn read_size(&self) -> usize {
        self.iter().map(|(payload, _)| payload.len()).sum()
    }
}

/// A time column's value, microseconds since the Unix epoch.
pub(crate) fn from_micros(micros: i64) -> SystemTime {
    UNIX_EPOCH + Duration::from_micros(u64::try_from(micros).unwrap_or(0))
}

/// `time` as a time column holds it; the epoch for one before it.
pub(crate) fn to_micros(time: SystemTime) -> i64 {
    time.duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_micros()).unwrap_or(i64::MAX))
}

/// How much of a branch of `kept` messages its profile has read.
pub(crate) fn cap_covered(
    behavior: Option<&str>,
    covered: Option<u32>,
    kept: usize,
) -> Option<u32> {
    behavior?;
    let kept = u32::try_from(kept).unwrap_or(u32::MAX);
    Some(covered.unwrap_or(0).min(kept))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covered_is_capped_by_the_branch_and_needs_a_profile() {
        assert_eq!(cap_covered(Some("likes"), Some(9), 3), Some(3));
        assert_eq!(cap_covered(Some("likes"), None, 3), Some(0));
        assert_eq!(cap_covered(None, Some(2), 3), None);
    }
}
