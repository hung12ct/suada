//! Cross-session memory: short notes an agent keeps about a user or tenant
//! and reads back at the start of each run, and the [`NoteStore`] contract
//! backends implement.

use std::borrow::Cow;
use std::error::Error as StdError;
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use crate::llm::BoxFuture;

/// One piece of knowledge kept across sessions: a fact, a preference, a
/// correction. Keep `content` to one short line; every note a run loads
/// rides in the system prompt of each of its requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Note {
    /// The note's identity within its scope: storing a note under an
    /// existing key replaces that note. Name the fact
    /// (`jira.default_workspace`), not the session it came from.
    pub key: String,
    /// The note itself, plain text.
    pub content: String,
    /// Labels a [`NoteQuery`] can filter on (`preference`, `mistake`).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "crate::wire::null_as_default"
    )]
    pub tags: Vec<String>,
    /// When the note was first stored; set by the store. JSON: an RFC 3339
    /// time, as Go's `time.Time` (Go's zero time reads as `None`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::rfc3339"
    )]
    pub created_at: Option<SystemTime>,
    /// When the note was last stored; set by the store. JSON as
    /// `created_at`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::rfc3339"
    )]
    pub updated_at: Option<SystemTime>,
}

impl Note {
    /// A note `content` under `key`, without tags or timestamps.
    pub fn new(key: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            content: content.into(),
            tags: Vec::new(),
            created_at: None,
            updated_at: None,
        }
    }

    /// Adds `tags`.
    #[must_use]
    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags.extend(tags.into_iter().map(Into::into));
        self
    }
}

/// Narrows a [`NoteStore::list`]. The default lists every note of the
/// scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NoteQuery {
    /// At most this many notes, the most recently updated first. `None`
    /// lists them all.
    pub limit: Option<NonZeroUsize>,
    /// Only notes carrying every one of these tags.
    pub tags: Vec<String>,
    /// Only notes updated after this time.
    pub updated_after: Option<SystemTime>,
}

impl NoteQuery {
    /// Whether `note` passes the tag and time filters (the limit aside).
    pub fn matches(&self, note: &Note) -> bool {
        let fresh = match (self.updated_after, note.updated_at) {
            (None, _) => true,
            (Some(after), Some(at)) => at > after,
            (Some(_), None) => false,
        };
        fresh && self.tags.iter().all(|t| note.tags.contains(t))
    }
}

/// Where an agent keeps its notes, by scope: a user ID, a tenant, or the
/// session key when nothing wider applies.
///
/// Every backend keeps a scope bounded, by capping it (the in-memory store
/// evicts the least recently updated note) or by a consolidator that
/// rewrites it whole with [`replace_all`](Self::replace_all); the notes a
/// run loads go into every request it sends. The trait is object-safe: an
/// agent holds an `Arc<dyn NoteStore>`.
pub trait NoteStore: Send + Sync {
    /// The notes of `scope` that pass `query`, the most recently updated
    /// first. A scope never written to has none.
    fn list<'a>(
        &'a self,
        scope: &'a str,
        query: &'a NoteQuery,
    ) -> BoxFuture<'a, Result<Vec<Note>, MemoryError>>;

    /// Stores `note` under its key in `scope`, replacing a note with that
    /// key (its creation time is kept). An empty key is an error.
    fn put<'a>(&'a self, scope: &'a str, note: Note) -> BoxFuture<'a, Result<(), MemoryError>>;

    /// Removes the note `key` from `scope`, if there is one.
    fn delete<'a>(&'a self, scope: &'a str, key: &'a str)
    -> BoxFuture<'a, Result<(), MemoryError>>;

    /// Replaces every note of `scope` with `notes` at once: a reader sees
    /// the old set or the new one, never a mix. A note keeps its creation
    /// time when its key was already stored. An empty list clears the
    /// scope.
    fn replace_all<'a>(
        &'a self,
        scope: &'a str,
        notes: Vec<Note>,
    ) -> BoxFuture<'a, Result<(), MemoryError>>;
}

impl<S: NoteStore + ?Sized> NoteStore for Arc<S> {
    fn list<'a>(
        &'a self,
        scope: &'a str,
        query: &'a NoteQuery,
    ) -> BoxFuture<'a, Result<Vec<Note>, MemoryError>> {
        (**self).list(scope, query)
    }

    fn put<'a>(&'a self, scope: &'a str, note: Note) -> BoxFuture<'a, Result<(), MemoryError>> {
        (**self).put(scope, note)
    }

    fn delete<'a>(
        &'a self,
        scope: &'a str,
        key: &'a str,
    ) -> BoxFuture<'a, Result<(), MemoryError>> {
        (**self).delete(scope, key)
    }

    fn replace_all<'a>(
        &'a self,
        scope: &'a str,
        notes: Vec<Note>,
    ) -> BoxFuture<'a, Result<(), MemoryError>> {
        (**self).replace_all(scope, notes)
    }
}

/// A [`NoteStore`] call failed. `backend` names the store and prefixes the
/// message.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MemoryError {
    /// A note without a key.
    #[error("{backend}: note key is empty")]
    EmptyKey {
        /// Backend name (`memory`, `mysql`, …).
        backend: Cow<'static, str>,
    },
    /// The backend could not read or write.
    #[error("{backend}: memory storage failed")]
    Storage {
        /// Backend name.
        backend: Cow<'static, str>,
        /// Underlying error.
        source: Box<dyn StdError + Send + Sync>,
    },
}

/// The heading [`format_notes`] puts before the notes.
pub const NOTES_HEADER: &str = "\n\n## Long-term memory\nFacts learned from prior sessions with this user. Use them to skip clarifying questions and avoid repeating past mistakes.\n";

/// Renders `notes` for the system prompt: [`NOTES_HEADER`], then one
/// `- content` line per note, skipping empty ones. The same notes always
/// give the same text, so the prompt-cache prefix holds across a run.
/// Returns an empty string for no notes.
pub fn format_notes(notes: &[Note]) -> String {
    if notes.is_empty() {
        return String::new();
    }
    let lines: usize = notes.iter().map(|n| n.content.len() + 3).sum();
    let mut out = String::with_capacity(NOTES_HEADER.len() + lines);
    out.push_str(NOTES_HEADER);
    for note in notes.iter().filter(|n| !n.content.is_empty()) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "- {}", note.content);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_render_as_go_formats_them() {
        let notes = [
            Note::new("a", "likes tea"),
            Note::new("b", ""),
            Note::new("c", "uses metric"),
        ];
        assert_eq!(
            format_notes(&notes),
            format!("{NOTES_HEADER}- likes tea\n- uses metric\n")
        );
        assert_eq!(format_notes(&[]), "");
    }

    #[test]
    fn a_query_filters_on_every_tag_and_on_freshness() {
        let mut note = Note::new("k", "v").with_tags(["pref", "ui"]);
        let query = NoteQuery {
            tags: vec!["pref".into(), "ui".into()],
            ..NoteQuery::default()
        };
        assert!(query.matches(&note));
        let query = NoteQuery {
            tags: vec!["pref".into(), "db".into()],
            ..NoteQuery::default()
        };
        assert!(!query.matches(&note));

        let now = SystemTime::now();
        let after = NoteQuery {
            updated_after: Some(now),
            ..NoteQuery::default()
        };
        assert!(!after.matches(&note), "an unstamped note is not fresh");
        note.updated_at = Some(now);
        assert!(!after.matches(&note), "strictly after");
        note.updated_at = now.checked_add(std::time::Duration::from_secs(1));
        assert!(after.matches(&note));
    }

    #[test]
    fn a_note_round_trips_through_json() {
        let note = Note::new("k", "v").with_tags(["t"]);
        let json = serde_json::to_string(&note).unwrap();
        assert_eq!(json, r#"{"key":"k","content":"v","tags":["t"]}"#);
        assert_eq!(serde_json::from_str::<Note>(&json).unwrap(), note);
    }

    #[test]
    fn a_note_reads_and_writes_go_timestamps() {
        // As Go's `memory.Note` marshals: times always present, zero when
        // unset.
        let go = r#"{"key":"k","content":"v","tags":null,
            "created_at":"0001-01-01T00:00:00Z","updated_at":"2026-06-19T19:00:00.5+07:00"}"#;
        let note: Note = serde_json::from_str(go).unwrap();
        let at = std::time::UNIX_EPOCH + std::time::Duration::new(1_781_870_400, 500_000_000);
        assert_eq!((note.created_at, note.updated_at), (None, Some(at)));
        let json = serde_json::to_string(&note).unwrap();
        assert_eq!(
            json,
            r#"{"key":"k","content":"v","updated_at":"2026-06-19T12:00:00.5Z"}"#
        );
        assert_eq!(serde_json::from_str::<Note>(&json).unwrap(), note);
    }
}
