//! [`InMemoryNotes`]: notes in a process-local map.

use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::SystemTime;

use suada_core::BoxFuture;
use suada_core::memory::{MemoryError, Note, NoteQuery, NoteStore};

/// The per-scope cap of [`InMemoryNotes::new`]: well above what a run's
/// default memory budget loads, low enough that a store nobody curates
/// stays small.
pub const DEFAULT_MAX_NOTES_PER_SCOPE: NonZeroUsize = NonZeroUsize::MIN.saturating_add(99);

const BACKEND: &str = "memory";

/// Notes kept in memory, lost when the process exits.
///
/// Each scope holds at most [`DEFAULT_MAX_NOTES_PER_SCOPE`] notes unless
/// [`with_max_notes_per_scope`](Self::with_max_notes_per_scope) says
/// otherwise: storing a new key in a full scope first evicts its least
/// recently updated note, and a [`replace_all`](NoteStore::replace_all)
/// over the cap keeps the notes listed first.
///
/// Notes list in the order they were stored, the latest first, and
/// `replace_all` stores its notes so that they list in the order given:
/// a consolidator's ranking is the order the next run reads. (Go orders
/// by wall-clock stamp, so notes stored in one tick, every note of a
/// `ReplaceAll` included, fall back to key order.)
///
/// ```
/// # futures_executor::block_on(async {
/// use suada_core::memory::{Note, NoteQuery, NoteStore};
/// use suada_memory::InMemoryNotes;
///
/// let store = InMemoryNotes::new();
/// store.put("user:42", Note::new("units", "prefers metric")).await?;
/// let notes = store.list("user:42", &NoteQuery::default()).await?;
/// assert_eq!(notes[0].content, "prefers metric");
/// # Ok::<(), suada_core::memory::MemoryError>(())
/// # }).unwrap();
/// ```
pub struct InMemoryNotes {
    cap: Option<NonZeroUsize>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    scopes: HashMap<String, HashMap<String, Stored>>,
    /// Orders stores across the whole map: a later store has a higher
    /// number. Unlike a clock, it never ties.
    next_seq: u64,
}

struct Stored {
    note: Note,
    seq: u64,
}

impl InMemoryNotes {
    /// An empty store capped at [`DEFAULT_MAX_NOTES_PER_SCOPE`] notes per
    /// scope.
    pub fn new() -> Self {
        Self {
            cap: Some(DEFAULT_MAX_NOTES_PER_SCOPE),
            state: Mutex::default(),
        }
    }

    /// Caps each scope at `cap` notes; `None` lifts the cap (bound the
    /// scopes some other way, such as a consolidator).
    #[must_use]
    pub const fn with_max_notes_per_scope(mut self, cap: Option<NonZeroUsize>) -> Self {
        self.cap = cap;
        self
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Each critical section completes its map edits before anything can
        // panic, so a poisoned lock still guards a consistent map.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn list_now(&self, scope: &str, query: &NoteQuery) -> Vec<Note> {
        let state = self.lock();
        let Some(bucket) = state.scopes.get(scope) else {
            return Vec::new();
        };
        let mut found: Vec<&Stored> = bucket.values().filter(|s| query.matches(&s.note)).collect();
        found.sort_unstable_by_key(|s| std::cmp::Reverse(s.seq));
        let limit = query.limit.map_or(usize::MAX, NonZeroUsize::get);
        found
            .into_iter()
            .take(limit)
            .map(|s| s.note.clone())
            .collect()
    }

    fn put_now(&self, scope: &str, mut note: Note) -> Result<(), MemoryError> {
        if note.key.is_empty() {
            return Err(MemoryError::EmptyKey {
                backend: BACKEND.into(),
            });
        }
        let now = SystemTime::now();
        let mut state = self.lock();
        let seq = state.bump(1);
        let bucket = state.scopes.entry(scope.to_owned()).or_default();
        if let Some(old) = bucket.get(&note.key) {
            note.created_at = old.note.created_at;
        } else {
            note.created_at.get_or_insert(now);
            if self.cap.is_some_and(|cap| bucket.len() >= cap.get()) {
                evict_oldest(bucket);
            }
        }
        note.updated_at = Some(now);
        bucket.insert(note.key.clone(), Stored { note, seq });
        Ok(())
    }

    fn replace_now(&self, scope: &str, notes: Vec<Note>) -> Result<(), MemoryError> {
        if notes.iter().any(|n| n.key.is_empty()) {
            return Err(MemoryError::EmptyKey {
                backend: BACKEND.into(),
            });
        }
        let now = SystemTime::now();
        let keep = self.cap.map_or(usize::MAX, NonZeroUsize::get);
        let mut state = self.lock();
        if notes.is_empty() {
            state.scopes.remove(scope);
            return Ok(());
        }
        let count = u64::try_from(notes.len()).unwrap_or(u64::MAX);
        let base = state.bump(count);
        let prior = state.scopes.remove(scope).unwrap_or_default();
        let mut next = HashMap::with_capacity(notes.len().min(keep));
        // The first note gets the highest number, so the list reads in the
        // order given. A repeated key keeps its first place.
        for (rank, mut note) in (0..count).rev().zip(notes) {
            if next.len() == keep || next.contains_key(&note.key) {
                continue;
            }
            note.created_at = prior
                .get(&note.key)
                .and_then(|old| old.note.created_at)
                .or(note.created_at)
                .or(Some(now));
            note.updated_at = Some(now);
            let seq = base + rank;
            next.insert(note.key.clone(), Stored { note, seq });
        }
        state.scopes.insert(scope.to_owned(), next);
        Ok(())
    }

    fn delete_now(&self, scope: &str, key: &str) {
        let mut state = self.lock();
        if let Some(bucket) = state.scopes.get_mut(scope) {
            bucket.remove(key);
            if bucket.is_empty() {
                state.scopes.remove(scope);
            }
        }
    }
}

impl State {
    /// Reserves `n` sequence numbers and returns the first.
    fn bump(&mut self, n: u64) -> u64 {
        let first = self.next_seq;
        self.next_seq = first.saturating_add(n);
        first
    }
}

/// Removes the least recently stored note of `bucket`.
fn evict_oldest(bucket: &mut HashMap<String, Stored>) {
    let oldest = bucket
        .iter()
        .min_by_key(|(_, s)| s.seq)
        .map(|(k, _)| k.clone());
    if let Some(key) = oldest {
        bucket.remove(&key);
    }
}

impl Default for InMemoryNotes {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for InMemoryNotes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the notes are user data, and the lock is not Debug.
        f.debug_struct("InMemoryNotes")
            .field("max_notes_per_scope", &self.cap)
            .field("scopes", &self.lock().scopes.len())
            .finish_non_exhaustive()
    }
}

impl NoteStore for InMemoryNotes {
    fn list<'a>(
        &'a self,
        scope: &'a str,
        query: &'a NoteQuery,
    ) -> BoxFuture<'a, Result<Vec<Note>, MemoryError>> {
        Box::pin(async move { Ok(self.list_now(scope, query)) })
    }

    fn put<'a>(&'a self, scope: &'a str, note: Note) -> BoxFuture<'a, Result<(), MemoryError>> {
        Box::pin(async move { self.put_now(scope, note) })
    }

    fn delete<'a>(
        &'a self,
        scope: &'a str,
        key: &'a str,
    ) -> BoxFuture<'a, Result<(), MemoryError>> {
        Box::pin(async move {
            self.delete_now(scope, key);
            Ok(())
        })
    }

    fn replace_all<'a>(
        &'a self,
        scope: &'a str,
        notes: Vec<Note>,
    ) -> BoxFuture<'a, Result<(), MemoryError>> {
        Box::pin(async move { self.replace_now(scope, notes) })
    }
}

#[cfg(test)]
mod tests {
    use futures_executor::block_on;

    use super::*;

    fn keys(store: &InMemoryNotes, scope: &str, query: &NoteQuery) -> Vec<String> {
        block_on(store.list(scope, query))
            .unwrap()
            .into_iter()
            .map(|n| n.key)
            .collect()
    }

    #[test]
    fn notes_list_latest_first_and_honor_the_limit() {
        let store = InMemoryNotes::new();
        for key in ["a", "b", "c"] {
            block_on(store.put("s", Note::new(key, key))).unwrap();
        }
        block_on(store.put("s", Note::new("a", "updated"))).unwrap();
        assert_eq!(keys(&store, "s", &NoteQuery::default()), ["a", "c", "b"]);
        let two = NoteQuery {
            limit: NonZeroUsize::new(2),
            ..NoteQuery::default()
        };
        assert_eq!(keys(&store, "s", &two), ["a", "c"]);
        assert_eq!(
            keys(&store, "other", &NoteQuery::default()),
            Vec::<String>::new()
        );
    }

    #[test]
    fn an_update_keeps_the_creation_time() {
        let store = InMemoryNotes::new();
        block_on(store.put("s", Note::new("k", "one"))).unwrap();
        let first = block_on(store.list("s", &NoteQuery::default())).unwrap();
        block_on(store.put("s", Note::new("k", "two"))).unwrap();
        let second = block_on(store.list("s", &NoteQuery::default())).unwrap();
        assert_eq!(second[0].content, "two");
        assert_eq!(second[0].created_at, first[0].created_at);
        assert!(second[0].updated_at >= first[0].updated_at);
    }

    #[test]
    fn a_full_scope_evicts_its_least_recently_updated_note() {
        let store = InMemoryNotes::new().with_max_notes_per_scope(NonZeroUsize::new(2));
        block_on(store.put("s", Note::new("a", "1"))).unwrap();
        block_on(store.put("s", Note::new("b", "2"))).unwrap();
        // Updating "a" makes "b" the oldest; an update never evicts.
        block_on(store.put("s", Note::new("a", "3"))).unwrap();
        block_on(store.put("s", Note::new("c", "4"))).unwrap();
        assert_eq!(keys(&store, "s", &NoteQuery::default()), ["c", "a"]);
    }

    #[test]
    fn replace_all_lists_in_the_given_order_and_keeps_the_first_over_the_cap() {
        let store = InMemoryNotes::new().with_max_notes_per_scope(NonZeroUsize::new(3));
        block_on(store.put("s", Note::new("old", "gone"))).unwrap();
        let notes = ["z", "a", "z", "m", "b"].map(|k| Note::new(k, k));
        block_on(store.replace_all("s", notes.to_vec())).unwrap();
        assert_eq!(keys(&store, "s", &NoteQuery::default()), ["z", "a", "m"]);
        block_on(store.replace_all("s", Vec::new())).unwrap();
        assert_eq!(
            keys(&store, "s", &NoteQuery::default()),
            Vec::<String>::new()
        );
    }

    #[test]
    fn replace_all_keeps_creation_times_of_known_keys() {
        let store = InMemoryNotes::new();
        block_on(store.put("s", Note::new("k", "v"))).unwrap();
        let created = block_on(store.list("s", &NoteQuery::default())).unwrap()[0].created_at;
        block_on(store.replace_all("s", vec![Note::new("k", "w"), Note::new("n", "x")])).unwrap();
        let notes = block_on(store.list("s", &NoteQuery::default())).unwrap();
        assert_eq!(notes[0].created_at, created);
        assert!(notes[1].created_at.is_some());
    }

    #[test]
    fn empty_keys_are_refused_and_nothing_changes() {
        let store = InMemoryNotes::new();
        block_on(store.put("s", Note::new("k", "v"))).unwrap();
        let err = block_on(store.put("s", Note::new("", "v"))).unwrap_err();
        assert!(matches!(err, MemoryError::EmptyKey { backend } if backend == "memory"));
        let err = block_on(store.replace_all("s", vec![Note::new("a", "1"), Note::new("", "2")]));
        assert!(err.is_err());
        assert_eq!(keys(&store, "s", &NoteQuery::default()), ["k"]);
    }

    #[test]
    fn a_future_dropped_before_its_first_poll_changes_nothing() {
        let store = InMemoryNotes::new();
        block_on(store.put("s", Note::new("a", "1"))).unwrap();
        drop(store.put("s", Note::new("b", "2")));
        drop(store.delete("s", "a"));
        drop(store.replace_all("s", Vec::new()));
        assert_eq!(keys(&store, "s", &NoteQuery::default()), ["a"]);
    }

    #[test]
    fn delete_removes_one_note() {
        let store = InMemoryNotes::new();
        block_on(store.put("s", Note::new("a", "1"))).unwrap();
        block_on(store.put("s", Note::new("b", "2"))).unwrap();
        block_on(store.delete("s", "a")).unwrap();
        block_on(store.delete("s", "missing")).unwrap();
        assert_eq!(keys(&store, "s", &NoteQuery::default()), ["b"]);
    }
}
