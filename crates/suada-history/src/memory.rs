//! [`InMemorySessions`]: sessions in a process-local map.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime};

use suada_core::{
    AsyncTask, BehaviorProfile, BoxFuture, Message, SessionError, SessionManager, safe_prefix_len,
};
use tokio::time::Instant;

use crate::catalog::{self, SessionCatalog, SessionMeta, SessionQuery};
use crate::clock::Clock;
use crate::prompt::SystemPrompt;

const BACKEND: &str = "memory";

/// Sessions kept in memory, lost when the process exits: for tests, demos
/// and short-lived agents. It is also a [`SessionCatalog`].
///
/// With a [system prompt](Self::with_system_prompt), every read starts
/// with it: a session never saved reads as just the prompt, and a stored
/// history that opens with a system message reads with that message's text
/// replaced, so changing the prompt reaches existing sessions on their next
/// turn. A history that opens with a compaction record (a system message
/// holding the summary of what came before) keeps it, with the prompt read
/// in front. Writes store exactly what they are given.
///
/// With an [idle TTL](Self::with_idle_ttl), sessions nobody reads or writes
/// for that long are dropped by the next write (or
/// [`evict_idle`](Self::evict_idle)), so a long-running server does not
/// keep every conversation it ever had. Until then they stay readable and
/// listed.
///
/// ```
/// # futures_executor::block_on(async {
/// use suada_core::{Message, SessionManager};
/// use suada_history::InMemorySessions;
///
/// let store = InMemorySessions::new().with_system_prompt("You are terse.");
/// assert_eq!(store.history("s-1").await?, [Message::system("You are terse.")]);
///
/// store.save_history("s-1", &[Message::system("old"), Message::user("hi")]).await?;
/// assert_eq!(store.history("s-1").await?[0].content, "You are terse.");
/// # Ok::<(), suada_core::SessionError>(())
/// # }).unwrap();
/// ```
#[derive(Default)]
pub struct InMemorySessions {
    prompt: SystemPrompt,
    idle_ttl: Option<Duration>,
    clock: Clock,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    sessions: HashMap<String, Entry>,
    /// When the idle sessions were last dropped.
    swept: Option<Instant>,
}

struct Entry {
    /// `None` until a history is saved: an entry may hold only a title or
    /// tasks, and is not listed then.
    // `Arc` so a read clones the history outside the lock (C3).
    messages: Option<Arc<[Message]>>,
    tasks: BTreeMap<String, AsyncTask>,
    updated_at: Option<SystemTime>,
    deleted_at: Option<SystemTime>,
    title: Option<String>,
    profile: Option<BehaviorProfile>,
    used: Instant,
}

impl Entry {
    fn new(used: Instant) -> Self {
        Self {
            messages: None,
            tasks: BTreeMap::new(),
            updated_at: None,
            deleted_at: None,
            title: None,
            profile: None,
            used,
        }
    }

    fn meta(&self, key: &str, messages: &[Message]) -> SessionMeta {
        let mut meta = SessionMeta::new(key);
        meta.updated_at = self.updated_at;
        meta.message_count = messages.len();
        meta.title.clone_from(&self.title);
        meta.deleted_at = self.deleted_at;
        meta
    }
}

impl InMemorySessions {
    /// An empty store with no system prompt.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts every read with `prompt`; see the type-level docs.
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt.set_text(prompt.into());
        self
    }

    /// Stamps the system prompt with `version`, as an HTML comment in front
    /// of it (`<!-- prompt-version:v3 -->`) that the model ignores and an
    /// operator can search stored sessions for, to see which version of
    /// the prompt each one ran. Needs a
    /// [system prompt](Self::with_system_prompt); an empty version stamps
    /// nothing.
    #[must_use]
    pub fn with_prompt_version(mut self, version: impl Into<String>) -> Self {
        self.prompt.set_version(version.into());
        self
    }

    /// Drops the sessions not read or written for `ttl`: each write drops
    /// those idle longer, at most once every `ttl / 4`, and
    /// [`evict_idle`](Self::evict_idle) drops them at once.
    #[must_use]
    pub fn with_idle_ttl(mut self, ttl: Duration) -> Self {
        self.idle_ttl = Some(ttl);
        self
    }

    /// Drops the sessions idle longer than the [TTL](Self::with_idle_ttl),
    /// titles and tasks included, and returns how many. Without a TTL,
    /// drops nothing.
    pub fn evict_idle(&self) -> usize {
        let Some(ttl) = self.idle_ttl else { return 0 };
        let mut state = self.lock();
        let now = Instant::now();
        state.swept = Some(now);
        let before = state.sessions.len();
        state
            .sessions
            .retain(|_, entry| now.saturating_duration_since(entry.used) <= ttl);
        before - state.sessions.len()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Every critical section leaves the map consistent before anything
        // that could panic, so a poisoned lock holds valid state.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The entry of `key` for a write, created if missing, after dropping
    /// idle sessions when a sweep is due.
    fn entry<'s>(&self, state: &'s mut State, key: &str) -> &'s mut Entry {
        let now = Instant::now();
        if let Some(ttl) = self.idle_ttl
            && state
                .swept
                .is_none_or(|at| now.saturating_duration_since(at) >= ttl / 4)
        {
            state.swept = Some(now);
            state
                .sessions
                .retain(|_, entry| now.saturating_duration_since(entry.used) <= ttl);
        }
        let entry = state
            .sessions
            .entry(key.to_owned())
            .or_insert_with(|| Entry::new(now));
        entry.used = now;
        entry
    }

    /// The stored messages of `key`, marking it used.
    fn stored(&self, key: &str) -> Option<Arc<[Message]>> {
        let mut state = self.lock();
        let entry = state.sessions.get_mut(key)?;
        entry.used = Instant::now();
        entry.messages.clone()
    }

    fn read(&self, key: &str) -> Vec<Message> {
        let mut history = self.stored(key).map(|h| h.to_vec()).unwrap_or_default();
        self.prompt.apply(&mut history);
        history
    }

    fn fork_now(&self, from: &str, at: usize, to: &str) -> Result<(), SessionError> {
        let source = self.lock().sessions.get_mut(from).and_then(|entry| {
            entry.used = Instant::now();
            Some((entry.messages.clone()?, entry.profile.clone()))
        });
        let (stored, profile) = source.ok_or_else(|| SessionError::NotFound {
            backend: BACKEND.into(),
            key: from.to_owned(),
        })?;
        let kept: Arc<[Message]> = stored_prefix(&self.prompt, &stored, at).into();
        let kept_len = kept.len();
        let mut state = self.lock();
        // Under the lock, so a later write never stores an earlier time.
        let updated_at = self.clock.now();
        let entry = self.entry(&mut state, to);
        *entry = Entry::new(entry.used);
        entry.messages = Some(kept);
        entry.updated_at = Some(updated_at);
        // Every message the branch keeps was read, at most.
        entry.profile = profile.map(|mut p| {
            p.covered = p.covered.min(kept_len);
            p
        });
        Ok(())
    }

    fn save_now(&self, key: &str, messages: &[Message]) {
        let history: Arc<[Message]> = messages.into();
        let mut state = self.lock();
        let updated_at = self.clock.now();
        let entry = self.entry(&mut state, key);
        entry.messages = Some(history);
        entry.updated_at = Some(updated_at);
    }

    fn tasks_now(&self, key: &str) -> BTreeMap<String, AsyncTask> {
        let mut state = self.lock();
        state
            .sessions
            .get_mut(key)
            .map_or_else(BTreeMap::new, |entry| {
                entry.used = Instant::now();
                entry.tasks.clone()
            })
    }

    fn query_now(&self, prefix: &str, query: &SessionQuery) -> Vec<SessionMeta> {
        let state = self.lock();
        let metas = state
            .sessions
            .iter()
            .filter(|(key, entry)| {
                key.starts_with(prefix) && (query.include_deleted || entry.deleted_at.is_none())
            })
            .filter_map(|(key, entry)| Some(entry.meta(key, entry.messages.as_deref()?)))
            .collect();
        drop(state);
        catalog::page(metas, query)
    }

    fn soft_delete_now(&self, key: &str) {
        let mut state = self.lock();
        let now = self.clock.now();
        if let Some(entry) = state.sessions.get_mut(key)
            && entry.messages.is_some()
        {
            entry.deleted_at.get_or_insert(now);
        }
    }

    fn purge_now(&self, before: SystemTime) -> usize {
        let mut state = self.lock();
        let count = state.sessions.len();
        state
            .sessions
            .retain(|_, entry| entry.deleted_at.is_none_or(|at| at >= before));
        count - state.sessions.len()
    }
}

/// The part of `stored` a fork at `at` keeps: `at` indexes the history as
/// a read returns it, the prompt applied, and moves back to a safe
/// boundary there; a prompt read in front of the stored history is not
/// part of what is copied. That prompt is a system message, which the
/// boundary never crosses, so snapping the stored history one index lower
/// gives the same cut.
pub(crate) fn stored_prefix<'m>(
    prompt: &SystemPrompt,
    stored: &'m [Message],
    at: usize,
) -> &'m [Message] {
    let added = usize::from(prompt.prepends(stored));
    let end = safe_prefix_len(stored, at.saturating_sub(added));
    stored.get(..end).unwrap_or_default()
}

// Every method does its work when polled, as a store doing I/O would: a
// future dropped unpolled changes nothing.
impl SessionManager for InMemorySessions {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        Box::pin(async move { Ok(self.read(key)) })
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            self.save_now(key, messages);
            Ok(())
        })
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
        Box::pin(async move { Ok(self.tasks_now(key)) })
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let tasks = tasks.clone();
            let mut state = self.lock();
            self.entry(&mut state, key).tasks = tasks;
            Ok(())
        })
    }

    fn finish_async_task<'a>(
        &'a self,
        key: &'a str,
        task: &'a AsyncTask,
    ) -> BoxFuture<'a, Result<bool, SessionError>> {
        Box::pin(async move {
            let mut state = self.lock();
            Ok(state.sessions.get_mut(key).is_some_and(|entry| {
                entry.used = Instant::now();
                task.finish_in(&mut entry.tasks)
            }))
        })
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let removed = self.lock().sessions.remove(key);
            // The history is freed outside the lock.
            drop(removed);
            Ok(())
        })
    }

    fn fork<'a>(
        &'a self,
        from: &'a str,
        at: usize,
        to: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move { self.fork_now(from, at, to) })
    }

    fn profile<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<BehaviorProfile>, SessionError>> {
        Box::pin(async move {
            let mut state = self.lock();
            Ok(state.sessions.get_mut(key).and_then(|entry| {
                entry.used = Instant::now();
                entry.profile.clone()
            }))
        })
    }

    fn save_profile<'a>(
        &'a self,
        key: &'a str,
        profile: &'a BehaviorProfile,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            // An empty profile is none, as in the file store.
            let profile = (!profile.text.is_empty()).then(|| profile.clone());
            let mut state = self.lock();
            // Only for a saved session: a summary that ends after a delete
            // must not bring the session back.
            if let Some(entry) = state.sessions.get_mut(key)
                && entry.messages.is_some()
            {
                entry.used = Instant::now();
                entry.profile = profile;
            }
            Ok(())
        })
    }
}

impl SessionCatalog for InMemorySessions {
    fn query<'a>(
        &'a self,
        prefix: &'a str,
        query: &'a SessionQuery,
    ) -> BoxFuture<'a, Result<Vec<SessionMeta>, SessionError>> {
        Box::pin(async move { Ok(self.query_now(prefix, query)) })
    }

    fn set_title<'a>(
        &'a self,
        key: &'a str,
        title: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let title = title.filter(|t| !t.is_empty()).map(str::to_owned);
            let mut state = self.lock();
            self.entry(&mut state, key).title = title;
            Ok(())
        })
    }

    fn soft_delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            self.soft_delete_now(key);
            Ok(())
        })
    }

    fn restore<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            if let Some(entry) = self.lock().sessions.get_mut(key) {
                entry.deleted_at = None;
            }
            Ok(())
        })
    }

    fn purge_deleted_before(
        &self,
        before: SystemTime,
    ) -> BoxFuture<'_, Result<usize, SessionError>> {
        Box::pin(async move { Ok(self.purge_now(before)) })
    }
}

impl fmt::Debug for InMemorySessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: histories are large; the count is what helps.
        f.debug_struct("InMemorySessions")
            .field("system_prompt", &self.prompt.text())
            .field("idle_ttl", &self.idle_ttl)
            .field("sessions", &self.lock().sessions.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
