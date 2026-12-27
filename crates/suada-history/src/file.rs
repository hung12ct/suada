//! [`FileSessions`]: one JSON file per session, in Go's
//! `FileSessionManager` format.

mod disk;

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher as _, Hasher as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use serde_json::value::RawValue;
use suada_core::{
    AsyncTask, BehaviorProfile, BoxFuture, InvalidKeyReason, Message, SessionError, SessionManager,
};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

use self::disk::{DiskError, Record, RecordOut, SessionOut};
use crate::catalog::{self, SessionCatalog, SessionMeta, SessionQuery};
use crate::clock::Clock;
use crate::memory::stored_prefix;
use crate::prompt::SystemPrompt;

const BACKEND: &str = "file";

/// Writes to one session wait on each other; keys share these locks by
/// hash, a fixed set rather than one per key ever seen.
const LOCK_STRIPES: usize = 64;

/// Sessions as JSON files in a directory, `<key>.json` each, in the format
/// of `FileSessionManager` in gopheragent, the Go library ("Go" below):
/// either library reads the sessions the other saved, and this one reads
/// legacy bare-`Session` files too. A file this store makes for a title or
/// tasks before the first save holds no history (`"messages": null`); Go
/// lists such a file with no messages. The [behavior
/// profile](BehaviorProfile) is Go's `behavior` field, so either library
/// reads the other's; forks copy it. It is also a [`SessionCatalog`].
///
/// Every call reads the file, so several of these stores, in one process
/// or several, can share the directory and see each other's writes (Go's
/// store caches what it read and does not), and memory does not grow with
/// the number of sessions. A write replaces the file atomically (a
/// temporary file, synced, renamed over it), so a crash leaves the old
/// session or the new one. Writes to one session from this store are
/// serialized; two processes writing the same session at once can lose
/// one of the writes. On Unix the directory and files are created
/// readable by their owner only. Files are written without indentation
/// (Go indents them; both read either).
///
/// The [system prompt](Self::with_system_prompt) works as in
/// [`InMemorySessions`](crate::InMemorySessions).
///
/// Keys become file names, so some are refused with
/// [`SessionError::InvalidKey`]: an empty key, one holding a path
/// separator (`/` or `\`) or a NUL, and on Windows one holding
/// `: < > " | ? *` or a control character, ending in a dot or a space, or
/// naming a device (`CON`, `NUL`, `COM1`, …). No key names a file outside
/// the directory. On a file system that ignores case (macOS and Windows by
/// default), keys that differ only in case name the same file: use keys
/// that are unique regardless of case there.
///
/// A title set before a session's first save is written at once, to a
/// file with no history that listings skip until the save (Go keeps it in
/// memory, so a restart in between forgets it).
///
/// ```
/// # tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
/// use suada_core::{Message, SessionManager};
/// use suada_history::FileSessions;
///
/// let dir = std::env::temp_dir().join(format!("suada-doc-{}", std::process::id()));
/// let store = FileSessions::new(&dir).with_system_prompt("You are terse.");
/// store.save_history("s-1", &[Message::system("old"), Message::user("hi")]).await?;
/// assert_eq!(
///     FileSessions::new(&dir).history("s-1").await?,
///     [Message::system("old"), Message::user("hi")],
/// );
/// # std::fs::remove_dir_all(&dir).unwrap();
/// # Ok::<(), suada_core::SessionError>(())
/// # }).unwrap();
/// ```
pub struct FileSessions {
    dir: Arc<Path>,
    prompt: SystemPrompt,
    clock: Arc<Clock>,
    hasher: RandomState,
    /// Made on first use, so a store that never writes allocates none.
    locks: [OnceLock<Arc<AsyncMutex<()>>>; LOCK_STRIPES],
}

impl FileSessions {
    /// A store of the sessions in `dir`, created at the first write.
    /// Nothing is read until a call needs it.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into().into(),
            prompt: SystemPrompt::default(),
            clock: Arc::default(),
            hasher: RandomState::new(),
            locks: std::array::from_fn(|_| OnceLock::new()),
        }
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

    /// The directory the sessions are in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file of `key`, or why `key` cannot have one.
    fn path(&self, key: &str) -> Result<PathBuf, SessionError> {
        match check_key(key) {
            Ok(()) => Ok(self.dir.join(format!("{key}.json"))),
            Err(reason) => Err(SessionError::InvalidKey {
                backend: BACKEND.into(),
                key: key.to_owned(),
                reason,
            }),
        }
    }

    /// The write lock of `key`, owned so it can move into the blocking
    /// task: a caller that drops its future does not release it before
    /// the write ends.
    ///
    /// Keys that differ only in case share a lock: a file system that
    /// ignores case gives them one file.
    async fn lock(&self, key: &str) -> OwnedMutexGuard<()> {
        let mut hasher = self.hasher.build_hasher();
        for c in key.chars().flat_map(char::to_lowercase) {
            hasher.write_u32(u32::from(c));
        }
        // The remainder is below LOCK_STRIPES, so it fits any usize.
        let stripe = usize::try_from(hasher.finish() % LOCK_STRIPES as u64).unwrap_or_default();
        let lock = self.locks.get(stripe).map_or_else(Arc::default, |slot| {
            Arc::clone(slot.get_or_init(Arc::default))
        });
        lock.lock_owned().await
    }

    async fn stored_messages(&self, key: &str) -> Result<Option<Vec<Message>>, SessionError> {
        let path = self.path(key)?;
        blocking(move || {
            let Some(bytes) = disk::read(&path)? else {
                return Ok(None);
            };
            let record = Record::parse(&path, &bytes)?;
            let Some(raw) = record.messages() else {
                return Ok(Some(Vec::new()));
            };
            serde_json::from_str(raw.get())
                .map(Some)
                .map_err(|e| DiskError::corrupt(&path, &e))
        })
        .await
    }

    /// Rewrites the file of `key` with what `change` makes of its record,
    /// under the key's lock. `change` gets the record (default when there
    /// is no file) and its tasks, and returns `None` to leave the file
    /// alone; the result says whether it was written.
    async fn update<F>(&self, key: &str, change: F) -> Result<bool, SessionError>
    where
        F: FnOnce(&mut Record<'_>, &mut BTreeMap<String, AsyncTask>, Change) -> Option<Update>
            + Send
            + 'static,
    {
        let path = self.path(key)?;
        let key = key.to_owned();
        let clock = Arc::clone(&self.clock);
        let guard = self.lock(&key).await;
        blocking(move || {
            let _guard = guard;
            // Under the lock, so a later write never stores an earlier time.
            let now = clock.now();
            let bytes = disk::read(&path)?;
            let mut record = match &bytes {
                Some(bytes) => Record::parse(&path, bytes)?,
                None => Record::default(),
            };
            let mut tasks = record.take_tasks();
            let at = Change {
                exists: bytes.is_some(),
                now,
            };
            let Some(update) = change(&mut record, &mut tasks, at) else {
                return Ok(false);
            };
            let messages = match &update.messages {
                Some(raw) => Some(&**raw),
                None => record.messages(),
            };
            let out = RecordOut {
                session: SessionOut {
                    key: &key,
                    messages,
                    async_tasks: &tasks,
                },
                behavior: record.behavior.as_deref(),
                behavior_covered: record.behavior.as_ref().and(record.behavior_covered),
                updated_at: record.updated_at,
                deleted_at: record.deleted_at,
                title: record.title.as_deref(),
            };
            disk::write(&path, &out)?;
            Ok(true)
        })
        .await
    }
}

/// Why `key` cannot name a file in the directory, if it cannot.
fn check_key(key: &str) -> Result<(), InvalidKeyReason> {
    if key.is_empty() {
        return Err(InvalidKeyReason::Empty);
    }
    let forbidden = |c: char| {
        matches!(c, '/' | '\\' | '\0')
            || (cfg!(windows)
                && (c.is_control() || matches!(c, ':' | '<' | '>' | '"' | '|' | '?' | '*')))
    };
    if let Some(c) = key.chars().find(|&c| forbidden(c)) {
        return Err(InvalidKeyReason::ForbiddenCharacter(c));
    }
    if cfg!(windows) && is_reserved_on_windows(key) {
        return Err(InvalidKeyReason::ReservedName);
    }
    Ok(())
}

/// Whether Windows cannot name a file `<key>.json` as asked: it drops a
/// trailing dot or space, and keeps device names (`CON`, `COM1`, …) for
/// devices whatever the extension.
fn is_reserved_on_windows(key: &str) -> bool {
    if key.ends_with(['.', ' ']) {
        return true;
    }
    let stem = key.split('.').next().unwrap_or(key).trim_end_matches(' ');
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ((upper.starts_with("COM") || upper.starts_with("LPT"))
        && upper.len() == 4
        && upper[3..]
            .chars()
            .all(|c| c.is_ascii_digit() || "¹²³".contains(c)))
}

/// What a change in [`FileSessions::update`] is made at.
#[derive(Clone, Copy)]
struct Change {
    /// Whether the file exists.
    exists: bool,
    /// The time of the write, taken under the key's lock.
    now: SystemTime,
}

/// What [`FileSessions::update`] writes besides the record it changed.
#[derive(Default)]
struct Update {
    /// New messages; `None` keeps the stored ones.
    messages: Option<Box<RawValue>>,
}

/// The listing entry of the file at `path`, `None` when it holds no
/// history.
fn meta_of(key: String, path: &Path) -> Result<Option<SessionMeta>, DiskError> {
    let Some(bytes) = disk::read(path)? else {
        return Ok(None);
    };
    let record = Record::parse(path, &bytes)?;
    if record.messages().is_none() {
        return Ok(None);
    }
    let mut meta = SessionMeta::new(key);
    meta.message_count = record.message_count(path)?;
    meta.updated_at = record.updated_at;
    meta.deleted_at = record.deleted_at;
    meta.title = record.title;
    Ok(Some(meta))
}

/// Every session file under `dir` whose key starts with `prefix`, as a
/// listing entry. A file that cannot be read is skipped with a warning, so
/// one bad file does not hide every other session.
fn list(dir: &Path, prefix: &str, include_deleted: bool) -> Result<Vec<SessionMeta>, DiskError> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(DiskError::io(dir)(e)),
    };
    let mut metas = Vec::new();
    for entry in entries {
        let entry = entry.map_err(DiskError::io(dir))?;
        let name = entry.file_name();
        let Some(key) = name.to_str().and_then(|n| n.strip_suffix(".json")) else {
            continue;
        };
        if !key.starts_with(prefix) {
            continue;
        }
        match meta_of(key.to_owned(), &entry.path()) {
            Ok(Some(meta)) if include_deleted || meta.deleted_at.is_none() => metas.push(meta),
            Ok(_) => {}
            Err(err) => tracing::warn!(
                error = &err as &dyn std::error::Error,
                "suada-history: skipping a session file"
            ),
        }
    }
    Ok(metas)
}

/// Runs `work` on the blocking pool: file I/O and decoding large histories
/// must not stall the async workers (C7).
async fn blocking<T, F>(work: F) -> Result<T, SessionError>
where
    F: FnOnce() -> Result<T, DiskError> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(storage)?
        .map_err(storage)
}

fn storage(source: impl std::error::Error + Send + Sync + 'static) -> SessionError {
    SessionError::Storage {
        backend: BACKEND.into(),
        source: Box::new(source),
    }
}

/// The messages as raw JSON, encoded on the calling task: copying them for
/// the blocking pool would cost about as much as encoding them.
fn encode(messages: &[Message]) -> Result<Box<RawValue>, SessionError> {
    serde_json::value::to_raw_value(messages).map_err(storage)
}

impl SessionManager for FileSessions {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        Box::pin(async move {
            let mut history = self.stored_messages(key).await?.unwrap_or_default();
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
            let raw = encode(messages)?;
            self.update(key, move |record, _, at| {
                record.updated_at = Some(at.now);
                Some(Update {
                    messages: Some(raw),
                })
            })
            .await
            .map(drop)
        })
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
        Box::pin(async move {
            let path = self.path(key)?;
            blocking(move || match disk::read(&path)? {
                Some(bytes) => Ok(Record::parse(&path, &bytes)?.take_tasks()),
                None => Ok(BTreeMap::new()),
            })
            .await
        })
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        let tasks = tasks.clone();
        Box::pin(async move {
            self.update(key, move |_, stored, _| {
                *stored = tasks;
                Some(Update::default())
            })
            .await
            .map(drop)
        })
    }

    fn finish_async_task<'a>(
        &'a self,
        key: &'a str,
        task: &'a AsyncTask,
    ) -> BoxFuture<'a, Result<bool, SessionError>> {
        let task = task.clone();
        Box::pin(async move {
            self.update(key, move |_, stored, _| {
                task.finish_in(stored).then(Update::default)
            })
            .await
        })
    }

    fn profile<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<BehaviorProfile>, SessionError>> {
        Box::pin(async move {
            let path = self.path(key)?;
            blocking(move || {
                let Some(bytes) = disk::read(&path)? else {
                    return Ok(None);
                };
                let record = Record::parse(&path, &bytes)?;
                let covered = record.behavior_covered.unwrap_or_default();
                Ok(record
                    .behavior
                    .map(|text| BehaviorProfile::new(text, covered)))
            })
            .await
        })
    }

    /// Writes the profile to Go's `behavior` field, which Go reads into
    /// its prompt, and how much it has read to a field of ours. The update
    /// time stays: a profile is not activity in the session.
    fn save_profile<'a>(
        &'a self,
        key: &'a str,
        profile: &'a BehaviorProfile,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        let profile = profile.clone();
        Box::pin(async move {
            self.update(key, move |record, _, _| {
                // Only for a saved session: a summary that ends after a
                // delete must not bring the session back.
                record.messages()?;
                let empty = profile.text.is_empty();
                record.behavior = (!empty).then_some(profile.text);
                record.behavior_covered = (!empty).then_some(profile.covered);
                Some(Update::default())
            })
            .await
            .map(drop)
        })
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let path = self.path(key)?;
            let guard = self.lock(key).await;
            blocking(move || {
                let _guard = guard;
                disk::remove(&path)
            })
            .await
        })
    }

    fn fork<'a>(
        &'a self,
        from: &'a str,
        at: usize,
        to: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let source = self.path(from)?;
            let prompt = self.prompt.clone();
            let (kept, behavior, covered) = blocking(move || {
                let Some(bytes) = disk::read(&source)? else {
                    return Ok(None);
                };
                let record = Record::parse(&source, &bytes)?;
                let Some(raw) = record.messages() else {
                    return Ok(None);
                };
                let stored: Vec<Message> =
                    serde_json::from_str(raw.get()).map_err(|e| DiskError::corrupt(&source, &e))?;
                let prefix = stored_prefix(&prompt, &stored, at);
                let kept = serde_json::value::to_raw_value(prefix)
                    .map_err(|e| DiskError::encode(&source, &e))?;
                // Every message the branch keeps was read, at most.
                let covered = record.behavior_covered.map(|c| c.min(prefix.len()));
                Ok(Some((kept, record.behavior, covered)))
            })
            .await?
            .ok_or_else(|| SessionError::NotFound {
                backend: BACKEND.into(),
                key: from.to_owned(),
            })?;
            self.update(to, move |record, tasks, at| {
                *record = Record::default();
                tasks.clear();
                record.behavior = behavior;
                record.behavior_covered = covered;
                record.updated_at = Some(at.now);
                Some(Update {
                    messages: Some(kept),
                })
            })
            .await
            .map(drop)
        })
    }
}

impl SessionCatalog for FileSessions {
    fn query<'a>(
        &'a self,
        prefix: &'a str,
        query: &'a SessionQuery,
    ) -> BoxFuture<'a, Result<Vec<SessionMeta>, SessionError>> {
        Box::pin(async move {
            let dir = Arc::clone(&self.dir);
            let (prefix_owned, include_deleted) = (prefix.to_owned(), query.include_deleted);
            let metas = blocking(move || list(&dir, &prefix_owned, include_deleted)).await?;
            Ok(catalog::page(metas, query))
        })
    }

    fn set_title<'a>(
        &'a self,
        key: &'a str,
        title: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let title = title.filter(|t| !t.is_empty()).map(str::to_owned);
            self.update(key, move |record, _, at| {
                // A title for a session not saved yet gets a file with no
                // history: listings skip it until the first save.
                (at.exists || title.is_some()).then(|| {
                    record.title = title;
                    Update::default()
                })
            })
            .await
            .map(drop)
        })
    }

    fn soft_delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            self.update(key, move |record, _, at| {
                (record.messages().is_some() && record.deleted_at.is_none()).then(|| {
                    record.deleted_at = Some(at.now);
                    Update::default()
                })
            })
            .await
            .map(drop)
        })
    }

    fn restore<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            self.update(key, |record, _, _| {
                record.deleted_at.take().map(|_| Update::default())
            })
            .await
            .map(drop)
        })
    }

    fn purge_deleted_before(
        &self,
        before: SystemTime,
    ) -> BoxFuture<'_, Result<usize, SessionError>> {
        Box::pin(async move {
            let dir = Arc::clone(&self.dir);
            let listed = blocking(move || list(&dir, "", true)).await?;
            let mut purged = 0;
            for meta in listed {
                if meta.deleted_at.is_none_or(|at| at >= before) {
                    continue;
                }
                // Checked again under the lock: it may have been restored
                // since it was listed.
                let path = self.path(&meta.key)?;
                let guard = self.lock(&meta.key).await;
                let removed = blocking(move || {
                    let _guard = guard;
                    let still = meta_of(meta.key, &path)?
                        .is_some_and(|m| m.deleted_at.is_some_and(|at| at < before));
                    if still {
                        disk::remove(&path)?;
                    }
                    Ok(still)
                })
                .await?;
                purged += usize::from(removed);
            }
            Ok(purged)
        })
    }
}

impl fmt::Debug for FileSessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the locks and hasher say nothing useful.
        f.debug_struct("FileSessions")
            .field("dir", &self.dir)
            .field("system_prompt", &self.prompt.text())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
