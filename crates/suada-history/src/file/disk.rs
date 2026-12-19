//! The session file: Go's `fileSessionWrapper`, read and written.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use suada_core::AsyncTask;

/// Why a file operation failed. Display names the file, never its
/// content: a JSON error can quote what a user or the model wrote.
#[derive(Debug, thiserror::Error)]
pub(crate) enum DiskError {
    #[error("file: {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("file: {} is not a session file ({category} error at line {line}, column {column})", path.display())]
    Corrupt {
        path: PathBuf,
        category: &'static str,
        line: usize,
        column: usize,
    },
    /// Encoding failed: a message that JSON cannot hold.
    #[error("file: cannot encode the session for {}", path.display())]
    Encode { path: PathBuf },
}

impl DiskError {
    pub(crate) fn io(path: &Path) -> impl FnOnce(io::Error) -> Self + '_ {
        move |source| Self::Io {
            path: path.to_owned(),
            source,
        }
    }

    /// The source is dropped: its text can quote the value.
    pub(crate) fn encode(path: &Path, _: &serde_json::Error) -> Self {
        Self::Encode {
            path: path.to_owned(),
        }
    }

    pub(crate) fn corrupt(path: &Path, err: &serde_json::Error) -> Self {
        let category = match err.classify() {
            serde_json::error::Category::Io => "read",
            serde_json::error::Category::Syntax => "syntax",
            serde_json::error::Category::Data => "data",
            serde_json::error::Category::Eof => "truncation",
        };
        Self::Corrupt {
            path: path.to_owned(),
            category,
            line: err.line(),
            column: err.column(),
        }
    }
}

/// A session file as read: Go's wrapper (`{"session": {...}, "behavior",
/// "updated_at", "deleted_at", "title"}`), or the bare `Session` older Go
/// versions wrote, whose fields sit at the top. The messages stay raw
/// JSON, borrowed from the file's bytes, until something needs them.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct Record<'a> {
    #[serde(borrow, default)]
    session: Option<SessionPart<'a>>,
    /// Legacy: the messages of a bare `Session`.
    #[serde(borrow, default)]
    messages: Option<&'a RawValue>,
    /// Legacy: the tasks of a bare `Session`.
    #[serde(default)]
    async_tasks: Option<BTreeMap<String, AsyncTask>>,
    #[serde(default)]
    pub(crate) behavior: Option<String>,
    /// Ours: how many messages the behavior summary has read. Go neither
    /// reads nor keeps it.
    #[serde(default)]
    pub(crate) behavior_covered: Option<usize>,
    #[serde(default, with = "suada_core::rfc3339")]
    pub(crate) updated_at: Option<SystemTime>,
    #[serde(default, with = "suada_core::rfc3339")]
    pub(crate) deleted_at: Option<SystemTime>,
    #[serde(default)]
    pub(crate) title: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct SessionPart<'a> {
    #[serde(borrow, default)]
    messages: Option<&'a RawValue>,
    #[serde(default)]
    async_tasks: Option<BTreeMap<String, AsyncTask>>,
}

impl<'a> Record<'a> {
    pub(crate) fn parse(path: &Path, bytes: &'a [u8]) -> Result<Self, DiskError> {
        let mut record: Self =
            serde_json::from_slice(bytes).map_err(|e| DiskError::corrupt(path, &e))?;
        // Go writes "" for no behavior or title only by omitting it; read
        // an empty one as none all the same.
        record.behavior = record.behavior.filter(|b| !b.is_empty());
        if record.behavior.is_none() {
            record.behavior_covered = None;
        }
        record.title = record.title.filter(|t| !t.is_empty());
        Ok(record)
    }

    /// The stored messages, raw; `None` when no history was ever saved:
    /// a file this store made for tasks or a title alone holds `null`
    /// (Go writes `[]` there, and such a Go file lists with no messages).
    pub(crate) fn messages(&self) -> Option<&'a RawValue> {
        match &self.session {
            Some(session) => session.messages,
            None => self.messages,
        }
        .filter(|raw| raw.get() != "null")
    }

    pub(crate) fn take_tasks(&mut self) -> BTreeMap<String, AsyncTask> {
        match &mut self.session {
            Some(session) => session.async_tasks.take(),
            None => self.async_tasks.take(),
        }
        .unwrap_or_default()
    }

    /// How many messages are stored, counted without decoding them.
    pub(crate) fn message_count(&self, path: &Path) -> Result<usize, DiskError> {
        let Some(raw) = self.messages() else {
            return Ok(0);
        };
        // A zero-sized element: the vector never allocates.
        let items: Vec<serde::de::IgnoredAny> =
            serde_json::from_str(raw.get()).map_err(|e| DiskError::corrupt(path, &e))?;
        Ok(items.len())
    }
}

/// A session file as written, in Go's wrapper shape.
#[derive(Debug, Serialize)]
pub(crate) struct RecordOut<'a> {
    pub(crate) session: SessionOut<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) behavior: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) behavior_covered: Option<usize>,
    /// Go writes it always.
    #[serde(with = "suada_core::rfc3339")]
    pub(crate) updated_at: Option<SystemTime>,
    #[serde(skip_serializing_if = "Option::is_none", with = "suada_core::rfc3339")]
    pub(crate) deleted_at: Option<SystemTime>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) title: Option<&'a str>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SessionOut<'a> {
    pub(crate) key: &'a str,
    /// `None` writes `null`: no history saved yet.
    pub(crate) messages: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) async_tasks: &'a BTreeMap<String, AsyncTask>,
}

/// The bytes of `path`, `None` when there is no such file.
pub(crate) fn read(path: &Path) -> Result<Option<Vec<u8>>, DiskError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(DiskError::io(path)(e)),
    }
}

/// Replaces `path` with `record`, atomically: the bytes go to a temporary
/// file in the same directory, reach the disk, and are renamed over
/// `path`, so a crash leaves the old file or the new one. The directory is
/// created on first use.
pub(crate) fn write(path: &Path, record: &RecordOut<'_>) -> Result<(), DiskError> {
    let bytes = serde_json::to_vec(record).map_err(|e| DiskError::encode(path, &e))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let (tmp, mut file) = match create_temp(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            create_dir(dir).map_err(DiskError::io(dir))?;
            create_temp(dir)
        }
        other => other,
    }
    .map_err(DiskError::io(dir))?;
    let written = file
        .write_all(&bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&tmp, path));
    if let Err(e) = written {
        drop(file);
        // Best effort: the error that matters is the write's.
        let _ = fs::remove_file(&tmp);
        return Err(DiskError::io(path)(e));
    }
    // The file is in place; only its durability across a crash is not
    // confirmed. Failing the save now would report as lost a history that
    // was written.
    if let Err(err) = sync_dir(dir) {
        tracing::warn!(
            error = &err as &dyn std::error::Error,
            dir = %dir.display(),
            "suada-history: session saved, directory not synced"
        );
    }
    Ok(())
}

/// Creates `dir` and its parents, private to its owner on Unix (its file
/// names are session keys, often user IDs), and syncs the parent so the
/// new directory survives a crash.
fn create_dir(dir: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)?;
    match dir.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => sync_dir(parent),
        _ => Ok(()),
    }
}

/// Removes `path`; a file already gone is not an error.
pub(crate) fn remove(path: &Path) -> Result<(), DiskError> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(DiskError::io(path)(e)),
        _ => Ok(()),
    }
}

/// A new file in `dir` no one else opened, readable by its owner only (a
/// session holds a user's conversation). The name starts with a dot and
/// does not end in `.json`, so listings skip it.
fn create_temp(dir: &Path) -> io::Result<(PathBuf, File)> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    loop {
        let tmp = dir.join(format!(".session-{:016x}.tmp", fastrand::u64(..)));
        match options.open(&tmp) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            other => return other.map(|file| (tmp, file)),
        }
    }
}

/// Makes a rename in `dir` durable: on Unix the directory entry is only
/// on disk once the directory itself is synced.
fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_name_the_file_but_never_quote_it() {
        let path = Path::new("/sessions/k.json");
        let bytes = br#"{"session": {"key": "k", "messages": [{"role": 7, "content": "my card is 4111"}]}}"#;
        let record = Record::parse(path, bytes).unwrap();
        let err =
            serde_json::from_str::<Vec<suada_core::Message>>(record.messages().unwrap().get())
                .unwrap_err();
        let text = DiskError::corrupt(path, &err).to_string();
        assert!(text.contains("/sessions/k.json"), "{text}");
        assert!(!text.contains("4111"), "{text}");
    }

    #[test]
    fn null_messages_are_no_history_and_empty_texts_are_none() {
        let path = Path::new("k.json");
        let bytes = br#"{"session": {"key": "k", "messages": null}, "behavior": "", "title": ""}"#;
        let record = Record::parse(path, bytes).unwrap();
        assert!(record.messages().is_none());
        assert_eq!(record.message_count(path).unwrap(), 0);
        assert_eq!((record.behavior, record.title), (None, None));
    }

    #[test]
    fn a_legacy_bare_session_reads_its_fields_from_the_top() {
        let path = Path::new("k.json");
        let bytes = br#"{"key": "k", "messages": [{"role": "user", "content": "hi"}],
            "async_tasks": {"t": {"task_id": "t", "agent_name": "w", "status": "running"}}}"#;
        let mut record = Record::parse(path, bytes).unwrap();
        assert_eq!(record.message_count(path).unwrap(), 1);
        assert_eq!(record.take_tasks().len(), 1);
    }
}
