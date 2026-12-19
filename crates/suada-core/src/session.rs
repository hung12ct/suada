//! Persisted session records and the storage contract the loop uses.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::error::Error as StdError;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::llm::BoxFuture;
use crate::message::Message;
use crate::wire;

/// Where an agent stores its conversations.
///
/// The loop reads a session's history once when a run starts and saves the
/// whole history after every step, so a run that is cut off (a crash, or a
/// dropped stream) leaves the last completed step stored. The trait is
/// object-safe: the loop holds an `Arc<dyn SessionManager>`.
pub trait SessionManager: Send + Sync {
    /// The stored history of the session `key`. A session never saved has
    /// an empty history, or just the system prompt for backends that seed
    /// one.
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>>;

    /// Replaces the stored history of `key` with `messages`. Atomic: after
    /// a failure, or when the future is dropped, either the old history or
    /// the new one is stored, never a mix.
    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>>;
}

impl<S: SessionManager + ?Sized> SessionManager for Arc<S> {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        (**self).history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        (**self).save_history(key, messages)
    }
}

impl<S: SessionManager + ?Sized> SessionManager for Box<S> {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        (**self).history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        (**self).save_history(key, messages)
    }
}

/// A [`SessionManager`] call failed. `backend` names the store and prefixes
/// the message.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SessionError {
    /// The backend could not read or write.
    #[error("{backend}: session storage failed")]
    Storage {
        /// Backend name (`memory`, `file`, `mysql`, …).
        backend: Cow<'static, str>,
        /// Underlying error.
        source: Box<dyn StdError + Send + Sync>,
    },
}

/// A session and its full message history, as storage backends persist it.
///
/// `async_tasks` is a [`BTreeMap`] so the encoding is byte-stable: Go's
/// `encoding/json` also writes map keys in sorted order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Session {
    /// Session key.
    pub key: String,
    /// Every message, at full fidelity.
    #[serde(default, deserialize_with = "wire::null_as_default")]
    pub messages: Vec<Message>,
    /// Background tasks started from this session, by task ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub async_tasks: BTreeMap<String, AsyncTask>,
}

impl Session {
    /// An empty session.
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            ..Self::default()
        }
    }
}

/// A background task started from a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AsyncTask {
    /// Task ID, unique within the session.
    pub task_id: String,
    /// Name of the agent running it.
    pub agent_name: String,
    /// Lifecycle state.
    pub status: TaskStatus,
    /// Final output (or error text) once finished.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub result: String,
}

impl AsyncTask {
    /// A task in the [`TaskStatus::Running`] state.
    pub fn running(task_id: impl Into<String>, agent_name: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            agent_name: agent_name.into(),
            status: TaskStatus::Running,
            result: String::new(),
        }
    }
}

/// Lifecycle state of an [`AsyncTask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum TaskStatus {
    /// Still executing.
    Running,
    /// Finished with a result.
    Success,
    /// Finished with an error.
    Error,
    /// Stopped on request.
    Cancelled,
    /// Lost to a process restart before finishing.
    Interrupted,
}
