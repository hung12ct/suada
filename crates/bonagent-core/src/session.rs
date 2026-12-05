//! Persisted session records.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::message::Message;
use crate::wire;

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
