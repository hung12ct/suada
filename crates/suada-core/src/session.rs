//! Persisted session records and the storage contract the loop uses.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::error::Error as StdError;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::llm::BoxFuture;
use crate::message::{Message, Role};
use crate::repair::safe_prefix_len;
use crate::wire;

/// Where an agent stores its conversations.
///
/// The loop reads a session's history once when a run starts and saves the
/// whole history after every step, so a run that is cut off (a crash, or a
/// dropped stream) leaves the last completed step stored. The trait is
/// object-safe: the loop holds an `Arc<dyn SessionManager>`.
///
/// Listing, titles and soft deletion are a separate capability, for the
/// stores that have them (`suada_history::SessionCatalog`).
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

    /// The background tasks started from the session `key`, by task ID;
    /// empty for a session that has none.
    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>>;

    /// Replaces the background tasks of `key` with `tasks`, atomically as
    /// [`save_history`](Self::save_history). The history is left as it is.
    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a BTreeMap<String, AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>>;

    /// Records how a background task of `key` ended: replaces the record
    /// of [`task_id`](AsyncTask::task_id) with `task`, unless there is none
    /// or it [is final](TaskStatus::is_final). Returns whether it did.
    /// A task ending after its session was deleted does not bring it back.
    ///
    /// The provided method reads the tasks, then saves them. Override it to
    /// do both in one step: with the provided one, a delete or another
    /// process's save that lands in between is undone.
    fn finish_async_task<'a>(
        &'a self,
        key: &'a str,
        task: &'a AsyncTask,
    ) -> BoxFuture<'a, Result<bool, SessionError>> {
        Box::pin(async move {
            let mut tasks = self.async_tasks(key).await?;
            if !task.finish_in(&mut tasks) {
                return Ok(false);
            }
            self.save_async_tasks(key, &tasks).await?;
            Ok(true)
        })
    }

    /// Removes everything stored for `key`, for good. Removing a session
    /// that does not exist succeeds.
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>>;

    /// Copies the session `from` into the session `to`, up to message `at`:
    /// a branch of the conversation. `at` indexes the history as
    /// [`history`](Self::history) returns it, and moves back to a
    /// [safe boundary](crate::safe_prefix_len) so the branch never ends in
    /// the middle of a tool turn; past the end, the whole history is
    /// copied. Whatever `to` held is replaced. A store that keeps more per
    /// session than the messages (a summary of the user) copies it too;
    /// background tasks and the title are not copied, as they belong to
    /// the original.
    ///
    /// The provided method saves the prefix [`history`](Self::history)
    /// returns, then the [profile](Self::profile), if there is one.
    ///
    /// # Errors
    ///
    /// [`SessionError::NotFound`] when `from` has never been saved (by the
    /// provided method: when its history is empty or only a system
    /// message), and the store's errors.
    fn fork<'a>(
        &'a self,
        from: &'a str,
        at: usize,
        to: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        Box::pin(async move {
            let history = self.history(from).await?;
            if matches!(
                history.as_slice(),
                [] | [Message {
                    role: Role::System,
                    ..
                }]
            ) {
                return Err(SessionError::NotFound {
                    backend: Cow::Borrowed("session"),
                    key: from.to_owned(),
                });
            }
            let kept = history
                .get(..safe_prefix_len(&history, at))
                .unwrap_or_default();
            self.save_history(to, kept).await?;
            let profile = match self.profile(from).await {
                Ok(profile) => profile,
                Err(SessionError::Unsupported { .. }) => None,
                Err(err) => return Err(err),
            };
            match profile {
                // Every message the branch keeps was read, at most.
                Some(mut profile) => {
                    profile.covered = profile.covered.min(kept.len());
                    self.save_profile(to, &profile).await
                }
                None => Ok(()),
            }
        })
    }

    /// The [behavior profile](BehaviorProfile) of `key`, if one was saved.
    ///
    /// # Errors
    ///
    /// [`SessionError::Unsupported`] from the provided method (a store
    /// without profiles), and the store's errors.
    fn profile<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<BehaviorProfile>, SessionError>> {
        let _ = key;
        Box::pin(std::future::ready(Err(SessionError::Unsupported {
            operation: "profile",
        })))
    }

    /// Replaces the behavior profile of `key`, atomically as
    /// [`save_history`](Self::save_history). The history is left as it is.
    /// A session with no saved history gets none: a summary finishing
    /// after its session was deleted does not bring it back.
    ///
    /// # Errors
    ///
    /// [`SessionError::Unsupported`] from the provided method, and the
    /// store's errors.
    fn save_profile<'a>(
        &'a self,
        key: &'a str,
        profile: &'a BehaviorProfile,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        let _ = (key, profile);
        Box::pin(std::future::ready(Err(SessionError::Unsupported {
            operation: "save_profile",
        })))
    }
}

/// What a model learned about the user of a session: their style, depth,
/// interests and the answers they prefer, merged across the session's
/// runs. An agent with a profile summarizer joins it to the system prompt
/// of every request; it is never part of the stored history.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BehaviorProfile {
    /// The profile, a paragraph.
    pub text: String,
    /// How many messages of the history the profile has read: the next
    /// summary reads from there.
    pub covered: usize,
}

impl BehaviorProfile {
    /// A profile reading `text` that has read `covered` messages.
    pub fn new(text: impl Into<String>, covered: usize) -> Self {
        Self {
            text: text.into(),
            covered,
        }
    }
}

/// Forwards every method, so a store shared or boxed is still one.
macro_rules! forward_session_manager {
    ($ty:ty) => {
        impl<S: SessionManager + ?Sized> SessionManager for $ty {
            fn history<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
                (**self).history(key)
            }

            fn save_history<'a>(
                &'a self,
                key: &'a str,
                messages: &'a [Message],
            ) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).save_history(key, messages)
            }

            fn async_tasks<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<BTreeMap<String, AsyncTask>, SessionError>> {
                (**self).async_tasks(key)
            }

            fn save_async_tasks<'a>(
                &'a self,
                key: &'a str,
                tasks: &'a BTreeMap<String, AsyncTask>,
            ) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).save_async_tasks(key, tasks)
            }

            fn finish_async_task<'a>(
                &'a self,
                key: &'a str,
                task: &'a AsyncTask,
            ) -> BoxFuture<'a, Result<bool, SessionError>> {
                (**self).finish_async_task(key, task)
            }

            fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).delete(key)
            }

            fn fork<'a>(
                &'a self,
                from: &'a str,
                at: usize,
                to: &'a str,
            ) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).fork(from, at, to)
            }

            fn profile<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<Option<BehaviorProfile>, SessionError>> {
                (**self).profile(key)
            }

            fn save_profile<'a>(
                &'a self,
                key: &'a str,
                profile: &'a BehaviorProfile,
            ) -> BoxFuture<'a, Result<(), SessionError>> {
                (**self).save_profile(key, profile)
            }
        }
    };
}

forward_session_manager!(Arc<S>);
forward_session_manager!(Box<S>);

/// A [`SessionManager`] call failed. Where there is a `backend`, it names
/// the store and prefixes the message.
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
    /// The session an operation reads from has never been saved.
    #[error("{backend}: no session {key:?}")]
    NotFound {
        /// Backend name.
        backend: Cow<'static, str>,
        /// The missing session's key.
        key: String,
    },
    /// The backend cannot store a session under this key (a file store
    /// refuses a path separator, a SQL store a key longer than its column).
    #[error("{backend}: invalid session key {key:?}: {reason}")]
    InvalidKey {
        /// Backend name.
        backend: Cow<'static, str>,
        /// The key refused.
        key: String,
        /// Why.
        reason: InvalidKeyReason,
    },
    /// The store does not offer this operation.
    #[error("core: the session store does not support {operation}")]
    Unsupported {
        /// The operation, as the trait names it.
        operation: &'static str,
    },
}

/// Why a store refused a key; see [`SessionError::InvalidKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InvalidKeyReason {
    /// The key is empty.
    Empty,
    /// The key holds a character the store cannot put in a name (a path
    /// separator, a NUL, or one the platform forbids in file names).
    ForbiddenCharacter(char),
    /// The key is a name the platform reserves (Windows device names such
    /// as `CON`), or ends as the platform cannot name a file (Windows
    /// drops a trailing dot or space).
    ReservedName,
    /// The key is longer than the store keeps (a SQL key column's width).
    TooLong {
        /// The most characters the store keeps.
        max_chars: usize,
    },
}

impl std::fmt::Display for InvalidKeyReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("empty"),
            Self::ForbiddenCharacter(c) => write!(f, "forbidden character {c:?}"),
            Self::ReservedName => f.write_str("reserved name"),
            Self::TooLong { max_chars } => write!(f, "longer than {max_chars} characters"),
        }
    }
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

    /// Puts this record in place of the one `tasks` holds under its ID, as
    /// [`SessionManager::finish_async_task`] asks. Returns whether it did:
    /// not when there is none, or a final one.
    pub fn finish_in(&self, tasks: &mut BTreeMap<String, Self>) -> bool {
        match tasks.get_mut(&self.task_id) {
            Some(stored) if !stored.status.is_final() => {
                stored.clone_from(self);
                true
            }
            _ => false,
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

impl TaskStatus {
    /// Whether the task is known to have ended. An
    /// [interrupted](Self::Interrupted) one is only presumed lost: another
    /// process may still be running it, and record its end.
    pub const fn is_final(self) -> bool {
        matches!(self, Self::Success | Self::Error | Self::Cancelled)
    }
}
