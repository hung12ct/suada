//! [`InMemorySessions`]: histories in a process-local map.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use suada_core::{BoxFuture, Message, Role, SessionError, SessionManager};

/// Histories kept in memory, lost when the process exits.
///
/// With a [system prompt](Self::with_system_prompt), every read starts
/// with it: a session never saved reads as just the prompt, and a stored
/// history that opens with a system message reads with that message's text
/// replaced, so changing the prompt reaches existing sessions on their next
/// turn. A history that opens with a compaction record (a system message
/// holding the summary of what came before) keeps it, with the prompt read
/// in front. Writes store exactly what they are given.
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
    system_prompt: Option<String>,
    // `Arc` so a read clones the history outside the lock (C3).
    sessions: Mutex<HashMap<String, Arc<[Message]>>>,
}

impl InMemorySessions {
    /// An empty store with no system prompt.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts every read with `prompt`; see the type-level docs.
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    fn stored(&self, key: &str) -> Option<Arc<[Message]>> {
        self.lock().get(key).cloned()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<[Message]>>> {
        // Every critical section is a single map operation, so a panic
        // elsewhere cannot leave the map half-updated.
        self.sessions.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn read(&self, key: &str) -> Vec<Message> {
        let mut history = self.stored(key).map(|h| h.to_vec()).unwrap_or_default();
        if let Some(prompt) = &self.system_prompt {
            match history.first_mut() {
                Some(first) if first.is_compaction() => {
                    history.insert(0, Message::system(prompt.clone()));
                }
                Some(first) if first.role == Role::System => first.content.clone_from(prompt),
                Some(_) => {}
                None => history.push(Message::system(prompt.clone())),
            }
        }
        history
    }
}

impl SessionManager for InMemorySessions {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        Box::pin(std::future::ready(Ok(self.read(key))))
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        let (key, history): (String, Arc<[Message]>) = (key.to_owned(), messages.into());
        self.lock().insert(key, history);
        Box::pin(std::future::ready(Ok(())))
    }
}

impl fmt::Debug for InMemorySessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: histories are large; the count is what helps.
        f.debug_struct("InMemorySessions")
            .field("system_prompt", &self.system_prompt)
            .field("sessions", &self.lock().len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_compaction_record_at_the_head_keeps_its_summary() {
        futures_executor::block_on(async {
            let store = InMemorySessions::new().with_system_prompt("You are terse.");
            let mut record = Message::system("Summary: the user wants X.");
            record.compaction = Some(suada_core::Compaction::new(12));
            let stored = [record.clone(), Message::user("go on")];
            store.save_history("s", &stored).await.unwrap();
            let read = store.history("s").await.unwrap();
            assert_eq!(
                read,
                [
                    Message::system("You are terse."),
                    record,
                    Message::user("go on")
                ]
            );
        });
    }

    use futures_executor::block_on;

    use super::*;

    #[test]
    fn unseen_session_is_empty_without_a_prompt() {
        let store = InMemorySessions::new();
        assert_eq!(block_on(store.history("nope")).unwrap(), []);
    }

    #[test]
    fn saved_history_reads_back_unchanged() {
        let store = InMemorySessions::new();
        let msgs = [Message::user("hi"), Message::assistant("hello")];
        block_on(store.save_history("s", &msgs)).unwrap();
        assert_eq!(block_on(store.history("s")).unwrap(), msgs);
        assert_eq!(block_on(store.history("other")).unwrap(), []);
    }

    #[test]
    fn prompt_is_not_prepended_to_a_history_without_one() {
        let store = InMemorySessions::new().with_system_prompt("p");
        let msgs = [Message::user("hi")];
        block_on(store.save_history("s", &msgs)).unwrap();
        assert_eq!(block_on(store.history("s")).unwrap(), msgs);
    }
}
