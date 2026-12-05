//! One run at a time per session key, within one [`Agent`](crate::Agent).
//!
//! A run loads the session, appends to it and saves the whole history, so
//! two runs on one key at once would each save a history without the
//! other's turn: the later save erases the earlier run's question and
//! answer. A run takes its key's lock before loading and holds it until it
//! ends (or its stream is dropped), so a second run on the key waits, in
//! arrival order. Runs on other keys never wait for each other.
//!
//! The lock is per `Agent` (and its clones) in this process: agents that
//! share a store across processes need the store to arbitrate.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

/// Entries kept before dead ones are swept; grows with the live count, so
/// sweeping stays amortized O(1) per run.
const MIN_SWEEP_AT: usize = 64;

/// The per-key locks of one agent. A key's lock lives while a run holds or
/// waits for it; the map keeps only weak references.
#[derive(Debug)]
pub(crate) struct SessionLocks {
    state: Mutex<Locks>,
}

#[derive(Debug)]
struct Locks {
    by_key: HashMap<String, Weak<AsyncMutex<()>>>,
    sweep_at: usize,
}

impl Default for SessionLocks {
    fn default() -> Self {
        Self {
            state: Mutex::new(Locks {
                by_key: HashMap::new(),
                sweep_at: MIN_SWEEP_AT,
            }),
        }
    }
}

impl SessionLocks {
    /// Waits for `key`'s lock. Cancel-safe: dropping the future leaves the
    /// queue.
    pub(crate) async fn lock(&self, key: &str) -> OwnedMutexGuard<()> {
        self.entry(key).lock_owned().await
    }

    /// `key`'s lock, made if no run holds or waits for it. The std lock is
    /// held for a map lookup only, never across an await.
    fn entry(&self, key: &str) -> Arc<AsyncMutex<()>> {
        let mut locks = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(lock) = locks.by_key.get(key).and_then(Weak::upgrade) {
            return lock;
        }
        let lock = Arc::new(AsyncMutex::new(()));
        locks.by_key.insert(key.to_owned(), Arc::downgrade(&lock));
        if locks.by_key.len() >= locks.sweep_at {
            locks.by_key.retain(|_, held| held.strong_count() > 0);
            locks.sweep_at = (locks.by_key.len() * 2).max(MIN_SWEEP_AT);
        }
        lock
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .by_key
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn one_key_waits_and_other_keys_do_not() {
        let locks = SessionLocks::default();
        let held = locks.lock("a").await;
        let other = locks.lock("b").await;
        let mut waiting = std::pin::pin!(locks.lock("a"));
        assert!(futures_util::FutureExt::now_or_never(waiting.as_mut()).is_none());
        drop(held);
        let _next = waiting.await;
        drop(other);
    }

    #[tokio::test]
    async fn locks_no_run_holds_are_swept() {
        let locks = SessionLocks::default();
        for i in 0..MIN_SWEEP_AT * 3 {
            drop(locks.lock(&i.to_string()).await);
        }
        assert!(locks.len() <= MIN_SWEEP_AT, "{}", locks.len());
        let kept = locks.lock("kept").await;
        for i in 0..MIN_SWEEP_AT * 3 {
            drop(locks.lock(&format!("x{i}")).await);
        }
        assert!(locks.state.lock().unwrap().by_key.contains_key("kept"));
        drop(kept);
    }
}
