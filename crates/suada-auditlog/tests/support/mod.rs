//! A sink in memory, for the tests.

use std::sync::{Arc, Mutex};

use suada_auditlog::{Record, Sink, SinkError};
use suada_core::BoxFuture;
use tokio::sync::Semaphore;

/// Keeps what it is given, batch by batch; can fail, panic or wait.
#[derive(Clone)]
pub(crate) struct Kept {
    pub(crate) batches: Arc<Mutex<Vec<Vec<Record>>>>,
    /// What the next writes do; `Store` once empty.
    pub(crate) next: Arc<Mutex<Vec<Next>>>,
    /// A write takes a permit first.
    pub(crate) gate: Arc<Semaphore>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Next {
    Fail,
    Panic,
}

impl Kept {
    pub(crate) fn new() -> Self {
        Self {
            batches: Arc::default(),
            next: Arc::default(),
            gate: Arc::new(Semaphore::new(Semaphore::MAX_PERMITS)),
        }
    }

    pub(crate) fn failing(next: &[Next]) -> Self {
        let kept = Self::new();
        *kept.next.lock().unwrap() = next.iter().rev().copied().collect();
        kept
    }

    pub(crate) fn records(&self) -> Vec<Record> {
        self.batches.lock().unwrap().concat()
    }
}

impl Sink for Kept {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        let next = self.next.lock().unwrap().pop();
        assert!(next != Some(Next::Panic), "a broken sink");
        Box::pin(async move {
            self.gate.acquire().await.unwrap().forget();
            if next == Some(Next::Fail) {
                return Err(SinkError::new("disk full"));
            }
            self.batches.lock().unwrap().push(records.to_vec());
            Ok(())
        })
    }
}
