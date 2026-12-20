//! Instructions on their way to a background worker that is running.

use tokio::sync::mpsc;

/// Instructions a worker has not read yet, at most; it reads them all
/// before each model call.
const CAPACITY: usize = 16;

/// The worker's end.
#[derive(Debug)]
pub(crate) struct Inbox(mpsc::Receiver<String>);

impl Inbox {
    pub(crate) fn new() -> (mpsc::Sender<String>, Self) {
        let (sender, receiver) = mpsc::channel(CAPACITY);
        (sender, Self(receiver))
    }

    /// Everything sent so far.
    pub(crate) fn drain(&mut self) -> Vec<String> {
        std::iter::from_fn(|| self.0.try_recv().ok()).collect()
    }

    /// Everything sent so far, and accepts no more: the worker reads this
    /// once, for its last model call.
    pub(crate) fn drain_and_close(&mut self) -> Vec<String> {
        self.0.close();
        self.drain()
    }

    /// Everything sent so far; with nothing there, no more is accepted, so
    /// a sender is never told an instruction went to a worker that is
    /// already finishing.
    pub(crate) fn drain_or_close(&mut self) -> Vec<String> {
        let sent = self.drain();
        if !sent.is_empty() {
            return sent;
        }
        // What got in before the close.
        self.drain_and_close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_inbox_closes_and_a_full_one_stays_open() {
        let (sender, mut inbox) = Inbox::new();
        sender.try_send("a".into()).unwrap();
        assert_eq!(inbox.drain_or_close(), ["a"]);
        sender.try_send("b".into()).unwrap();
        assert_eq!(inbox.drain(), ["b"]);
        assert_eq!(inbox.drain_or_close(), Vec::<String>::new());
        assert!(sender.try_send("late".into()).is_err());
    }
}
