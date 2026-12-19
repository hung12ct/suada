//! Save times that order saves as they happened.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Wall-clock times, each later than the one before: two saves within the
/// clock's resolution (a microsecond on macOS) still list in the order
/// they were made. An atomic, not a mutex: macOS's std mutex allocates on
/// first lock, and a store is made per agent in tests and benches.
#[derive(Debug, Default)]
pub(crate) struct Clock {
    /// Nanoseconds since the Unix epoch of the last time given (enough
    /// until the year 2554).
    last: AtomicU64,
}

impl Clock {
    pub(crate) fn now(&self) -> SystemTime {
        self.after(1)
    }

    /// The same for a store that keeps microseconds: no two give the same.
    #[cfg(any(feature = "postgres", feature = "sqlite"))]
    pub(crate) fn now_micros(&self) -> SystemTime {
        self.after(1000)
    }

    /// The time now, at least `step` nanoseconds after the last.
    fn after(&self, step: u64) -> SystemTime {
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
        let mut last = self.last.load(Ordering::Relaxed);
        loop {
            let next = wall.max(last.saturating_add(step));
            match self
                .last
                .compare_exchange_weak(last, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return UNIX_EPOCH + Duration::from_nanos(next),
                Err(seen) => last = seen,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn times_strictly_increase() {
        let clock = Clock::default();
        let times: Vec<_> = (0..1000).map(|_| clock.now()).collect();
        assert!(times.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn threads_never_get_the_same_time() {
        let clock = Arc::new(Clock::default());
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let clock = Arc::clone(&clock);
                std::thread::spawn(move || (0..1000).map(|_| clock.now()).collect::<Vec<_>>())
            })
            .collect();
        let mut all: Vec<_> = threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect();
        let count = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), count);
    }
}
