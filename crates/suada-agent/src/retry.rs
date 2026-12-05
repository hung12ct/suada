//! [`RetryPolicy`]: how a run retries a failed model call.

use std::time::Duration;

/// Retries a model call that failed with a transient error (a dropped
/// connection, 408/409/429, 5xx), waiting with exponential backoff.
///
/// A call is never retried once part of its answer has streamed to the
/// consumer, since a retry would repeat it, nor for an error that fails the
/// same way every time (credentials, a malformed request, a content-policy
/// stop, a truncation). A server's `Retry-After` is honored up to
/// [`max_delay`](Self::with_max_delay). The backoff is jittered down by up
/// to a quarter (see [`with_jitter`](Self::with_jitter)), so clients that
/// failed together do not retry in lockstep. Waiting needs a tokio runtime
/// with the time driver.
///
/// ```
/// use std::time::Duration;
///
/// use suada_agent::RetryPolicy;
///
/// let policy = RetryPolicy::new(3).with_base_delay(Duration::from_millis(200));
/// assert_eq!(policy.max_retries(), 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RetryPolicy {
    max_retries: u32,
    base_delay: Duration,
    max_delay: Duration,
    jitter: bool,
}

impl RetryPolicy {
    /// Up to `max_retries` retries after the first failure, waiting 500 ms,
    /// then twice as long each time, capped at 30 s.
    pub const fn new(max_retries: u32) -> Self {
        Self {
            max_retries,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
            jitter: true,
        }
    }

    /// Whether the backoff is jittered (default on). Off gives exact,
    /// reproducible waits, as the Go reference uses.
    #[must_use]
    pub const fn with_jitter(mut self, jitter: bool) -> Self {
        self.jitter = jitter;
        self
    }

    /// The wait before the first retry.
    #[must_use]
    pub const fn with_base_delay(mut self, delay: Duration) -> Self {
        self.base_delay = delay;
        self
    }

    /// The longest wait, for backoff and `Retry-After` alike.
    #[must_use]
    pub const fn with_max_delay(mut self, delay: Duration) -> Self {
        self.max_delay = delay;
        self
    }

    /// Retries after the first failure.
    pub const fn max_retries(&self) -> u32 {
        self.max_retries
    }

    /// The wait before retry `attempt` (0 for the first): the backoff, or
    /// the server's requested wait if longer, capped at the maximum.
    pub(crate) fn delay(&self, attempt: u32, retry_after: Option<Duration>) -> Duration {
        let unit = if self.jitter { fastrand::f64() } else { 0.0 };
        self.jittered(attempt, retry_after, unit)
    }

    /// [`delay`](Self::delay) with the jitter drawn as `unit` in `[0, 1)`:
    /// the backoff shrinks by up to a quarter. A server's `Retry-After` is
    /// never shortened.
    fn jittered(&self, attempt: u32, retry_after: Option<Duration>, unit: f64) -> Duration {
        let factor = 1_u32.checked_shl(attempt).unwrap_or(u32::MAX);
        let backoff = self
            .base_delay
            .saturating_mul(factor)
            .min(self.max_delay)
            .mul_f64(1.0 - unit.clamp(0.0, 1.0) * 0.25);
        backoff
            .max(retry_after.unwrap_or_default())
            .min(self.max_delay)
    }
}

impl Default for RetryPolicy {
    /// Three retries, 500 ms doubling to at most 30 s.
    fn default() -> Self {
        Self::new(3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_up_to_the_cap() {
        let p = RetryPolicy::new(5).with_max_delay(Duration::from_secs(3));
        let delays: Vec<_> = (0..5)
            .map(|a| p.jittered(a, None, 0.0).as_millis())
            .collect();
        assert_eq!(delays, [500, 1000, 2000, 3000, 3000]);
        assert_eq!(p.jittered(40, None, 0.0), Duration::from_secs(3));
    }

    #[test]
    fn jitter_shrinks_the_backoff_by_up_to_a_quarter_unless_off() {
        let p = RetryPolicy::new(5);
        assert_eq!(p.jittered(1, None, 0.999_999).as_millis(), 750);
        assert!((0..100).all(|_| {
            let d = p.delay(2, None);
            d > Duration::from_millis(1500) && d <= Duration::from_secs(2)
        }));
        let exact = p.with_jitter(false);
        assert!((0..20).all(|_| exact.delay(2, None) == Duration::from_secs(2)));
    }

    #[test]
    fn retry_after_wins_when_longer_but_not_past_the_cap() {
        let p = RetryPolicy::new(2);
        assert_eq!(
            p.delay(0, Some(Duration::from_secs(2))),
            Duration::from_secs(2)
        );
        assert_eq!(
            p.jittered(0, Some(Duration::from_millis(10)), 0.0),
            Duration::from_millis(500)
        );
        assert_eq!(
            p.delay(0, Some(Duration::from_secs(90))),
            Duration::from_secs(30)
        );
    }
}
