//! [`RetryPolicy`]: how a run retries a failed model call.

use std::time::Duration;

/// Retries a model call that failed with a transient error (a dropped
/// connection, 408/409/429, 5xx), waiting with exponential backoff.
///
/// A call is never retried once part of its answer has streamed to the
/// consumer, since a retry would repeat it, nor for an error that fails the
/// same way every time (credentials, a malformed request, a content-policy
/// stop, a truncation). A server's `Retry-After` is honored up to
/// [`max_delay`](Self::with_max_delay). Waiting needs a tokio runtime with
/// the time driver.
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
}

impl RetryPolicy {
    /// Up to `max_retries` retries after the first failure, waiting 500 ms,
    /// then twice as long each time, capped at 30 s.
    pub const fn new(max_retries: u32) -> Self {
        Self {
            max_retries,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
        }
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
        let factor = 1_u32.checked_shl(attempt).unwrap_or(u32::MAX);
        let backoff = self.base_delay.saturating_mul(factor);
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
        let delays: Vec<_> = (0..5).map(|a| p.delay(a, None).as_millis()).collect();
        assert_eq!(delays, [500, 1000, 2000, 3000, 3000]);
        assert_eq!(p.delay(40, None), Duration::from_secs(3));
    }

    #[test]
    fn retry_after_wins_when_longer_but_not_past_the_cap() {
        let p = RetryPolicy::new(2);
        assert_eq!(
            p.delay(0, Some(Duration::from_secs(2))),
            Duration::from_secs(2)
        );
        assert_eq!(
            p.delay(0, Some(Duration::from_millis(10))),
            Duration::from_millis(500)
        );
        assert_eq!(
            p.delay(0, Some(Duration::from_secs(90))),
            Duration::from_secs(30)
        );
    }
}
