//! [`BudgetTracker`]: per-session spend, and a ceiling on it.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, PoisonError};

use crate::cost::Spend;

/// What a [`BudgetTracker`] caps.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum BudgetLimit {
    /// Total tokens
    /// ([`TokenUsage::total_tokens`](suada_core::TokenUsage::total_tokens)),
    /// prompt-cache reads counted in full. Zero denies every call.
    Tokens(u64),
    /// Dollars: what providers billed, plus the
    /// [`ModelPricing`](crate::ModelPricing) estimate for calls they did
    /// not bill. A call neither billed nor priced counts as nothing, so
    /// without [`AgentBuilder::pricing`](crate::AgentBuilder::pricing) only
    /// a billing provider's calls count (the agent warns at build). Zero,
    /// a negative limit or NaN denies every call.
    Usd(f64),
}

impl BudgetLimit {
    /// Whether `spent` has reached the limit.
    fn reached_by(self, spent: &Spend) -> bool {
        match self {
            Self::Tokens(limit) => spent.usage.total_tokens >= limit,
            // A NaN limit compares as unordered, and is reached: fail closed.
            Self::Usd(limit) => spent.usd.partial_cmp(&limit) != Some(std::cmp::Ordering::Less),
        }
    }
}

/// Records what each session's model calls use and cost, and stops a
/// session's runs once that reaches a limit. Share one tracker
/// ([`Arc`](std::sync::Arc)) between the agents it covers and the code that
/// reads or resets it; see
/// [`AgentBuilder::budget`](crate::AgentBuilder::budget).
///
/// Every model call a run makes is recorded, critique rounds and the
/// compactor's included, failed calls too (their tokens were billed).
/// The limit is checked before each call, so the call that crosses it
/// still completes: a session overshoots by the calls already under way
/// (one, unless agents sharing the tracker run the session at once).
///
/// Once the limit is reached, a new run ends with
/// [`AgentError::BudgetExhausted`](crate::AgentError::BudgetExhausted)
/// before storing anything, a run in progress ends with it before its next
/// call (its earlier steps stay stored), and critique rounds stop, keeping
/// the answer.
///
/// Spend is kept per session key until [`reset`](Self::reset): a long-lived
/// process serving many sessions should reset the ones it is done with.
///
/// ```
/// use std::sync::Arc;
///
/// use suada_agent::{Agent, BudgetLimit, BudgetTracker};
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
///
/// let budget = Arc::new(BudgetTracker::new(BudgetLimit::Tokens(100_000)));
/// let agent = Agent::builder(llm, sessions)
///     .budget(Arc::clone(&budget))
///     .build();
/// assert_eq!(budget.spent("session-1").usage.total_tokens, 0);
/// ```
///
/// Spend lives in memory. To keep budgets across restarts, persist
/// [`snapshot`](Self::snapshot) ([`Spend`] is serde) and [`charge`](Self::charge)
/// each session back on start.
#[derive(Debug, Default)]
pub struct BudgetTracker {
    limit: Option<BudgetLimit>,
    spend: Mutex<HashMap<String, Spend>>,
}

impl BudgetTracker {
    /// A tracker that stops a session at `limit`.
    pub fn new(limit: BudgetLimit) -> Self {
        Self {
            limit: Some(limit),
            spend: Mutex::default(),
        }
    }

    /// A tracker that only records; also its `Default`.
    pub fn unlimited() -> Self {
        Self::default()
    }

    /// The limit, if any.
    pub const fn limit(&self) -> Option<BudgetLimit> {
        self.limit
    }

    /// What `session_key` has spent; zero for a session with none.
    pub fn spent(&self, session_key: &str) -> Spend {
        self.lock().get(session_key).copied().unwrap_or_default()
    }

    /// What every session has spent.
    pub fn snapshot(&self) -> HashMap<String, Spend> {
        self.lock().clone()
    }

    /// Forgets what `session_key` spent, so it starts over.
    pub fn reset(&self, session_key: &str) {
        self.lock().remove(session_key);
    }

    /// Forgets every session's spend.
    pub fn reset_all(&self) {
        self.lock().clear();
    }

    /// Takes `refund` off what `session_key` spent, each figure floored at
    /// zero: spend the host will not count, such as a turn it discarded or
    /// an answer replaced by a regenerated one. A session with no spend is
    /// left alone. A run's refund is its
    /// [`RunCostEvent`](suada_core::event::RunCostEvent) (`Spend::from`),
    /// which is emitted only when a price is set or a provider billed;
    /// without either, add up the run's
    /// [`UsageEvent`](suada_core::event::UsageEvent)s and
    /// [`CompactedEvent`](suada_core::event::CompactedEvent) usage.
    pub fn rewind(&self, session_key: &str, refund: Spend) {
        if let Some(spent) = self.lock().get_mut(session_key) {
            *spent = spent.saturating_sub(refund);
        }
    }

    /// Adds `spend` to `session_key`: what the agent does for each model
    /// call, and how a host restores spend it persisted. A negative or
    /// non-finite dollar figure (a corrupted record) counts as zero, so it
    /// can neither refund the session nor lock it out.
    pub fn charge(&self, session_key: &str, call: Spend) {
        let call = call.sanitized();
        if call.is_empty() {
            return;
        }
        let mut by_session = self.lock();
        // Looked up first, so the key is copied only for a new session.
        match by_session.get_mut(session_key) {
            Some(spent) => *spent += call,
            None => {
                by_session.insert(session_key.to_owned(), call);
            }
        }
    }

    /// What `session_key` has spent and the limit it reached, if it has.
    pub(crate) fn exhausted(&self, session_key: &str) -> Option<(BudgetLimit, Spend)> {
        let limit = self.limit?;
        let spent = self.spent(session_key);
        limit.reached_by(&spent).then_some((limit, spent))
    }

    /// The map; a panic elsewhere while it was held leaves whole entries,
    /// so a poisoned lock is still usable.
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Spend>> {
        self.spend.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The message of [`AgentError::BudgetExhausted`](crate::AgentError):
/// Go's for a token budget. Written straight to the formatter.
pub(crate) struct Exhausted<'a> {
    pub(crate) session: &'a str,
    pub(crate) limit: BudgetLimit,
    pub(crate) spent: &'a Spend,
}

impl fmt::Display for Exhausted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let session = self.session;
        match self.limit {
            BudgetLimit::Tokens(limit) => write!(
                f,
                "token budget exhausted for session {session:?} (spent {} of {limit})",
                self.spent.usage.total_tokens
            ),
            BudgetLimit::Usd(limit) => write!(
                f,
                "cost budget exhausted for session {session:?} (spent ${} of ${limit})",
                self.spent.usd
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use suada_core::TokenUsage;

    use super::*;

    fn tokens(n: u64) -> BudgetLimit {
        BudgetLimit::Tokens(n)
    }

    fn call(prompt: u64, completion: u64) -> Spend {
        Spend::of_call(TokenUsage::new(prompt, completion), None)
    }

    #[test]
    fn a_session_is_stopped_once_it_reaches_the_limit() {
        let tracker = BudgetTracker::new(tokens(100));
        tracker.charge("a", call(60, 30));
        assert!(tracker.exhausted("a").is_none(), "90 of 100");
        tracker.charge("a", call(5, 5));
        let (limit, spent) = tracker.exhausted("a").unwrap();
        assert_eq!(limit, tokens(100));
        assert_eq!(spent.usage.total_tokens, 100);
        assert!(tracker.exhausted("b").is_none(), "sessions are separate");
    }

    #[test]
    fn a_dollar_limit_counts_billed_and_estimated_calls() {
        let tracker = BudgetTracker::new(BudgetLimit::Usd(0.01));
        tracker.charge(
            "a",
            Spend::of_call(TokenUsage::new(10, 1).with_cost_usd(0.006), None),
        );
        assert!(tracker.exhausted("a").is_none());
        let pricing = crate::ModelPricing::new(3.0, 15.0);
        // 1000 x 3 + 100 x 15 = 4500 per million: 0.0105 in all.
        tracker.charge(
            "a",
            Spend::of_call(TokenUsage::new(1000, 100), Some(&pricing)),
        );
        assert!(tracker.exhausted("a").is_some());
    }

    #[test]
    fn zero_negative_and_nan_limits_deny_every_call() {
        for limit in [
            BudgetLimit::Tokens(0),
            BudgetLimit::Usd(0.0),
            BudgetLimit::Usd(-1.0),
            BudgetLimit::Usd(f64::NAN),
        ] {
            assert!(
                BudgetTracker::new(limit).exhausted("a").is_some(),
                "{limit:?}"
            );
        }
    }

    #[test]
    fn an_unlimited_tracker_records_and_never_stops() {
        let tracker = BudgetTracker::unlimited();
        tracker.charge("a", call(1_000_000, 0));
        assert!(tracker.exhausted("a").is_none());
        assert_eq!(tracker.spent("a").usage.prompt_tokens, 1_000_000);
    }

    #[test]
    fn reset_and_rewind_give_spend_back() {
        let tracker = BudgetTracker::new(tokens(100));
        tracker.charge("a", call(80, 40));
        tracker.charge("b", call(1, 1));
        tracker.rewind("a", call(50, 0));
        assert_eq!(tracker.spent("a").usage.total_tokens, 70);
        tracker.rewind("missing", call(1, 1));
        assert!(!tracker.snapshot().contains_key("missing"));
        tracker.reset("a");
        assert_eq!(tracker.snapshot().len(), 1);
        tracker.reset_all();
        assert!(tracker.snapshot().is_empty());
    }

    #[test]
    fn an_empty_call_does_not_create_a_session() {
        let tracker = BudgetTracker::unlimited();
        tracker.charge("a", Spend::default());
        assert!(tracker.snapshot().is_empty());
    }

    #[test]
    fn the_token_message_is_gos_and_small_dollars_stay_readable() {
        let spent = call(90, 20);
        let tokens = Exhausted {
            session: "s-1",
            limit: tokens(100),
            spent: &spent,
        };
        assert_eq!(
            tokens.to_string(),
            r#"token budget exhausted for session "s-1" (spent 110 of 100)"#
        );
        let mut spent = spent;
        spent.usd = 0.000_012;
        let usd = Exhausted {
            session: "s-1",
            limit: BudgetLimit::Usd(0.000_01),
            spent: &spent,
        };
        assert!(usd.to_string().ends_with("(spent $0.000012 of $0.00001)"));
    }
}
