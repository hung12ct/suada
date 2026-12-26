//! A [`BudgetTracker`]'s spend as `OpenMetrics` text, for a Prometheus
//! scrape.

use std::fmt::Write as _;

use crate::budget::{BudgetLimit, BudgetTracker};
use crate::cost::Spend;

impl BudgetTracker {
    /// The `Content-Type` of [`openmetrics`](Self::openmetrics)' text.
    pub const OPENMETRICS_CONTENT_TYPE: &str =
        "application/openmetrics-text; version=1.0.0; charset=utf-8";

    /// Every session's spend as `OpenMetrics` 1.0 text, to answer a
    /// Prometheus scrape with from any HTTP server. Sessions come in key
    /// order, labelled `session_key`:
    ///
    /// - `suada_session_prompt_tokens_total`,
    ///   `suada_session_completion_tokens_total`,
    ///   `suada_session_tokens_total` and `suada_session_cost_usd_total`,
    ///   counters;
    /// - `suada_session_budget_tokens` and
    ///   `suada_session_budget_remaining_tokens` under a token limit, or
    ///   `suada_session_budget_usd` and
    ///   `suada_session_budget_remaining_usd` under a dollar one: gauges.
    ///   What remains is negative once overspent.
    ///
    /// Every session is a time series until it is [`reset`](Self::reset),
    /// and its key is readable by whoever can scrape.
    ///
    /// ```
    /// use suada_agent::{BudgetLimit, BudgetTracker};
    ///
    /// let budget = BudgetTracker::new(BudgetLimit::Tokens(1000));
    /// let body = budget.openmetrics();
    /// assert!(body.ends_with("# EOF\n"));
    /// ```
    pub fn openmetrics(&self) -> String {
        let mut sessions: Vec<(String, Spend)> = self.snapshot().into_iter().collect();
        sessions.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        for (key, _) in &mut sessions {
            *key = escape(key);
        }
        let mut out = Exposition {
            text: String::new(),
            sessions: &sessions,
        };
        out.counter("prompt_tokens", "Prompt tokens used.", |s| {
            s.usage.prompt_tokens
        });
        out.counter("completion_tokens", "Completion tokens used.", |s| {
            s.usage.completion_tokens
        });
        out.counter("tokens", "Tokens counted against the budget.", |s| {
            s.usage.total_tokens
        });
        out.counter("cost_usd", "Dollars billed or estimated.", |s| s.usd);
        match self.limit() {
            Some(BudgetLimit::Tokens(limit)) => {
                out.gauge("budget_tokens", "The token budget.", |_| limit);
                out.gauge("budget_remaining_tokens", "Tokens left.", |s| {
                    i128::from(limit) - i128::from(s.usage.total_tokens)
                });
            }
            Some(BudgetLimit::Usd(limit)) => {
                out.gauge("budget_usd", "The dollar budget.", |_| limit);
                out.gauge("budget_remaining_usd", "Dollars left.", |s| limit - s.usd);
            }
            None => {}
        }
        out.text.push_str("# EOF\n");
        out.text
    }
}

/// The text being written, one metric family at a time.
struct Exposition<'a> {
    text: String,
    /// Label-escaped keys and what each spent.
    sessions: &'a [(String, Spend)],
}

impl Exposition<'_> {
    /// `OpenMetrics` names a counter's family without the `_total` its
    /// samples end in; Go puts it on both, which strict parsers refuse.
    fn counter<T: std::fmt::Display>(&mut self, name: &str, help: &str, value: fn(&Spend) -> T) {
        self.family(name, "counter", "_total", help, value);
    }

    fn gauge<T: std::fmt::Display>(&mut self, name: &str, help: &str, value: impl Fn(&Spend) -> T) {
        self.family(name, "gauge", "", help, value);
    }

    fn family<T: std::fmt::Display>(
        &mut self,
        name: &str,
        kind: &str,
        suffix: &str,
        help: &str,
        value: impl Fn(&Spend) -> T,
    ) {
        // Writing to a String cannot fail.
        let _ = writeln!(self.text, "# TYPE suada_session_{name} {kind}");
        let _ = writeln!(self.text, "# HELP suada_session_{name} {help}");
        for (key, spend) in self.sessions {
            let value = value(spend);
            let _ = writeln!(
                self.text,
                "suada_session_{name}{suffix}{{session_key=\"{key}\"}} {value}"
            );
        }
    }
}

/// A label value as `OpenMetrics` quotes it.
fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use suada_core::TokenUsage;

    use super::*;

    #[test]
    fn sessions_are_counters_and_the_budget_gauges() {
        let budget = BudgetTracker::new(BudgetLimit::Tokens(10));
        let spend = |prompt, completion| Spend {
            usage: TokenUsage::new(prompt, completion),
            usd: 0.5,
        };
        budget.charge("b\"\n\\", spend(1, 2));
        budget.charge("a", spend(9, 3));
        let text = budget.openmetrics();
        assert!(
            text.starts_with(
                "# TYPE suada_session_prompt_tokens counter\n\
                 # HELP suada_session_prompt_tokens Prompt tokens used.\n\
                 suada_session_prompt_tokens_total{session_key=\"a\"} 9\n\
                 suada_session_prompt_tokens_total{session_key=\"b\\\"\\n\\\\\"} 1\n"
            ),
            "{text}"
        );
        assert!(text.contains("suada_session_cost_usd_total{session_key=\"a\"} 0.5\n"));
        // 10 - 12: overspent by the call that crossed the limit.
        assert!(text.contains("suada_session_budget_remaining_tokens{session_key=\"a\"} -2\n"));
        assert!(text.ends_with("# EOF\n"));
    }

    #[test]
    fn a_tracker_without_a_limit_has_no_budget() {
        let text = BudgetTracker::unlimited().openmetrics();
        assert!(!text.contains("suada_session_budget"));
    }
}
