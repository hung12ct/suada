//! Token accounting.

use std::ops::{Add, AddAssign};

use serde::{Deserialize, Serialize};

use crate::wire;

/// Token usage of one or more LLM calls. Zero fields mean "not reported".
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenUsage {
    /// Input tokens.
    pub prompt_tokens: u64,
    /// Output tokens.
    pub completion_tokens: u64,
    /// Total as the provider reported it.
    pub total_tokens: u64,
    /// Of the input tokens, those read from the provider's prompt cache
    /// (billed at a fraction of the input price).
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub cache_read_tokens: u64,
    /// Of the input tokens, those written to the provider's prompt cache
    /// (billed at a premium where the provider charges for writes).
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub cache_write_tokens: u64,
    /// What the provider itself billed, for backends that report it
    /// (gateways, typically). Zero means "not reported", never "free"; a
    /// reported charge beats any price-table estimate.
    #[serde(default, skip_serializing_if = "wire::is_zero")]
    pub cost_usd: f64,
}

impl TokenUsage {
    /// Usage with `total_tokens = prompt + completion` and no reported cost.
    pub const fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            cost_usd: 0.0,
        }
    }

    /// Sets how many of the input tokens were read from and written to the
    /// prompt cache; both are already counted in `prompt_tokens`.
    #[must_use]
    pub const fn with_cache(mut self, read: u64, write: u64) -> Self {
        self.cache_read_tokens = read;
        self.cache_write_tokens = write;
        self
    }

    /// Sets the provider-reported cost.
    #[must_use]
    pub const fn with_cost_usd(mut self, cost_usd: f64) -> Self {
        self.cost_usd = cost_usd;
        self
    }
}

impl AddAssign for TokenUsage {
    fn add_assign(&mut self, rhs: Self) {
        self.prompt_tokens = self.prompt_tokens.saturating_add(rhs.prompt_tokens);
        self.completion_tokens = self.completion_tokens.saturating_add(rhs.completion_tokens);
        self.total_tokens = self.total_tokens.saturating_add(rhs.total_tokens);
        self.cache_read_tokens = self.cache_read_tokens.saturating_add(rhs.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(rhs.cache_write_tokens);
        self.cost_usd += rhs.cost_usd;
    }
}

impl Add for TokenUsage {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_tokens_round_trip_and_stay_off_the_wire_when_zero() {
        let plain = TokenUsage::new(10, 2);
        assert_eq!(
            serde_json::to_string(&plain).unwrap(),
            r#"{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}"#
        );
        let cached = TokenUsage::new(3205, 7).with_cache(3000, 200);
        let json = serde_json::to_string(&cached).unwrap();
        assert!(json.contains(r#""cache_read_tokens":3000,"cache_write_tokens":200"#));
        assert_eq!(serde_json::from_str::<TokenUsage>(&json).unwrap(), cached);
        assert_eq!((cached + cached).cache_read_tokens, 6000);
    }
}
