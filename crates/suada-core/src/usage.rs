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
            cost_usd: 0.0,
        }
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
