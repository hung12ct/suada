//! What model calls cost: [`ModelPricing`] estimates a call's dollars from
//! its tokens, and [`Spend`] adds calls up, for the run's
//! [`RunCostEvent`](suada_core::event::RunCostEvent) and for a
//! [`BudgetTracker`](crate::BudgetTracker).

use std::ops::AddAssign;

use serde::{Deserialize, Serialize};
use suada_core::TokenUsage;
use suada_core::event::RunCostEvent;

/// Cache reads relative to the input rate when [`ModelPricing::new`] is
/// not told otherwise: Anthropic's standard rate (some models read for
/// less), and the most common elsewhere.
const DEFAULT_CACHE_READ: f64 = 0.1;

/// Cache writes relative to the input rate when [`ModelPricing::new`] is
/// not told otherwise: Anthropic's 5-minute cache, which is what a prompt
/// cache breakpoint asks for.
const DEFAULT_CACHE_WRITE: f64 = 1.25;

/// One model's rates, in dollars per million tokens, as a provider's
/// pricing page lists them.
///
/// Prompt tokens read from or written to the provider's prompt cache
/// ([`TokenUsage::cache_read_tokens`], [`TokenUsage::cache_write_tokens`],
/// both counted in [`TokenUsage::prompt_tokens`]) are billed at their own
/// rates. [`new`](Self::new) sets them to Anthropic's standard 0.1x and
/// 1.25x of the input rate; set them for anything else (Claude Opus 5.5
/// reads at 0.05x; `OpenAI` and Gemini bill writes at the input rate).
///
/// ```
/// use suada_agent::ModelPricing;
/// use suada_core::TokenUsage;
///
/// // $3 in, $15 out; cache reads $0.30, writes $3.75.
/// let sonnet = ModelPricing::new(3.0, 15.0);
/// let usage = TokenUsage::new(10_000, 1_000).with_cache(8_000, 0);
/// // 2000 x $3 + 8000 x $0.30 + 1000 x $15, per million.
/// assert!((sonnet.cost(&usage) - 0.0234).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ModelPricing {
    /// Uncached prompt tokens.
    pub input_per_mtok: f64,
    /// Completion tokens.
    pub output_per_mtok: f64,
    /// Prompt tokens read from the cache.
    pub cache_read_per_mtok: f64,
    /// Prompt tokens written to the cache.
    pub cache_write_per_mtok: f64,
}

impl ModelPricing {
    /// Rates of `input_per_mtok` and `output_per_mtok` dollars per million
    /// tokens, with cache reads at 0.1x and writes at 1.25x the input rate.
    pub const fn new(input_per_mtok: f64, output_per_mtok: f64) -> Self {
        Self {
            input_per_mtok,
            output_per_mtok,
            cache_read_per_mtok: input_per_mtok * DEFAULT_CACHE_READ,
            cache_write_per_mtok: input_per_mtok * DEFAULT_CACHE_WRITE,
        }
    }

    /// Sets the rate of prompt tokens read from the cache.
    #[must_use]
    pub const fn with_cache_read(mut self, per_mtok: f64) -> Self {
        self.cache_read_per_mtok = per_mtok;
        self
    }

    /// Sets the rate of prompt tokens written to the cache.
    #[must_use]
    pub const fn with_cache_write(mut self, per_mtok: f64) -> Self {
        self.cache_write_per_mtok = per_mtok;
        self
    }

    /// The dollar cost of `usage` at these rates, never negative. Cache
    /// counts larger than the prompt are capped to it.
    #[expect(
        clippy::cast_precision_loss,
        reason = "token counts stay far below 2^53"
    )]
    pub fn cost(&self, usage: &TokenUsage) -> f64 {
        let prompt = usage.prompt_tokens;
        let read = usage.cache_read_tokens.min(prompt);
        let write = usage.cache_write_tokens.min(prompt - read);
        let plain = prompt - read - write;
        let dollars = plain as f64 * self.input_per_mtok
            + read as f64 * self.cache_read_per_mtok
            + write as f64 * self.cache_write_per_mtok
            + usage.completion_tokens as f64 * self.output_per_mtok;
        (dollars / 1_000_000.0).max(0.0)
    }
}

/// What model calls used and cost: their summed usage, and dollars
/// resolved call by call (what the provider billed, or else the
/// [`ModelPricing`] estimate; a call neither billed nor priced counts as
/// nothing).
///
/// `usage.cost_usd` is the provider-billed share of `usd`; the rest is
/// estimated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Spend {
    /// Summed usage, with each call's reported charge counted only when
    /// positive.
    pub usage: TokenUsage,
    /// Total dollars.
    pub usd: f64,
}

impl Spend {
    /// Nothing used, nothing billed; `Default`, usable in `const` code.
    pub(crate) const ZERO: Self = Self {
        usage: TokenUsage::new(0, 0),
        usd: 0.0,
    };

    /// One call's spend. A charge the provider reported is taken as is;
    /// a call that reported none (zero, or a nonsensical negative or
    /// non-finite figure, which could otherwise refund a budget) is
    /// estimated at `pricing`, or costs nothing without one.
    pub(crate) fn of_call(mut usage: TokenUsage, pricing: Option<&ModelPricing>) -> Self {
        if !usage.cost_usd.is_finite() || usage.cost_usd < 0.0 {
            usage.cost_usd = 0.0;
        }
        let usd = if usage.cost_usd > 0.0 {
            usage.cost_usd
        } else {
            pricing.map_or(0.0, |p| p.cost(&usage))
        };
        Self { usage, usd }
    }

    /// `self` with negative or non-finite dollar figures as zero.
    pub(crate) fn sanitized(mut self) -> Self {
        let clean = |x: f64| if x.is_finite() && x > 0.0 { x } else { 0.0 };
        self.usd = clean(self.usd);
        self.usage.cost_usd = clean(self.usage.cost_usd).min(self.usd);
        self
    }

    /// Whether nothing was used or billed.
    pub(crate) fn is_empty(&self) -> bool {
        self.usage == TokenUsage::default() && self.usd == 0.0
    }

    /// `self` less `refund`, each field floored at zero.
    pub(crate) fn saturating_sub(self, refund: Self) -> Self {
        let (mut u, r) = (self.usage, refund.usage);
        u.prompt_tokens = u.prompt_tokens.saturating_sub(r.prompt_tokens);
        u.completion_tokens = u.completion_tokens.saturating_sub(r.completion_tokens);
        u.total_tokens = u.total_tokens.saturating_sub(r.total_tokens);
        u.cache_read_tokens = u.cache_read_tokens.saturating_sub(r.cache_read_tokens);
        u.cache_write_tokens = u.cache_write_tokens.saturating_sub(r.cache_write_tokens);
        let usd = (self.usd - refund.usd).max(0.0);
        // The billed share never exceeds the total, whatever the refund.
        u.cost_usd = (u.cost_usd - r.cost_usd).clamp(0.0, usd);
        Self { usage: u, usd }
    }
}

impl From<&RunCostEvent> for Spend {
    /// A run's spend, as its cost event reports it: what to
    /// [`rewind`](crate::BudgetTracker::rewind) to refund the run.
    fn from(event: &RunCostEvent) -> Self {
        Self {
            usage: event.usage,
            usd: event.usd,
        }
    }
}

impl AddAssign for Spend {
    fn add_assign(&mut self, rhs: Self) {
        self.usage += rhs.usage;
        self.usd += rhs.usd;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_tokens_are_billed_at_their_own_rates() {
        let pricing = ModelPricing::new(3.0, 15.0);
        // 10000 prompt: 6000 read, 1000 written, 3000 plain; 500 out.
        // 3000 x 3 + 6000 x 0.3 + 1000 x 3.75 + 500 x 15 = 22050 per million.
        let usage = TokenUsage::new(10_000, 500).with_cache(6_000, 1_000);
        assert!((pricing.cost(&usage) - 0.022_05).abs() < 1e-12);
        // Opus 5.5 reads at 0.05x: 6000 x 0.15 instead of 6000 x 0.3.
        let cheaper = pricing.with_cache_read(0.15);
        assert!((cheaper.cost(&usage) - 0.021_15).abs() < 1e-12);
        // `OpenAI` bills writes at the input rate.
        let plain_writes = pricing.with_cache_write(3.0);
        assert!((plain_writes.cost(&usage) - 0.0213).abs() < 1e-12);
    }

    #[test]
    fn cache_counts_past_the_prompt_are_capped() {
        let pricing = ModelPricing::new(3.0, 15.0);
        // Reads claim more than the prompt: all 100 are reads, none plain.
        let usage = TokenUsage::new(100, 0).with_cache(500, 50);
        assert!((pricing.cost(&usage) - 100.0 * 0.3 / 1e6).abs() < 1e-15);
    }

    #[test]
    fn without_cache_tokens_cost_is_go_table_rate() {
        // Go: (in*3 + out*15) / 1e6.
        let pricing = ModelPricing::new(3.0, 15.0);
        let cost = pricing.cost(&TokenUsage::new(1500, 200));
        assert!((cost - 0.0075).abs() < 1e-15);
    }

    #[test]
    fn negative_rates_cost_nothing() {
        let pricing = ModelPricing::new(-3.0, -15.0);
        assert_eq!(pricing.cost(&TokenUsage::new(100, 10)), 0.0);
    }

    #[test]
    fn a_billed_call_is_taken_as_is_and_others_are_estimated() {
        let pricing = ModelPricing::new(3.0, 15.0);
        let billed = Spend::of_call(
            TokenUsage::new(1000, 100).with_cost_usd(0.01),
            Some(&pricing),
        );
        assert_eq!(billed.usd, 0.01);
        let estimated = Spend::of_call(TokenUsage::new(1000, 100), Some(&pricing));
        assert_eq!(estimated.usd, 0.0045);
        let unpriced = Spend::of_call(TokenUsage::new(1000, 100), None);
        assert_eq!(unpriced.usd, 0.0);
    }

    #[test]
    fn a_nonsensical_charge_counts_as_unreported() {
        let pricing = ModelPricing::new(3.0, 15.0);
        for charge in [-0.5, f64::NAN, f64::INFINITY] {
            let spend = Spend::of_call(
                TokenUsage::new(2000, 100).with_cost_usd(charge),
                Some(&pricing),
            );
            assert_eq!(spend.usage.cost_usd, 0.0, "{charge}");
            assert_eq!(spend.usd, 0.0075, "{charge}");
        }
    }

    #[test]
    fn spend_round_trips_through_json_for_persisted_budgets() {
        let spend = Spend::of_call(TokenUsage::new(10, 2).with_cost_usd(0.25), None);
        let json = serde_json::to_string(&spend).unwrap();
        assert_eq!(serde_json::from_str::<Spend>(&json).unwrap(), spend);
    }

    #[test]
    fn sanitizing_zeroes_nonsense_dollars_and_caps_the_billed_share() {
        let mut spend = Spend::of_call(TokenUsage::new(10, 1), None);
        spend.usd = f64::NAN;
        spend.usage.cost_usd = -1.0;
        let clean = spend.sanitized();
        assert_eq!((clean.usd, clean.usage.cost_usd), (0.0, 0.0));
        spend.usd = 0.5;
        spend.usage.cost_usd = 0.75;
        assert_eq!(spend.sanitized().usage.cost_usd, 0.5);
    }

    #[test]
    fn a_refund_keeps_the_billed_share_within_the_total() {
        let spent = Spend::of_call(TokenUsage::new(10, 1).with_cost_usd(0.5), None);
        let refund = Spend {
            usd: 0.4,
            ..Default::default()
        };
        let left = spent.saturating_sub(refund);
        assert!((left.usd - 0.1).abs() < 1e-15);
        assert!((left.usage.cost_usd - 0.1).abs() < 1e-15);
    }

    #[test]
    fn a_refund_floors_every_field_at_zero() {
        let mut spent = Spend::of_call(TokenUsage::new(100, 10).with_cost_usd(0.5), None);
        spent += Spend::of_call(TokenUsage::new(50, 5), None);
        let refund = Spend::of_call(TokenUsage::new(120, 30).with_cost_usd(0.75), None);
        let left = spent.saturating_sub(refund);
        assert_eq!(left.usage.prompt_tokens, 30);
        assert_eq!(left.usage.completion_tokens, 0);
        assert_eq!(left.usage.total_tokens, 15);
        assert_eq!(left.usage.cost_usd, 0.0);
        assert_eq!(left.usd, 0.0);
    }
}
