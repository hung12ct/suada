//! Provider configuration: [`AnthropicBuilder`] and the settings each
//! request is built from.

use std::fmt;
use std::num::NonZeroU32;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Serialize, Serializer};
use suada_core::GenerateRequest;
use suada_llm::call::{Endpoint, default_client};
use suada_llm::http::RetryPolicy;

use crate::request::{Thinking, ThinkingPlan};
use crate::{Anthropic, PROVIDER};

/// Model used when none is set.
pub const DEFAULT_MODEL: &str = "claude-opus-5-5";

/// Output-token cap per call when none is set.
///
/// Higher than the Go reference's 8192: current models think by default
/// and thinking counts against this cap, and streaming has no request
/// timeout to protect. Lower it for models with a smaller output limit.
pub const DEFAULT_MAX_TOKENS: u32 = 64_000;

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";

/// Model families that take thinking only as a token budget. Closed: every
/// later model takes adaptive thinking.
const BUDGET_THINKING_PREFIXES: &[&str] = &[
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-5",
    "claude-opus-4-2025",
    "claude-sonnet-4-0",
    "claude-sonnet-4-5",
    "claude-sonnet-4-2025",
    "claude-haiku-4-5",
];

/// Adaptive-thinking models that do not bind thinking to the conversation.
/// Closed: every later model does.
const UNBOUND_THINKING: &[&str] = &[
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-fable-5",
    "claude-mythos-5",
];

/// Whether `model` refuses thinking whose conversation changed since.
/// `claude-opus-5` does not, `claude-opus-5-5` does: after the family only
/// a date or a platform's version may follow.
fn binds_thinking(model: &str) -> bool {
    let unbound = UNBOUND_THINKING.iter().any(|family| {
        model
            .strip_prefix(family)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('@') || rest.starts_with("-20"))
    });
    !unbound && !is_budget_thinking(model)
}

fn is_budget_thinking(model: &str) -> bool {
    BUDGET_THINKING_PREFIXES
        .iter()
        .any(|p| model.starts_with(p))
}

/// Smallest thinking budget the budget-only models accept.
const MIN_THINKING_BUDGET: u32 = 1024;

/// How hard the model works (`output_config.effort`). Which levels a
/// model accepts varies; the API rejects the rest.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Effort {
    /// `low`.
    Low,
    /// `medium`.
    Medium,
    /// `high`.
    High,
    /// `xhigh`.
    XHigh,
    /// `max`.
    Max,
    /// A level this version does not name, sent verbatim.
    Other(String),
}

impl Effort {
    /// The wire name.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Other(s) => s,
        }
    }

    /// The level a thinking budget maps to, with the thresholds the
    /// `OpenAI` adapter uses for `reasoning_effort`.
    const fn for_budget(budget: u32) -> &'static Self {
        if budget <= 2048 {
            &Self::Low
        } else if budget <= 8192 {
            &Self::Medium
        } else {
            &Self::High
        }
    }
}

impl fmt::Display for Effort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for Effort {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

/// What adaptive thinking blocks carry (`thinking.display`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ThinkingDisplay {
    /// A readable summary of the reasoning, streamed as
    /// [`Delta::Thought`](suada_core::Delta::Thought).
    Summarized,
    /// Empty thinking text; the default on current models.
    Omitted,
}

/// A provider configuration error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// No API key was given and `ANTHROPIC_API_KEY` is unset or empty.
    #[error("anthropic: no API key: set ANTHROPIC_API_KEY or call AnthropicBuilder::api_key")]
    MissingApiKey,
    /// The API key cannot be sent as an HTTP header value.
    #[error("anthropic: API key contains characters not allowed in an HTTP header")]
    InvalidApiKey,
    /// The HTTP client could not be built (TLS backend initialization).
    #[error("anthropic: building the HTTP client")]
    Client(#[source] reqwest::Error),
    /// An extra body field names one the adapter sets itself.
    #[error("anthropic: extra body field `{0}` is set by the adapter")]
    ReservedField(String),
}

/// Body fields the adapter writes; an extra field may not repeat one.
const RESERVED_FIELDS: &[&str] = &[
    "model",
    "max_tokens",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "temperature",
    "top_p",
    "stream",
];

/// Everything a request is built from, fixed at construction.
pub(crate) struct Settings {
    pub(crate) model: String,
    pub(crate) max_tokens: u32,
    pub(crate) effort: Option<Effort>,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) display: Option<ThinkingDisplay>,
    pub(crate) budget_thinking: bool,
    /// The model refuses thinking whose conversation changed since.
    pub(crate) binds_thinking: bool,
    /// Fields sent in every body as given.
    pub(crate) extra_body: serde_json::Map<String, serde_json::Value>,
}

impl Settings {
    /// The output cap `req` is sent with: the configured one, or the
    /// request's own when that is lower.
    pub(crate) fn max_tokens_for(&self, req: &GenerateRequest<'_>) -> u32 {
        req.max_tokens
            .map_or(self.max_tokens, |cap| cap.get().min(self.max_tokens))
    }

    /// Resolves thinking for a request with `budget` and output cap
    /// `max_tokens`.
    ///
    /// Current models take adaptive thinking plus an effort level and
    /// reject a token budget, so a budget turns adaptive thinking on and
    /// picks the effort unless one was configured. Budget-only models get
    /// the budget, clamped to `[1024, max_tokens - 1]`, or no thinking when
    /// `max_tokens` leaves no room.
    pub(crate) fn thinking(&self, budget: Option<NonZeroU32>, max_tokens: u32) -> ThinkingPlan<'_> {
        let budget = budget.map_or(0, NonZeroU32::get);
        if self.budget_thinking {
            let clamped = (max_tokens > MIN_THINKING_BUDGET && budget > 0)
                .then(|| budget.clamp(MIN_THINKING_BUDGET, max_tokens - 1));
            return ThinkingPlan {
                config: clamped.map(Thinking::enabled),
                effort: self.effort.as_ref(),
                enabled: clamped.is_some(),
            };
        }
        if budget == 0 {
            return ThinkingPlan {
                config: None,
                effort: self.effort.as_ref(),
                enabled: false,
            };
        }
        ThinkingPlan {
            config: Some(Thinking::adaptive(self.display)),
            effort: Some(self.effort.as_ref().unwrap_or(Effort::for_budget(budget))),
            enabled: true,
        }
    }
}

/// Configures an [`Anthropic`] provider.
///
/// ```no_run
/// use suada_anthropic::{Anthropic, Effort};
///
/// let llm = Anthropic::builder()
///     .model("claude-opus-5-5")
///     .effort(Effort::High)
///     .build()?; // reads ANTHROPIC_API_KEY
/// # Ok::<_, suada_anthropic::Error>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct AnthropicBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    model: String,
    max_tokens: u32,
    effort: Option<Effort>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    display: Option<ThinkingDisplay>,
    retry: RetryPolicy,
    client: Option<reqwest::Client>,
    headers: HeaderMap,
    extra_body: serde_json::Map<String, serde_json::Value>,
}

impl fmt::Debug for AnthropicBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the API key must never reach a log.
        f.debug_struct("AnthropicBuilder")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("max_tokens", &self.max_tokens)
            .field("effort", &self.effort)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("display", &self.display)
            .field("retry", &self.retry)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("extra_body", &self.extra_body.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl Default for AnthropicBuilder {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: None,
            model: DEFAULT_MODEL.to_owned(),
            max_tokens: DEFAULT_MAX_TOKENS,
            effort: None,
            temperature: None,
            top_p: None,
            display: None,
            retry: RetryPolicy::default(),
            client: None,
            headers: HeaderMap::new(),
            extra_body: serde_json::Map::new(),
        }
    }
}

impl AnthropicBuilder {
    /// Sets the API key. Defaults to `ANTHROPIC_API_KEY`.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Sets the API root, for proxies and gateways. Defaults to
    /// `ANTHROPIC_BASE_URL`, then `https://api.anthropic.com`.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Sets the model. Defaults to [`DEFAULT_MODEL`].
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the per-call output-token cap. Defaults to
    /// [`DEFAULT_MAX_TOKENS`].
    pub const fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = n;
        self
    }

    /// Sends `output_config.effort` on every request, overriding the level
    /// a thinking budget maps to.
    pub fn effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Pins the sampling temperature. Not sent while thinking is on (the
    /// API rejects it), and rejected outright by models from Claude Opus
    /// 4.7 on: leave it unset for those.
    pub const fn temperature(mut self, t: f64) -> Self {
        self.temperature = Some(t);
        self
    }

    /// Pins nucleus sampling; same caveats as
    /// [`temperature`](Self::temperature).
    pub const fn top_p(mut self, p: f64) -> Self {
        self.top_p = Some(p);
        self
    }

    /// Sets `thinking.display` when a request turns adaptive thinking on.
    /// [`ThinkingDisplay::Summarized`] streams the reasoning summary.
    pub const fn thinking_display(mut self, display: ThinkingDisplay) -> Self {
        self.display = Some(display);
        self
    }

    /// Sets the retry policy for requests that fail before streaming.
    pub const fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Sends `value` as header `name` on every request: a beta feature the
    /// adapter does not know yet, or a gateway's routing header. Replaces a
    /// header of that name set before, the adapter's own included.
    ///
    /// ```
    /// use suada_anthropic::{Anthropic, HeaderName, HeaderValue};
    ///
    /// let llm = Anthropic::builder()
    ///     .api_key("sk-test")
    ///     .header(
    ///         HeaderName::from_static("anthropic-beta"),
    ///         HeaderValue::from_static("some-feature-2026-01-01"),
    ///     )
    ///     .build()?;
    /// # Ok::<_, suada_anthropic::Error>(())
    /// ```
    pub fn header(mut self, name: HeaderName, value: HeaderValue) -> Self {
        self.headers.insert(name, value);
        self
    }

    /// Adds `fields` to every request body as given: a parameter the
    /// adapter does not set yet (`metadata`, `service_tier`, a beta
    /// field). A field the adapter sets itself is refused by
    /// [`build`](Self::build), so nothing is silently sent twice.
    pub fn extra_body(mut self, fields: serde_json::Map<String, serde_json::Value>) -> Self {
        self.extra_body.extend(fields);
        self
    }

    /// Uses `client` instead of a default one (shared pools, proxies,
    /// custom timeouts). The default follows no redirects; a client that does
    /// may carry a key in a custom header to another host.
    pub fn http_client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Builds the provider.
    ///
    /// # Errors
    ///
    /// [`Error::MissingApiKey`] when no key was set and
    /// `ANTHROPIC_API_KEY` is unset or empty, [`Error::InvalidApiKey`] when
    /// the key is not a valid header value, and [`Error::Client`] when the
    /// default HTTP client cannot start its TLS backend.
    pub fn build(self) -> Result<Anthropic, Error> {
        if let Some(field) = self
            .extra_body
            .keys()
            .find(|k| RESERVED_FIELDS.contains(&k.as_str()))
        {
            return Err(Error::ReservedField(field.clone()));
        }
        let key = self
            .api_key
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
            .filter(|k| !k.is_empty())
            .ok_or(Error::MissingApiKey)?;
        let mut key = HeaderValue::from_str(&key).map_err(|_| Error::InvalidApiKey)?;
        key.set_sensitive(true);
        let mut headers = HeaderMap::with_capacity(4);
        headers.insert("x-api-key", key);
        headers.insert("anthropic-version", HeaderValue::from_static(API_VERSION));
        headers.insert("content-type", HeaderValue::from_static("application/json"));
        headers.insert("accept", HeaderValue::from_static("text/event-stream"));
        headers.extend(self.headers);

        let client = match self.client {
            Some(client) => client,
            None => default_client().map_err(Error::Client)?,
        };
        let base = self
            .base_url
            .or_else(|| std::env::var("ANTHROPIC_BASE_URL").ok())
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        let budget_thinking = is_budget_thinking(&self.model);
        let binds_thinking = binds_thinking(&self.model);
        Ok(Anthropic {
            endpoint: Endpoint::new(
                PROVIDER.into(),
                format!("{}/v1/messages", base.trim_end_matches('/')),
                headers,
                client,
                self.retry,
            ),
            narration: format!("Analyzing with Claude ({})...", self.model),
            settings: Settings {
                model: self.model,
                max_tokens: self.max_tokens,
                effort: self.effort,
                temperature: self.temperature,
                top_p: self.top_p,
                display: self.display,
                budget_thinking,
                binds_thinking,
                extra_body: self.extra_body,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(model: &str, max_tokens: u32, effort: Option<Effort>) -> Settings {
        Settings {
            binds_thinking: true,
            model: model.to_owned(),
            max_tokens,
            effort,
            temperature: None,
            top_p: None,
            display: None,
            budget_thinking: BUDGET_THINKING_PREFIXES
                .iter()
                .any(|p| model.starts_with(p)),
            extra_body: serde_json::Map::new(),
        }
    }

    fn budget(n: u32) -> Option<NonZeroU32> {
        NonZeroU32::new(n)
    }

    #[test]
    fn budget_models_clamp_into_range() {
        let s = settings("claude-haiku-4-5", 4096, None);
        for (asked, want) in [
            (200, Some(1024)),
            (2000, Some(2000)),
            (4096, Some(4095)),
            (0, None),
        ] {
            let plan = s.thinking(budget(asked), s.max_tokens);
            let got = match plan.config {
                Some(Thinking::Enabled { budget_tokens }) => Some(budget_tokens),
                _ => None,
            };
            assert_eq!(got, want, "budget {asked}");
            assert_eq!(plan.enabled, want.is_some());
        }
        assert!(
            !settings("claude-3-7-sonnet", 1024, None)
                .thinking(budget(4096), 1024)
                .enabled
        );
    }

    #[test]
    fn a_request_cap_lowers_max_tokens_and_the_budget_clamp() {
        let s = settings("claude-haiku-4-5", 4096, None);
        let msgs = [];
        let capped = GenerateRequest::new(&msgs).with_max_tokens(NonZeroU32::new(2048).unwrap());
        assert_eq!(s.max_tokens_for(&capped), 2048);
        let above = GenerateRequest::new(&msgs).with_max_tokens(NonZeroU32::new(9000).unwrap());
        assert_eq!(s.max_tokens_for(&above), 4096);
        let plan = s.thinking(budget(4096), s.max_tokens_for(&capped));
        assert!(matches!(
            plan.config,
            Some(Thinking::Enabled {
                budget_tokens: 2047
            })
        ));
    }

    #[test]
    fn current_models_map_budget_to_effort() {
        let s = settings("claude-opus-5-5", 8192, None);
        for (asked, want) in [(1024, "low"), (4096, "medium"), (32_000, "high")] {
            let plan = s.thinking(budget(asked), s.max_tokens);
            assert!(matches!(plan.config, Some(Thinking::Adaptive { .. })));
            assert_eq!(plan.effort.map(Effort::as_str), Some(want));
        }
        let explicit = settings("claude-sonnet-5-5", 8192, Some(Effort::XHigh));
        assert_eq!(
            explicit.thinking(budget(32_000), 8192).effort,
            Some(&Effort::XHigh)
        );
        let plan = explicit.thinking(None, 8192);
        assert!(plan.config.is_none() && !plan.enabled);
        assert_eq!(plan.effort, Some(&Effort::XHigh));
    }

    #[test]
    fn an_extra_body_field_may_not_repeat_the_adapters() {
        let mut fields = serde_json::Map::new();
        fields.insert("model".into(), "other".into());
        let err = Anthropic::builder()
            .api_key("k")
            .extra_body(fields)
            .build()
            .unwrap_err();
        assert!(matches!(err, Error::ReservedField(f) if f == "model"));
    }

    #[test]
    fn debug_redacts_the_api_key() {
        let b = Anthropic::builder().api_key("sk-secret");
        assert!(!format!("{b:?}").contains("sk-secret"));
    }

    #[test]
    fn a_model_binds_thinking_unless_it_is_known_not_to() {
        for model in [
            "claude-opus-5",
            "claude-opus-5@20260101",
            "claude-sonnet-5-20260101",
            "claude-opus-4-8",
            "claude-haiku-4-5",
        ] {
            assert!(!binds_thinking(model), "{model}");
        }
        for model in [
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-1",
            "claude-opus-6",
            "my-gateway-model",
        ] {
            assert!(binds_thinking(model), "{model}");
        }
    }
}
