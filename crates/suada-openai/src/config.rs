//! Provider configuration: [`OpenAiBuilder`] and the settings each request
//! is built from.

use std::borrow::Cow;
use std::fmt;
use std::ops::Deref;

use reqwest::Url;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};
use suada_core::{GenerateRequest, LlmError};
use suada_llm::call::{Endpoint, default_client};
use suada_llm::http::RetryPolicy;

use crate::{OpenAi, OpenAiEmbedder, OpenAiTranscriber};

/// Model used when none is set: `OpenAI`'s own pick for everyday work and
/// agents at scale. Like the other larger GPT-6 models, it takes tools only
/// through [`Api::Responses`].
pub const DEFAULT_MODEL: &str = "gpt-6.2-sol";

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Which wire protocol requests use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Api {
    /// `POST {base}/responses`. The default for `OpenAI`: the larger GPT-6
    /// models take tools only here.
    Responses,
    /// `POST {base}/chat/completions`, which nearly every compatible
    /// endpoint speaks.
    ChatCompletions,
}

impl Api {
    const fn path(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::ChatCompletions => "chat/completions",
        }
    }

    /// Body fields the adapter writes; an extra field may not repeat one.
    const fn reserved_fields(self) -> &'static [&'static str] {
        match self {
            Self::Responses => &[
                "model",
                "input",
                "tools",
                "tool_choice",
                "text",
                "reasoning",
                "max_output_tokens",
                "temperature",
                "top_p",
                "stream",
            ],
            Self::ChatCompletions => &[
                "model",
                "messages",
                "tools",
                "tool_choice",
                "response_format",
                "reasoning_effort",
                "max_completion_tokens",
                "max_tokens",
                "temperature",
                "top_p",
                "stream",
                "stream_options",
            ],
        }
    }
}

/// How hard the model reasons. Which levels a model accepts varies; the API
/// rejects the rest.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// `none`: no reasoning.
    None,
    /// `minimal`.
    Minimal,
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

impl ReasoningEffort {
    /// The wire name.
    pub fn as_str(&self) -> &str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Other(s) => s,
        }
    }

    /// The level a thinking budget maps to.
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

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for ReasoningEffort {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

/// How detailed a summary of its reasoning the model streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ReasoningSummary {
    /// The most detailed the model supports.
    Auto,
    /// Short.
    Concise,
    /// Long.
    Detailed,
}

/// How an endpoint is asked for a schema-constrained answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum JsonMode {
    /// The `json_schema` format: the endpoint enforces the schema.
    Schema,
    /// The `json_object` format: the endpoint enforces JSON only, so the
    /// schema goes into the conversation as an instruction.
    Object,
    /// Neither: a request for structured output fails before it is sent.
    Unsupported,
}

/// The Chat Completions field an output-token cap is sent in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MaxTokensField {
    /// `max_completion_tokens`, the current name. `OpenAI`'s reasoning
    /// models take only this one.
    MaxCompletionTokens,
    /// `max_tokens`, the deprecated name, which every compatible endpoint
    /// knows and some know alone.
    MaxTokens,
}

/// A provider configuration error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// No API key was given and `OPENAI_API_KEY` is unset or empty.
    #[error("openai: no API key: set OPENAI_API_KEY or call OpenAiBuilder::api_key")]
    MissingApiKey,
    /// The API key cannot be sent as an HTTP header value.
    #[error("openai: API key contains characters not allowed in an HTTP header")]
    InvalidApiKey,
    /// The model is empty, or a compatible endpoint, which has no default,
    /// was given none.
    #[error("openai: no model: call OpenAiBuilder::model")]
    MissingModel,
    /// The base URL is not an absolute HTTP(S) URL, or carries credentials,
    /// a query or a fragment.
    #[error(
        "openai: base URL must be an absolute HTTP(S) URL without credentials, query or fragment"
    )]
    InvalidBaseUrl,
    /// The HTTP client could not be built (TLS backend initialization).
    #[error("openai: building the HTTP client")]
    Client(#[source] reqwest::Error),
    /// An extra body field names one the adapter sets itself.
    #[error("openai: extra body field `{0}` is set by the adapter")]
    ReservedField(String),
}

/// Everything a request is built from, fixed at construction.
#[derive(Debug, Clone)]
pub(crate) struct Settings {
    /// The adapter name errors and provider state carry.
    pub(crate) provider: Cow<'static, str>,
    pub(crate) api: Api,
    pub(crate) model: String,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) max_tokens_field: MaxTokensField,
    pub(crate) effort: Option<ReasoningEffort>,
    pub(crate) summary: Option<ReasoningSummary>,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) json_mode: JsonMode,
    pub(crate) image_input: bool,
    /// Fields sent in every body as given.
    pub(crate) extra_body: ExtraBody,
}

/// Extra body fields. `Debug` shows their names only: a value may be a
/// router's key or a user's ID.
#[derive(Clone, Default, Serialize)]
#[serde(transparent)]
pub(crate) struct ExtraBody(Map<String, Value>);

impl Deref for ExtraBody {
    type Target = Map<String, Value>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Debug for ExtraBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.0.keys()).finish()
    }
}

impl Settings {
    /// The output cap `req` is sent with, if any: the lower of the
    /// configured one and the request's own.
    pub(crate) fn max_tokens_for(&self, req: &GenerateRequest<'_>) -> Option<u32> {
        let asked = req.max_tokens.map(std::num::NonZeroU32::get);
        match (self.max_tokens, asked) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The effort `req` is sent with: the configured one, or the level its
    /// thinking budget maps to on a model known to take one.
    pub(crate) fn effort_for(&self, req: &GenerateRequest<'_>) -> Option<&ReasoningEffort> {
        self.effort.as_ref().or_else(|| {
            req.thinking_budget
                .filter(|_| takes_effort(&self.model, self.api))
                .map(|budget| ReasoningEffort::for_budget(budget.get()))
        })
    }

    /// `temperature` and `top_p` beside `effort`: the API rejects them
    /// while a model reasons.
    pub(crate) fn sampling(&self, effort: Option<&ReasoningEffort>) -> (Option<f64>, Option<f64>) {
        match effort {
            None | Some(ReasoningEffort::None) => (self.temperature, self.top_p),
            Some(_) => (None, None),
        }
    }

    pub(crate) fn invalid_request(&self, detail: String) -> LlmError {
        LlmError::InvalidRequest {
            provider: self.provider.clone(),
            detail,
        }
    }
}

/// Whether a thinking budget may be sent as an effort to `model`: models
/// that do not reason reject the field, so only names known to reason get
/// it. An explicit [`OpenAiBuilder::reasoning_effort`] is sent regardless.
///
/// Through Chat Completions the GPT-5 and later families are left out:
/// there they reject tools beside any effort but `none`.
fn takes_effort(model: &str, api: Api) -> bool {
    let model = model.to_ascii_lowercase();
    // `openai/o4-mini` on a router, `ft:o4-mini:org` for a fine-tune.
    let model = model.rsplit('/').next().unwrap_or_default();
    let model = model.strip_prefix("ft:").unwrap_or(model);
    let named = model.contains("reasoning") && !model.contains("non-reasoning");
    if ["o1", "o3", "o4"].iter().any(|p| model.starts_with(p)) || named {
        return true;
    }
    // Closed: every GPT family since reasons, bar the `-chat` variants. The
    // `-pro` ones take only the higher levels, which a budget may not mean.
    let older = ["gpt-3", "gpt-4"].iter().any(|p| model.starts_with(p));
    let special = ["-chat", "-pro"].iter().any(|s| model.contains(s));
    api == Api::Responses && model.starts_with("gpt-") && !older && !special
}

/// Configures an [`OpenAi`] provider or an [`OpenAiEmbedder`].
///
/// ```no_run
/// use suada_openai::{OpenAi, ReasoningEffort};
///
/// let llm = OpenAi::builder()
///     .model("gpt-6.3-astra")
///     .reasoning_effort(ReasoningEffort::High)
///     .build()?; // reads OPENAI_API_KEY
/// # Ok::<_, suada_openai::Error>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct OpenAiBuilder {
    /// `None` for a compatible endpoint until one is set.
    model: Option<String>,
    api_key: Option<String>,
    base_url: Option<String>,
    /// Fall back to the `OPENAI_*` variables, and insist on a key.
    official: bool,
    /// The model and extra body fields are filled in by `build`.
    settings: Settings,
    retry: RetryPolicy,
    client: Option<reqwest::Client>,
    headers: HeaderMap,
}

impl fmt::Debug for OpenAiBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the API key must never reach a log, nor a password
        // in a URL `build` has yet to refuse.
        let base_url = self.base_url.as_deref();
        let base_url = base_url.map(|u| check_base_url(u).unwrap_or("<invalid>"));
        f.debug_struct("OpenAiBuilder")
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("base_url", &base_url)
            .field("settings", &self.settings)
            .field("retry", &self.retry)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl OpenAiBuilder {
    pub(crate) fn openai() -> Self {
        Self {
            model: Some(DEFAULT_MODEL.to_owned()),
            api_key: None,
            base_url: None,
            official: true,
            settings: Settings {
                provider: Cow::Borrowed("openai"),
                api: Api::Responses,
                model: String::new(),
                max_tokens: None,
                max_tokens_field: MaxTokensField::MaxCompletionTokens,
                effort: None,
                summary: None,
                temperature: None,
                top_p: None,
                json_mode: JsonMode::Schema,
                image_input: true,
                extra_body: ExtraBody::default(),
            },
            retry: RetryPolicy::default(),
            client: None,
            headers: HeaderMap::new(),
        }
    }

    pub(crate) fn compat(name: String, base_url: String) -> Self {
        let mut builder = Self::openai();
        builder.model = None;
        builder.base_url = Some(base_url);
        builder.official = false;
        builder.settings.provider = Cow::Owned(name);
        builder.settings.api = Api::ChatCompletions;
        builder.settings.max_tokens_field = MaxTokensField::MaxTokens;
        builder.settings.json_mode = JsonMode::Unsupported;
        builder.settings.image_input = false;
        builder
    }

    /// Sets the API key, sent as a bearer token. [`OpenAi::builder`]
    /// defaults to `OPENAI_API_KEY`; [`OpenAi::compat`] to none.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Sets the API root, version segment included. [`OpenAi::builder`]
    /// defaults to `OPENAI_BASE_URL`, then `https://api.openai.com/v1`.
    ///
    /// For Azure `OpenAI` this is the resource's v1 root, the model is the
    /// deployment's name, and the key goes in Azure's own header:
    ///
    /// ```
    /// use suada_openai::{HeaderName, HeaderValue, OpenAi};
    ///
    /// let mut key = HeaderValue::from_static("azure-key");
    /// key.set_sensitive(true);
    /// let llm = OpenAi::builder()
    ///     .base_url("https://my-resource.openai.azure.com/openai/v1")
    ///     .model("my-deployment")
    ///     .header(HeaderName::from_static("api-key"), key)
    ///     .build()?;
    /// # Ok::<_, suada_openai::Error>(())
    /// ```
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Sets the model. [`OpenAi::builder`] defaults to [`DEFAULT_MODEL`].
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the wire protocol. [`OpenAi::builder`] defaults to
    /// [`Api::Responses`], [`OpenAi::compat`] to [`Api::ChatCompletions`].
    pub const fn api(mut self, api: Api) -> Self {
        self.settings.api = api;
        self
    }

    /// Caps each call's output tokens, reasoning included. Unset, the
    /// model's own limit applies.
    pub const fn max_tokens(mut self, n: u32) -> Self {
        self.settings.max_tokens = Some(n);
        self
    }

    /// Sets the field a token cap is sent in through Chat Completions.
    /// [`OpenAi::builder`] defaults to
    /// [`MaxTokensField::MaxCompletionTokens`], [`OpenAi::compat`] to
    /// [`MaxTokensField::MaxTokens`].
    pub const fn max_tokens_field(mut self, field: MaxTokensField) -> Self {
        self.settings.max_tokens_field = field;
        self
    }

    /// Sends a reasoning effort on every request, overriding the level a
    /// thinking budget maps to. Through Chat Completions, GPT-5.4 and later
    /// accept tools only with [`ReasoningEffort::None`].
    pub fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.settings.effort = Some(effort);
        self
    }

    /// Asks for a summary of the reasoning, streamed as
    /// [`Delta::Thought`](suada_core::Delta::Thought). [`Api::Responses`]
    /// only. Off by default: `OpenAI` may ask for a verified organization.
    pub const fn reasoning_summary(mut self, summary: ReasoningSummary) -> Self {
        self.settings.summary = Some(summary);
        self
    }

    /// Pins the sampling temperature. Not sent beside a reasoning effort,
    /// which the API rejects; a model that reasons by default rejects it
    /// too, so leave it unset for those.
    pub const fn temperature(mut self, t: f64) -> Self {
        self.settings.temperature = Some(t);
        self
    }

    /// Pins nucleus sampling; same caveats as
    /// [`temperature`](Self::temperature).
    pub const fn top_p(mut self, p: f64) -> Self {
        self.settings.top_p = Some(p);
        self
    }

    /// Declares how the endpoint takes a request for structured output.
    /// [`OpenAi::builder`] defaults to [`JsonMode::Schema`],
    /// [`OpenAi::compat`] to [`JsonMode::Unsupported`].
    pub const fn json_mode(mut self, mode: JsonMode) -> Self {
        self.settings.json_mode = mode;
        self
    }

    /// Declares whether the model reads images, which
    /// [`capabilities`](suada_core::LlmProvider::capabilities) reports. An
    /// image in the conversation is sent either way. [`OpenAi::builder`]
    /// defaults to yes, [`OpenAi::compat`] to no.
    pub const fn image_input(mut self, yes: bool) -> Self {
        self.settings.image_input = yes;
        self
    }

    /// Sets the retry policy for requests that fail before streaming.
    pub const fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Sends `value` as header `name` on every request: a gateway's routing
    /// header, `OpenAI-Organization`, Azure's `api-key`. Replaces a header
    /// of that name set before, the adapter's own included; with an
    /// `authorization` or `api-key` header no other key is needed or sent.
    pub fn header(mut self, name: HeaderName, value: HeaderValue) -> Self {
        self.headers.insert(name, value);
        self
    }

    /// Adds `fields` to every request body as given: a parameter the
    /// adapter does not set (`seed`, `service_tier`, `prompt_cache_key`, a
    /// router's own). A field the adapter sets itself is refused by
    /// [`build`](Self::build), so nothing is silently sent twice. `store`
    /// may be given here; otherwise the Responses API is told `false`.
    pub fn extra_body(mut self, fields: Map<String, Value>) -> Self {
        self.settings.extra_body.0.extend(fields);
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
    /// [`Error::MissingApiKey`], [`Error::InvalidApiKey`],
    /// [`Error::MissingModel`], [`Error::InvalidBaseUrl`] and
    /// [`Error::ReservedField`] name what to fix; [`Error::Client`] means
    /// the default HTTP client could not start its TLS backend.
    pub fn build(mut self) -> Result<OpenAi, Error> {
        let reserved = self.settings.api.reserved_fields();
        let mut extra = self.settings.extra_body.keys();
        if let Some(field) = extra.find(|k| reserved.contains(&k.as_str())) {
            return Err(Error::ReservedField(field.clone()));
        }
        let model = self.model.take().filter(|m| !m.is_empty());
        self.settings.model = model.ok_or(Error::MissingModel)?;
        let settings = self.settings.clone();
        let narration = match &*settings.provider {
            "openai" => "Analyzing with OpenAI...".to_owned(),
            name => format!("Analyzing with {name}..."),
        };
        Ok(OpenAi {
            endpoint: self.endpoint(settings.api.path(), os_env)?,
            narration,
            settings,
        })
    }

    /// Builds an embedder for `model` on this endpoint
    /// ([`DEFAULT_EMBEDDING_MODEL`](crate::DEFAULT_EMBEDDING_MODEL) on
    /// `OpenAI`). Only the connection settings apply to it: key, base URL,
    /// headers, retry and client.
    ///
    /// # Errors
    ///
    /// As [`build`](Self::build), for those settings.
    pub fn build_embedder(self, model: impl Into<String>) -> Result<OpenAiEmbedder, Error> {
        let model = model.into();
        if model.is_empty() {
            return Err(Error::MissingModel);
        }
        Ok(OpenAiEmbedder::new(
            self.endpoint("embeddings", os_env)?,
            model,
        ))
    }

    /// Builds a [`Transcriber`](suada_core::audio::Transcriber) for `model`
    /// ([`DEFAULT_TRANSCRIPTION_MODEL`](crate::DEFAULT_TRANSCRIPTION_MODEL)
    /// for `OpenAI`) from the connection settings, as
    /// [`build_embedder`](Self::build_embedder) does.
    ///
    /// # Errors
    ///
    /// As [`build_embedder`](Self::build_embedder).
    pub fn build_transcriber(self, model: impl Into<String>) -> Result<OpenAiTranscriber, Error> {
        let model = model.into();
        if model.is_empty() {
            return Err(Error::MissingModel);
        }
        let official = self.official;
        let endpoint = self.endpoint("audio/transcriptions", os_env)?;
        Ok(OpenAiTranscriber::new(endpoint, model, official))
    }

    fn endpoint(self, path: &str, env: fn(&str) -> Option<String>) -> Result<Endpoint, Error> {
        // Only for `OpenAI` itself: its key is not for anyone else.
        let env = |name| self.official.then(|| env(name)).flatten();
        let mut headers = HeaderMap::with_capacity(self.headers.len() + 2);
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let authorized =
            self.headers.contains_key(AUTHORIZATION) || self.headers.contains_key("api-key");
        if !authorized {
            let key = self
                .api_key
                .or_else(|| env("OPENAI_API_KEY"))
                .filter(|k| !k.is_empty());
            match key {
                Some(key) => {
                    let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
                        .map_err(|_| Error::InvalidApiKey)?;
                    value.set_sensitive(true);
                    headers.insert(AUTHORIZATION, value);
                }
                None if self.official => return Err(Error::MissingApiKey),
                None => {}
            }
        }
        headers.extend(self.headers);
        let base = self
            .base_url
            .or_else(|| env("OPENAI_BASE_URL"))
            .filter(|u| !u.is_empty());
        let base = match base {
            Some(base) => base,
            None if self.official => DEFAULT_BASE_URL.to_owned(),
            None => return Err(Error::InvalidBaseUrl),
        };
        let client = match self.client {
            Some(client) => client,
            None => default_client().map_err(Error::Client)?,
        };
        Ok(Endpoint::new(
            self.settings.provider,
            format!("{}/{path}", check_base_url(&base)?),
            headers,
            client,
            self.retry,
        ))
    }
}

fn os_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `base` without surrounding space and trailing slashes, when a path can
/// be appended to it. Credentials would end up in logs, and a query or
/// fragment would swallow the path.
fn check_base_url(base: &str) -> Result<&str, Error> {
    let base = base.trim().trim_end_matches('/');
    let url = Url::parse(base).map_err(|_| Error::InvalidBaseUrl)?;
    let plain = matches!(url.scheme(), "http" | "https")
        && url.has_host()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    plain.then_some(base).ok_or(Error::InvalidBaseUrl)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;

    #[test]
    fn only_known_reasoning_models_get_a_budget_as_effort() {
        for (model, chat, responses) in [
            ("o4-mini", true, true),
            ("openai/o3", true, true),
            ("ft:o4-mini:org", true, true),
            ("my-reasoning-model", true, true),
            ("gpt-6.2-sol", false, true),
            ("openai/gpt-5.4-mini", false, true),
            ("gpt-oss-120b", false, true),
            ("gpt-5-chat-latest", false, false),
            ("gpt-5.2-pro", false, false),
            ("x-ai/grok-4-fast-non-reasoning", false, false),
            ("gpt-4o", false, false),
            ("llama3.3", false, false),
            ("my-azure-deployment", false, false),
        ] {
            assert_eq!(takes_effort(model, Api::ChatCompletions), chat, "{model}");
            assert_eq!(takes_effort(model, Api::Responses), responses, "{model}");
        }
    }

    #[test]
    fn the_lower_token_cap_wins() {
        let msgs = [];
        let req = GenerateRequest::new(&msgs);
        let capped = req.with_max_tokens(NonZeroU32::new(100).unwrap());
        let mut settings = OpenAiBuilder::openai().settings;
        assert_eq!(settings.max_tokens_for(&req), None);
        assert_eq!(settings.max_tokens_for(&capped), Some(100));
        settings.max_tokens = Some(50);
        assert_eq!(settings.max_tokens_for(&capped), Some(50));
    }

    #[test]
    fn base_urls_must_take_a_path() {
        for good in ["http://localhost:11434/v1", " https://h/openai/v1// "] {
            let checked = check_base_url(good).unwrap();
            assert!(!checked.ends_with('/') && !checked.ends_with(' '));
        }
        for bad in [
            "",
            "localhost:11434/v1",
            "ftp://h/v1",
            "https://user:pw@h/v1",
            "https://h/v1?api-version=1",
            "https://h/v1#x",
        ] {
            assert!(check_base_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_compatible_endpoint_needs_a_model_but_no_key() {
        let builder = || OpenAi::compat("local", "http://localhost:1/v1");
        assert!(matches!(builder().build(), Err(Error::MissingModel)));
        let llm = builder().model("m").build().unwrap();
        assert!(!llm.endpoint.headers.contains_key(AUTHORIZATION));
        assert_eq!(llm.endpoint.url, "http://localhost:1/v1/chat/completions");
        assert!(matches!(
            OpenAi::compat("local", "").model("m").build(),
            Err(Error::InvalidBaseUrl)
        ));
    }

    #[test]
    fn a_credential_header_replaces_the_bearer_key() {
        let llm = OpenAi::builder()
            .api_key("unused")
            .header(
                HeaderName::from_static("api-key"),
                HeaderValue::from_static("azure"),
            )
            .base_url("https://r.openai.azure.com/openai/v1/")
            .build()
            .unwrap();
        assert!(!llm.endpoint.headers.contains_key(AUTHORIZATION));
        assert_eq!(
            llm.endpoint.url,
            "https://r.openai.azure.com/openai/v1/responses"
        );
    }

    #[test]
    fn reserved_fields_depend_on_the_api() {
        let build = |api, field: &str| {
            let fields = Map::from_iter([(field.to_owned(), Value::Null)]);
            let builder = OpenAi::builder().api_key("k").api(api).extra_body(fields);
            builder.build()
        };
        assert!(matches!(
            build(Api::Responses, "input"),
            Err(Error::ReservedField(f)) if f == "input"
        ));
        assert!(build(Api::ChatCompletions, "input").is_ok());
        assert!(build(Api::ChatCompletions, "messages").is_err());
    }

    #[test]
    fn debug_redacts_the_api_key() {
        let b = OpenAi::builder().api_key("sk-secret");
        assert!(!format!("{b:?}").contains("sk-secret"));
        assert!(!format!("{:?}", b.build().unwrap()).contains("sk-secret"));
        let field = Map::from_iter([("router_key".to_owned(), "sk-secret".into())]);
        let b = OpenAi::compat("t", "https://user:sk-secret@h/v1").extra_body(field);
        let shown = format!("{b:?}");
        assert!(
            !shown.contains("sk-secret") && shown.contains("router_key"),
            "{shown}"
        );
    }

    #[test]
    fn only_openai_itself_reads_the_environment() {
        let env = |name: &str| Some(format!("http://env/{name}"));
        let own = OpenAi::builder().endpoint("x", env).unwrap();
        assert_eq!(own.url, "http://env/OPENAI_BASE_URL/x");
        assert!(own.headers.contains_key(AUTHORIZATION));
        let other = OpenAi::compat("t", "http://h/v1")
            .endpoint("x", env)
            .unwrap();
        assert_eq!(other.url, "http://h/v1/x");
        assert!(!other.headers.contains_key(AUTHORIZATION));
    }
}
