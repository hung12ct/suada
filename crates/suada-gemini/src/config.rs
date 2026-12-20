//! Provider configuration: [`GeminiBuilder`], where requests go, and the
//! settings each request is built from.

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use reqwest::Url;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::Serialize;
use suada_core::GenerateRequest;
use suada_llm::call::{Credentials, Endpoint, default_client};
use suada_llm::http::RetryPolicy;

use crate::{Gemini, GeminiEmbedder, GeminiTranscriber};

/// Model used when none is set: Google's latest Flash model.
pub const DEFAULT_MODEL: &str = "gemini-3.8-flash";

const GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";
/// Vertex AI's global endpoint: new models are served there first.
const VERTEX_GLOBAL: &str = "global";

/// How much a model thinks before it answers (`thinkingLevel`). Which levels
/// a model takes varies (Gemini 3.8 Flash: low to high); the API rejects
/// the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum ThinkingLevel {
    /// Little to no thinking.
    Minimal,
    /// Low.
    Low,
    /// Medium.
    Medium,
    /// High.
    High,
}

impl ThinkingLevel {
    /// The level a thinking budget maps to, with the thresholds the other
    /// adapters use.
    const fn for_budget(budget: u32) -> Self {
        if budget <= 2048 {
            Self::Low
        } else if budget <= 8192 {
            Self::Medium
        } else {
            Self::High
        }
    }

    /// The budget this level stands for on a model that takes budgets,
    /// within its range.
    const fn budget(self, min: u32, max: u32) -> u32 {
        match self {
            // A floor of 128, Pro's least: 1 is in Flash's range but buys
            // no thought.
            Self::Minimal => {
                if min > 128 {
                    min
                } else {
                    128
                }
            }
            Self::Low => 1024,
            Self::Medium => 8192,
            Self::High => max,
        }
    }
}

/// How a model family takes thinking settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingStyle {
    /// `thinkingLevel`: Gemini 3 and later.
    Levels,
    /// `thinkingBudget` in tokens, within the family's range: Gemini 2.5,
    /// which refuses a level.
    Budget { min: u32, max: u32 },
    /// Models that do not think (Gemini 2.0 and earlier): nothing is sent.
    Off,
}

impl ThinkingStyle {
    /// The style of `model`, with Google's documented budget ranges.
    pub(crate) fn of(model: &str) -> Self {
        if model.starts_with("gemini-2.5") {
            let (min, max) = if model.contains("flash-lite") {
                (512, 24_576)
            } else if model.contains("flash") {
                (1, 24_576)
            } else {
                (128, 32_768)
            };
            Self::Budget { min, max }
        } else if model.starts_with("gemini-1") || model.starts_with("gemini-2") {
            Self::Off
        } else {
            Self::Levels
        }
    }
}

/// A provider configuration error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The Gemini API was chosen with no API key or credentials, and
    /// neither `GEMINI_API_KEY` nor `GOOGLE_API_KEY` is set.
    #[error("gemini: no API key: set GEMINI_API_KEY or call GeminiBuilder::api_key or credentials")]
    MissingApiKey,
    /// Vertex AI was chosen with neither credentials nor an API key
    /// (express mode).
    #[error("gemini: Vertex AI needs credentials or an API key")]
    MissingCredentials,
    /// Vertex AI was given credentials but no project, and
    /// `GOOGLE_CLOUD_PROJECT` is unset.
    #[error(
        "gemini: no Vertex AI project: set GOOGLE_CLOUD_PROJECT or call GeminiBuilder::project"
    )]
    MissingProject,
    /// The API key cannot be sent as an HTTP header value.
    #[error("gemini: API key contains characters not allowed in an HTTP header")]
    InvalidApiKey,
    /// An empty model name.
    #[error("gemini: empty model name")]
    MissingModel,
    /// The base URL is not an absolute HTTP(S) URL, or carries credentials,
    /// a query or a fragment.
    #[error(
        "gemini: base URL must be an absolute HTTP(S) URL without credentials, query or fragment"
    )]
    InvalidBaseUrl,
    /// The model name holds a character a URL path cannot take as is
    /// (`/`, `?`, `#`, `%`, space): give the bare name (`gemini-3.8-flash`)
    /// or `models/` and the name.
    #[error("gemini: model names may hold only letters, digits, '.', '-' and '_'")]
    InvalidModel,
    /// The project or location cannot be part of a URL path.
    #[error("gemini: Vertex AI project and location may hold only letters, digits, '-' and '_'")]
    InvalidVertexPath,
    /// The HTTP client could not be built (TLS backend initialization).
    #[error("gemini: building the HTTP client")]
    Client(#[source] reqwest::Error),
    /// An extra field names one the adapter sets itself.
    #[error("gemini: extra field `{0}` is set by the adapter")]
    ReservedField(String),
    /// The embedder is built for the Gemini API only: Vertex AI serves
    /// embeddings through another method.
    #[error("gemini: the embedder needs the Gemini API, not Vertex AI")]
    EmbedderOnVertex,
}

/// Body fields the adapter writes.
const RESERVED_FIELDS: &[&str] = &[
    "contents",
    "systemInstruction",
    "tools",
    "toolConfig",
    "generationConfig",
];

/// `generationConfig` fields the adapter writes.
const RESERVED_GENERATION: &[&str] = &[
    "temperature",
    "topP",
    "seed",
    "maxOutputTokens",
    "responseMimeType",
    "responseJsonSchema",
    "responseSchema",
    "thinkingConfig",
];

/// `thinkingConfig` as sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ThinkingConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_level: Option<ThinkingLevel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_budget: Option<u32>,
    /// Thought summaries stream as [`Delta::Thought`](suada_core::Delta).
    include_thoughts: bool,
}

/// Everything a request is built from, fixed at construction.
pub(crate) struct Settings {
    pub(crate) model: String,
    pub(crate) max_output_tokens: Option<NonZeroU32>,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) seed: Option<i32>,
    pub(crate) thinking_level: Option<ThinkingLevel>,
    pub(crate) thinking_style: ThinkingStyle,
    pub(crate) extra_body: serde_json::Map<String, serde_json::Value>,
    pub(crate) extra_generation: serde_json::Map<String, serde_json::Value>,
}

impl Settings {
    /// The output cap `req` is sent with: the smaller of the configured one
    /// and the request's own; none when neither is set (the model's own).
    pub(crate) fn max_output_tokens_for(&self, req: &GenerateRequest<'_>) -> Option<u32> {
        let cap = match (self.max_output_tokens, req.max_tokens) {
            (Some(a), Some(b)) => a.min(b),
            (a, b) => a.or(b)?,
        };
        Some(cap.get())
    }

    /// Thinking for a request with `budget`. A configured level wins over
    /// the request's budget. Gemini 3 and later get a level (a budget maps
    /// to the matching one); Gemini 2.5 gets a budget within its range (a
    /// level maps to one); with neither, or on a model that does not think,
    /// nothing is sent and the model's default applies.
    pub(crate) fn thinking(&self, budget: Option<NonZeroU32>) -> Option<ThinkingConfig> {
        let (level, budget) = match (self.thinking_style, self.thinking_level, budget) {
            (ThinkingStyle::Off, ..) | (_, None, None) => return None,
            (ThinkingStyle::Levels, Some(level), _) => (Some(level), None),
            (ThinkingStyle::Levels, None, Some(b)) => {
                (Some(ThinkingLevel::for_budget(b.get())), None)
            }
            (ThinkingStyle::Budget { min, max }, Some(level), _) => {
                (None, Some(level.budget(min, max)))
            }
            (ThinkingStyle::Budget { min, max }, None, Some(b)) => {
                (None, Some(b.get().clamp(min, max)))
            }
        };
        Some(ThinkingConfig {
            thinking_level: level,
            thinking_budget: budget,
            include_thoughts: true,
        })
    }
}

/// Where requests go: the Gemini API, or Vertex AI.
#[derive(Debug, Clone)]
enum Backend {
    Gemini,
    Vertex {
        project: Option<String>,
        location: Option<String>,
    },
}

/// Configures a [`Gemini`] provider, or an embedder or transcriber on the
/// same connection settings.
///
/// ```no_run
/// use suada_gemini::{Gemini, ThinkingLevel};
///
/// let llm = Gemini::builder()
///     .model("gemini-3.8-flash")
///     .thinking_level(ThinkingLevel::High)
///     .build()?; // reads GEMINI_API_KEY
/// # Ok::<_, suada_gemini::Error>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct GeminiBuilder {
    backend: Backend,
    api_key: Option<String>,
    credentials: Option<Arc<dyn Credentials>>,
    base_url: Option<String>,
    model: String,
    max_output_tokens: Option<NonZeroU32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<i32>,
    thinking_level: Option<ThinkingLevel>,
    retry: RetryPolicy,
    headers: HeaderMap,
    client: Option<reqwest::Client>,
    extra_body: serde_json::Map<String, serde_json::Value>,
    extra_generation: serde_json::Map<String, serde_json::Value>,
}

impl fmt::Debug for GeminiBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the key and the headers may hold secrets.
        f.debug_struct("GeminiBuilder")
            .field("backend", &self.backend)
            .field("api_key", &self.api_key.as_ref().map(|_| "…"))
            .field("credentials", &self.credentials.is_some())
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("thinking_level", &self.thinking_level)
            .field("retry", &self.retry)
            .finish_non_exhaustive()
    }
}

impl GeminiBuilder {
    fn new(backend: Backend) -> Self {
        Self {
            backend,
            api_key: None,
            credentials: None,
            base_url: None,
            model: DEFAULT_MODEL.to_owned(),
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            seed: None,
            thinking_level: None,
            retry: RetryPolicy::default(),
            headers: HeaderMap::new(),
            client: None,
            extra_body: serde_json::Map::new(),
            extra_generation: serde_json::Map::new(),
        }
    }

    /// The Gemini API (`generativelanguage.googleapis.com`).
    pub(crate) fn gemini() -> Self {
        Self::new(Backend::Gemini)
    }

    /// Vertex AI.
    pub(crate) fn vertex() -> Self {
        Self::new(Backend::Vertex {
            project: None,
            location: None,
        })
    }

    /// The API key. Default: `GEMINI_API_KEY`, then `GOOGLE_API_KEY`, for
    /// the Gemini API; on Vertex AI a key selects express mode, with no
    /// project.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Credentials asked for each call's `authorization` header, such as an
    /// OAuth token source ([`AdcCredentials`](crate::AdcCredentials) with
    /// the `adc` feature). Taken over an API key.
    pub fn credentials(mut self, credentials: Arc<dyn Credentials>) -> Self {
        self.credentials = Some(credentials);
        self
    }

    /// The Vertex AI project. Default: `GOOGLE_CLOUD_PROJECT`. Ignored on
    /// the Gemini API.
    pub fn project(mut self, project: impl Into<String>) -> Self {
        if let Backend::Vertex { project: p, .. } = &mut self.backend {
            *p = Some(project.into());
        }
        self
    }

    /// The Vertex AI location. Default: `GOOGLE_CLOUD_LOCATION`, then
    /// `global`, where Google serves new models first. Ignored on the
    /// Gemini API.
    pub fn location(mut self, location: impl Into<String>) -> Self {
        if let Backend::Vertex { location: l, .. } = &mut self.backend {
            *l = Some(location.into());
        }
        self
    }

    /// The scheme and host requests go to, for a proxy or a test server.
    /// Default: `GOOGLE_GEMINI_BASE_URL` (or `GOOGLE_VERTEX_BASE_URL`), then
    /// Google's.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// The model. Default: [`DEFAULT_MODEL`].
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// A cap on each call's output tokens (`maxOutputTokens`), thinking
    /// included. Default: none, so the model's own limit applies.
    pub const fn max_output_tokens(mut self, n: NonZeroU32) -> Self {
        self.max_output_tokens = Some(n);
        self
    }

    /// The sampling temperature (0 to 2). Default: the model's.
    pub const fn temperature(mut self, t: f64) -> Self {
        self.temperature = Some(t);
        self
    }

    /// Nucleus sampling. Default: the model's.
    pub const fn top_p(mut self, p: f64) -> Self {
        self.top_p = Some(p);
        self
    }

    /// A seed for best-effort reproducible sampling.
    pub const fn seed(mut self, seed: i32) -> Self {
        self.seed = Some(seed);
        self
    }

    /// How much the model thinks on every call, whatever thinking budget a
    /// request carries. Default: a request's budget picks the level, and
    /// without one the model's default applies.
    pub const fn thinking_level(mut self, level: ThinkingLevel) -> Self {
        self.thinking_level = Some(level);
        self
    }

    /// When a call that fails before its response starts is sent again.
    pub const fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// A header sent on every call.
    pub fn header(mut self, name: HeaderName, value: HeaderValue) -> Self {
        self.headers.insert(name, value);
        self
    }

    /// Body fields sent on every chat call as given (`safetySettings`,
    /// `cachedContent`, `labels`). They may not name a field the adapter
    /// writes.
    pub fn extra_body(mut self, fields: serde_json::Map<String, serde_json::Value>) -> Self {
        self.extra_body = fields;
        self
    }

    /// `generationConfig` fields sent on every chat call as given
    /// (`stopSequences`, `mediaResolution`). They may not name a field the
    /// adapter writes.
    pub fn generation_config(mut self, fields: serde_json::Map<String, serde_json::Value>) -> Self {
        self.extra_generation = fields;
        self
    }

    /// The HTTP client. Default: one with the timeouts streaming needs.
    pub fn http_client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Builds the chat provider.
    ///
    /// # Errors
    ///
    /// The [`Error`] naming what to fix.
    pub fn build(mut self) -> Result<Gemini, Error> {
        let reserved = |map: &serde_json::Map<_, _>, names: &[&str]| {
            map.keys()
                .find(|k: &&String| names.contains(&k.as_str()))
                .cloned()
        };
        if let Some(field) = reserved(&self.extra_body, RESERVED_FIELDS)
            .or_else(|| reserved(&self.extra_generation, RESERVED_GENERATION))
        {
            return Err(Error::ReservedField(field));
        }
        let model = model_path(&self.model)?;
        let thinking_style = ThinkingStyle::of(model);
        let settings = Settings {
            model: model.to_owned(),
            max_output_tokens: self.max_output_tokens,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            thinking_level: self.thinking_level,
            thinking_style,
            extra_body: std::mem::take(&mut self.extra_body),
            extra_generation: std::mem::take(&mut self.extra_generation),
        };
        let connection = self.connect(os_env)?;
        let narration = "Analyzing with Gemini...".to_owned();
        Ok(Gemini {
            endpoint: connection.endpoint(&settings.model, "streamGenerateContent?alt=sse"),
            narration,
            settings,
        })
    }

    /// Builds an [`Embedder`](suada_core::Embedder) for `model`
    /// ([`DEFAULT_EMBEDDING_MODEL`](crate::DEFAULT_EMBEDDING_MODEL)) on the
    /// Gemini API, from the connection settings.
    ///
    /// # Errors
    ///
    /// As [`build`](Self::build), and [`Error::EmbedderOnVertex`].
    pub fn build_embedder(self, model: impl Into<String>) -> Result<GeminiEmbedder, Error> {
        if matches!(self.backend, Backend::Vertex { .. }) {
            return Err(Error::EmbedderOnVertex);
        }
        let model = model.into();
        let model = model_path(&model)?.to_owned();
        let endpoint = self.connect(os_env)?.endpoint(&model, "batchEmbedContents");
        Ok(GeminiEmbedder::new(endpoint, &model))
    }

    /// Builds a [`Transcriber`](suada_core::audio::Transcriber) on `model`
    /// ([`DEFAULT_MODEL`] transcribes well), from the connection settings.
    ///
    /// # Errors
    ///
    /// As [`build`](Self::build).
    pub fn build_transcriber(self, model: impl Into<String>) -> Result<GeminiTranscriber, Error> {
        let model = model.into();
        let model = model_path(&model)?.to_owned();
        let endpoint = self.connect(os_env)?.endpoint(&model, "generateContent");
        Ok(GeminiTranscriber::new(endpoint, ThinkingStyle::of(&model)))
    }

    /// Resolves credentials and the URL every method shares.
    fn connect<E>(self, env: impl Fn(&str) -> Result<String, E>) -> Result<Connection, Error> {
        let env = |name: &str| env(name).ok().filter(|v| !v.is_empty());
        let mut headers = HeaderMap::with_capacity(self.headers.len() + 2);
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let key = self.api_key.filter(|k| !k.is_empty());
        let (provider, prefix, key) = match self.backend {
            Backend::Gemini => {
                let key = key.or_else(|| env("GEMINI_API_KEY").or_else(|| env("GOOGLE_API_KEY")));
                if key.is_none() && self.credentials.is_none() {
                    return Err(Error::MissingApiKey);
                }
                let base = self.base_url.or_else(|| env("GOOGLE_GEMINI_BASE_URL"));
                let base = base.unwrap_or_else(|| GEMINI_BASE_URL.to_owned());
                (
                    "gemini",
                    format!("{}/v1beta/models/", check_base_url(&base)?),
                    key,
                )
            }
            Backend::Vertex { project, location } => {
                let base = self.base_url.or_else(|| env("GOOGLE_VERTEX_BASE_URL"));
                let (prefix, key) = if self.credentials.is_some() {
                    (vertex_prefix(project, location, base, &env)?, None)
                } else {
                    // Express mode: an API key, no project.
                    let key = key.or_else(|| env("GOOGLE_API_KEY"));
                    if key.is_none() {
                        return Err(Error::MissingCredentials);
                    }
                    let base = base.unwrap_or_else(|| vertex_host(VERTEX_GLOBAL));
                    let prefix = format!("{}/v1/publishers/google/models/", check_base_url(&base)?);
                    (prefix, key)
                };
                ("vertex", prefix, key)
            }
        };
        if self.credentials.is_none()
            && let Some(key) = key
        {
            let mut value = HeaderValue::from_str(&key).map_err(|_| Error::InvalidApiKey)?;
            value.set_sensitive(true);
            headers.insert("x-goog-api-key", value);
        }
        headers.extend(self.headers);
        let client = match self.client {
            Some(client) => client,
            None => default_client().map_err(Error::Client)?,
        };
        Ok(Connection {
            provider,
            prefix,
            headers,
            client,
            retry: self.retry,
            credentials: self.credentials,
        })
    }
}

/// The URL up to the model name on Vertex AI with credentials: a project
/// and location, from the builder or the environment.
fn vertex_prefix(
    project: Option<String>,
    location: Option<String>,
    base: Option<String>,
    env: &impl Fn(&str) -> Option<String>,
) -> Result<String, Error> {
    let project = project
        .filter(|p| !p.is_empty())
        .or_else(|| env("GOOGLE_CLOUD_PROJECT"))
        .ok_or(Error::MissingProject)?;
    let location = location
        .filter(|l| !l.is_empty())
        .or_else(|| env("GOOGLE_CLOUD_LOCATION"))
        .unwrap_or_else(|| VERTEX_GLOBAL.to_owned());
    if !is_path_safe(&project) || !is_path_safe(&location) {
        return Err(Error::InvalidVertexPath);
    }
    let base = base.unwrap_or_else(|| vertex_host(&location));
    Ok(format!(
        "{}/v1/projects/{project}/locations/{location}/publishers/google/models/",
        check_base_url(&base)?
    ))
}

/// What every method of one backend shares.
struct Connection {
    provider: &'static str,
    /// The URL up to the model name.
    prefix: String,
    headers: HeaderMap,
    client: reqwest::Client,
    retry: RetryPolicy,
    credentials: Option<Arc<dyn Credentials>>,
}

impl Connection {
    /// The endpoint of `method` (`generateContent`) on `model`.
    fn endpoint(self, model: &str, method: &str) -> Endpoint {
        let url = format!("{}{model}:{method}", self.prefix);
        let endpoint = Endpoint::new(
            self.provider.into(),
            url,
            self.headers,
            self.client,
            self.retry,
        );
        match self.credentials {
            Some(credentials) => endpoint.with_credentials(credentials),
            None => endpoint,
        }
    }
}

/// The model's name in a URL path: without the `models/` prefix the Gemini
/// API lists it with.
fn model_path(model: &str) -> Result<&str, Error> {
    let model = model.trim();
    let model = model.strip_prefix("models/").unwrap_or(model);
    if model.is_empty() {
        return Err(Error::MissingModel);
    }
    let plain = !model.starts_with('.')
        && model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'));
    plain.then_some(model).ok_or(Error::InvalidModel)
}

fn os_env(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(name)
}

fn vertex_host(location: &str) -> String {
    if location == VERTEX_GLOBAL {
        "https://aiplatform.googleapis.com".to_owned()
    } else {
        format!("https://{location}-aiplatform.googleapis.com")
    }
}

fn is_path_safe(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

/// `base` without surrounding space and trailing slashes, when a path can
/// be appended to it.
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
    use std::collections::HashMap;

    use super::*;

    fn env(vars: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, ()> {
        let vars: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| vars.get(name).cloned().ok_or(())
    }

    struct Fixed;

    impl Credentials for Fixed {
        fn authorization(
            &self,
        ) -> suada_core::BoxFuture<'_, Result<HeaderValue, suada_core::LlmError>> {
            Box::pin(async { Ok(HeaderValue::from_static("Bearer t")) })
        }
    }

    #[test]
    fn each_backend_resolves_its_own_url_and_key() {
        let gemini = GeminiBuilder::gemini()
            .connect(env(&[("GOOGLE_API_KEY", "g")]))
            .unwrap()
            .endpoint("gemini-x", "generateContent");
        assert_eq!(
            gemini.url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-x:generateContent"
        );
        assert_eq!(gemini.headers["x-goog-api-key"], "g");
        assert!(gemini.headers["x-goog-api-key"].is_sensitive());

        let regional = GeminiBuilder::vertex()
            .credentials(Arc::new(Fixed))
            .location("europe-west4")
            .connect(env(&[
                ("GOOGLE_CLOUD_PROJECT", "p-1"),
                ("GOOGLE_API_KEY", "g"),
            ]))
            .unwrap()
            .endpoint("gemini-x", "generateContent");
        assert_eq!(
            regional.url,
            "https://europe-west4-aiplatform.googleapis.com/v1/projects/p-1/locations/europe-west4/publishers/google/models/gemini-x:generateContent"
        );
        assert!(regional.credentials.is_some());
        assert!(!regional.headers.contains_key("x-goog-api-key"));

        let global = GeminiBuilder::vertex()
            .credentials(Arc::new(Fixed))
            .project("p")
            .connect(env(&[]))
            .unwrap()
            .endpoint("m", "generateContent");
        assert!(
            global
                .url
                .starts_with("https://aiplatform.googleapis.com/v1/projects/p/locations/global/")
        );

        let express = GeminiBuilder::vertex()
            .api_key("k")
            .connect(env(&[]))
            .unwrap()
            .endpoint("m", "generateContent");
        assert_eq!(
            express.url,
            "https://aiplatform.googleapis.com/v1/publishers/google/models/m:generateContent"
        );
    }

    #[test]
    fn missing_or_unsafe_settings_are_named() {
        let err = |b: GeminiBuilder| b.connect(env(&[])).err().unwrap();
        assert!(matches!(err(GeminiBuilder::gemini()), Error::MissingApiKey));
        assert!(matches!(
            err(GeminiBuilder::vertex()),
            Error::MissingCredentials
        ));
        let no_project = GeminiBuilder::vertex().credentials(Arc::new(Fixed));
        assert!(matches!(err(no_project), Error::MissingProject));
        let traversal = GeminiBuilder::vertex()
            .credentials(Arc::new(Fixed))
            .project("../x");
        assert!(matches!(err(traversal), Error::InvalidVertexPath));
        let query = GeminiBuilder::gemini()
            .api_key("k")
            .base_url("https://h/?a=1");
        assert!(matches!(err(query), Error::InvalidBaseUrl));
        assert!(matches!(model_path(" models/ "), Err(Error::MissingModel)));
        assert_eq!(model_path("models/gemini-x").unwrap(), "gemini-x");
        assert_eq!(model_path("gemini-3.8-flash").unwrap(), "gemini-3.8-flash");
        for bad in [
            "gemini-3#x",
            "m?x=1",
            "../../projects/other",
            "publishers/google/models/g",
            "a b",
            "%2e",
        ] {
            assert!(matches!(model_path(bad), Err(Error::InvalidModel)), "{bad}");
        }
        let reserved = GeminiBuilder::gemini()
            .api_key("k")
            .generation_config([("seed".to_owned(), 1.into())].into_iter().collect())
            .build();
        assert!(matches!(reserved, Err(Error::ReservedField(f)) if f == "seed"));
    }

    #[test]
    fn thinking_takes_the_form_each_family_accepts() {
        let settings = |model: &str, level| Settings {
            model: model.to_owned(),
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            seed: None,
            thinking_level: level,
            thinking_style: ThinkingStyle::of(model),
            extra_body: serde_json::Map::new(),
            extra_generation: serde_json::Map::new(),
        };
        let budget = NonZeroU32::new;
        let json = |c| serde_json::to_value(c).unwrap();
        let three = settings("gemini-3.8-flash", None);
        assert_eq!(three.thinking(None), None);
        assert_eq!(
            json(three.thinking(budget(1024))),
            serde_json::json!({"thinkingLevel": "LOW", "includeThoughts": true})
        );
        assert_eq!(
            json(three.thinking(budget(8192))),
            serde_json::json!({"thinkingLevel": "MEDIUM", "includeThoughts": true})
        );
        assert_eq!(
            json(settings("gemini-2.5-pro", None).thinking(budget(3000))),
            serde_json::json!({"thinkingBudget": 3000, "includeThoughts": true})
        );
        // 2.5 refuses a level: it goes as the budget it stands for, and a
        // budget stays within the family's range.
        let fixed = settings("gemini-2.5-pro", Some(ThinkingLevel::High));
        assert_eq!(
            json(fixed.thinking(budget(100))),
            serde_json::json!({"thinkingBudget": 32768, "includeThoughts": true})
        );
        assert_eq!(
            json(settings("gemini-2.5-flash-lite", None).thinking(budget(100))),
            serde_json::json!({"thinkingBudget": 512, "includeThoughts": true})
        );
        assert_eq!(
            json(settings("gemini-2.5-flash", None).thinking(budget(99_999))),
            serde_json::json!({"thinkingBudget": 24576, "includeThoughts": true})
        );
        // Models that do not think get nothing.
        let old = settings("gemini-2.0-flash", Some(ThinkingLevel::High));
        assert_eq!(old.thinking(budget(4000)), None);
    }
}
