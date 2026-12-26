//! The contract between the agent loop and model backends.

use std::borrow::Cow;
use std::error::Error as StdError;
use std::future::poll_fn;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use futures_core::Stream;
use serde_json::value::RawValue;

use crate::message::{ImagePart, Message, ProviderState, ToolCall};
use crate::usage::TokenUsage;

/// A boxed, `Send` stream borrowing for `'a`.
pub type BoxStream<'a, T> = Pin<Box<dyn Stream<Item = T> + Send + 'a>>;

/// A boxed, `Send` future borrowing for `'a`: the return type of async
/// methods on object-safe traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Turns text into fixed-size vectors (tool selection, retrieval).
///
/// One call embeds a batch and returns one vector per input, in order; all
/// vectors share one dimensionality. Provider crates implement it next to
/// their [`LlmProvider`].
pub trait Embedder: Send + Sync {
    /// Embeds `texts`.
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>>;
}

impl<E: Embedder + ?Sized> Embedder for Arc<E> {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        (**self).embed(texts)
    }
}

impl<E: Embedder + ?Sized> Embedder for Box<E> {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        (**self).embed(texts)
    }
}

/// Describes an image or other media with a multimodal model: reading
/// text in a screenshot, a chart, a scanned page.
///
/// `suada_llm::Analyzer` implements it over any [`LlmProvider`] that takes
/// images.
pub trait MediaAnalyzer: Send + Sync {
    /// What `prompt` asks of `media`, as text.
    fn analyze<'a>(
        &'a self,
        media: &'a ImagePart,
        prompt: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>>;
}

impl<T: MediaAnalyzer + ?Sized> MediaAnalyzer for Arc<T> {
    fn analyze<'a>(
        &'a self,
        media: &'a ImagePart,
        prompt: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>> {
        (**self).analyze(media, prompt)
    }
}

impl<T: MediaAnalyzer + ?Sized> MediaAnalyzer for Box<T> {
    fn analyze<'a>(
        &'a self,
        media: &'a ImagePart,
        prompt: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>> {
        (**self).analyze(media, prompt)
    }
}

/// A model backend.
///
/// One method returns the response as a stream of [`Delta`]s. Dropping the
/// stream cancels the request, so there is no separate cancellation
/// argument. The trait is object-safe: the loop holds an
/// `Arc<dyn LlmProvider>`.
///
/// Stream contract:
/// - Text arrives as [`Delta::Text`] chunks, in order.
/// - Each tool call is yielded once, as [`Delta::ToolCall`], as soon as it
///   is complete, which may be before the response ends.
/// - Usage arrives as one or more [`Delta::Usage`] items; they add up.
/// - A failure is the stream's last item. Deltas before it are real output
///   (a truncated response is a valid prefix) and were billed.
///
/// ```
/// use suada_core::{BoxStream, Delta, GenerateRequest, LlmError, LlmProvider};
///
/// struct Echo;
///
/// impl LlmProvider for Echo {
///     fn stream<'a>(&'a self, req: &'a GenerateRequest<'a>)
///         -> BoxStream<'a, Result<Delta, LlmError>>
///     {
///         let last = req.messages.last().map(|m| m.content.clone()).unwrap_or_default();
///         Box::pin(Once(Some(Ok(Delta::Text(last)))))
///     }
/// }
///
/// // A one-item stream, to keep the example dependency-free.
/// struct Once(Option<Result<Delta, LlmError>>);
/// impl futures_core::Stream for Once {
///     type Item = Result<Delta, LlmError>;
///     fn poll_next(
///         mut self: std::pin::Pin<&mut Self>,
///         _: &mut std::task::Context<'_>,
///     ) -> std::task::Poll<Option<Self::Item>> {
///         std::task::Poll::Ready(self.0.take())
///     }
/// }
/// ```
pub trait LlmProvider: Send + Sync {
    /// Starts generating a response to `req`.
    fn stream<'a>(&'a self, req: &'a GenerateRequest<'a>)
    -> BoxStream<'a, Result<Delta, LlmError>>;

    /// What this adapter can put on the wire. `None` means unknown, not
    /// "nothing": callers that need a capability decide how to treat it.
    ///
    /// Wrappers around one provider must forward its answer, `None`
    /// included. A router that cannot know its target in advance reports
    /// the [intersection](LlmCapabilities::intersect) of its members,
    /// counting an undeclared member as [`LlmCapabilities::NONE`].
    fn capabilities(&self) -> Option<LlmCapabilities> {
        None
    }

    /// Which provider and model would answer `req`, for traces and
    /// metrics; `None` when not known. Asked only while a request is
    /// traced.
    ///
    /// Wrappers must forward it; a router answers for the member it would
    /// send `req` to.
    fn target<'a>(&'a self, req: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        let _ = req;
        None
    }
}

/// Who answers a request, as traces and metrics name it.
///
/// ```
/// use suada_core::ModelTarget;
///
/// let target = ModelTarget::new("anthropic", "claude-opus-5-6");
/// assert_eq!(target.provider, "anthropic");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ModelTarget<'a> {
    /// The provider by its OpenTelemetry name (`gen_ai.provider.name`):
    /// `anthropic`, `openai`, `gcp.gemini`, `gcp.vertex_ai`, `groq`, …
    pub provider: &'a str,
    /// The model as the request names it.
    pub model: &'a str,
}

impl<'a> ModelTarget<'a> {
    /// `model` at `provider`.
    pub const fn new(provider: &'a str, model: &'a str) -> Self {
        Self { provider, model }
    }
}

impl<P: LlmProvider + ?Sized> LlmProvider for Arc<P> {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        (**self).stream(req)
    }

    fn capabilities(&self) -> Option<LlmCapabilities> {
        (**self).capabilities()
    }

    fn target<'a>(&'a self, req: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        (**self).target(req)
    }
}

impl<P: LlmProvider + ?Sized> LlmProvider for Box<P> {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        (**self).stream(req)
    }

    fn capabilities(&self) -> Option<LlmCapabilities> {
        (**self).capabilities()
    }

    fn target<'a>(&'a self, req: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        (**self).target(req)
    }
}

/// Whether the model may call a request's tools.
///
/// [`None`](Self::None) still sends the tool definitions, so the model can
/// read the tool calls already in the conversation and a cached prompt
/// prefix stays valid; it only may not call one. A provider without the
/// option ignores it, so a caller must still handle tool calls it gets back.
///
/// The forcing choices fit a request made outside the loop, one whose
/// answer is the tool call. Not every model takes them: the newest Claude
/// models answer with an HTTP 400, and some compatible servers ignore them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ToolChoice<'a> {
    /// The model decides.
    #[default]
    Auto,
    /// The model must answer without calling a tool.
    None,
    /// The model must call at least one tool.
    Required,
    /// The model must call the tool of this name.
    Tool(&'a str),
}

/// Everything a provider needs for one call. Borrowed, so building a
/// request per loop iteration allocates nothing.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GenerateRequest<'a> {
    /// The conversation, as the loop prepared it (pruned, windowed).
    pub messages: &'a [Message],
    /// Tools the model may call.
    pub tools: &'a [ToolSpec],
    /// Whether the model may call [`tools`](Self::tools) on this request.
    pub tool_choice: ToolChoice<'a>,
    /// Constrain the answer to a JSON schema.
    pub structured_output: Option<&'a StructuredOutput>,
    /// Extended-reasoning budget in tokens. Providers map it to their own
    /// knob, or ignore it if they have none.
    pub thinking_budget: Option<NonZeroU32>,
    /// A cap on this call's output tokens, below the provider's own: the
    /// provider sends the smaller of the two. A response that reaches it
    /// ends with [`IncompleteKind::Truncated`].
    pub max_tokens: Option<NonZeroU32>,
}

impl<'a> GenerateRequest<'a> {
    /// A request with no tools and no options.
    pub const fn new(messages: &'a [Message]) -> Self {
        Self {
            messages,
            tools: &[],
            tool_choice: ToolChoice::Auto,
            structured_output: None,
            thinking_budget: None,
            max_tokens: None,
        }
    }

    /// Caps this call's output tokens below the provider's setting.
    #[must_use]
    pub const fn with_max_tokens(mut self, tokens: NonZeroU32) -> Self {
        self.max_tokens = Some(tokens);
        self
    }

    /// Sets the callable tools.
    #[must_use]
    pub const fn with_tools(mut self, tools: &'a [ToolSpec]) -> Self {
        self.tools = tools;
        self
    }

    /// Sets whether the model may call the tools.
    #[must_use]
    pub const fn with_tool_choice(mut self, choice: ToolChoice<'a>) -> Self {
        self.tool_choice = choice;
        self
    }

    /// Requests a schema-constrained answer.
    #[must_use]
    pub const fn with_structured_output(mut self, so: &'a StructuredOutput) -> Self {
        self.structured_output = Some(so);
        self
    }

    /// Sets the reasoning budget.
    #[must_use]
    pub const fn with_thinking_budget(mut self, tokens: NonZeroU32) -> Self {
        self.thinking_budget = Some(tokens);
        self
    }
}

/// A tool as the model sees it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolSpec {
    /// Name the model calls it by.
    pub name: String,
    /// What it does and when to use it.
    pub description: String,
    /// JSON Schema of the arguments object, kept as raw JSON so providers
    /// that send it unchanged do not re-serialize it on every call.
    pub parameters: Box<RawValue>,
}

impl ToolSpec {
    /// A tool spec.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Box<RawValue>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// A request for a JSON-schema-constrained answer. Each provider maps it to
/// its closest native mechanism; the dialect each accepts differs, so stick
/// to `type`/`properties`/`required`/`items`/`enum` for portability.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StructuredOutput {
    /// Short schema identifier. Some providers require one.
    pub name: String,
    /// What the schema is for.
    pub description: Option<String>,
    /// The JSON Schema object.
    pub schema: Box<RawValue>,
    /// Reject undeclared fields where the provider makes that optional.
    pub strict: bool,
}

impl StructuredOutput {
    /// A non-strict request for `schema`.
    pub fn new(name: impl Into<String>, schema: Box<RawValue>) -> Self {
        Self {
            name: name.into(),
            description: None,
            schema,
            strict: false,
        }
    }

    /// Adds a description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Sets strict mode.
    #[must_use]
    pub const fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }
}

/// One item of a provider's response stream.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Delta {
    /// A chunk of answer text.
    Text(String),
    /// Reasoning or provider narration; not part of the answer.
    Thought(String),
    /// A complete tool call.
    ToolCall(ToolCall),
    /// Token usage, added to any reported earlier in the stream.
    Usage(TokenUsage),
    /// State the provider needs back with this reply; see
    /// [`Message::provider_state`]. At most one per response, before the
    /// usage.
    ProviderState(ProviderState),
}

/// A response folded from its [`Delta`]s.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct LlmResult {
    /// Concatenated answer text.
    pub content: String,
    /// Tool calls, in the order they completed.
    pub tool_calls: Vec<ToolCall>,
    /// Summed usage.
    pub usage: TokenUsage,
    /// State to store on the assistant message; see
    /// [`Message::provider_state`].
    pub provider_state: Option<ProviderState>,
}

impl LlmResult {
    /// Folds in a delta the caller keeps (to forward as an event, say).
    pub fn apply(&mut self, delta: &Delta) {
        match delta {
            Delta::Text(t) => self.content.push_str(t),
            Delta::Thought(_) => {}
            Delta::ToolCall(c) => self.tool_calls.push(c.clone()),
            Delta::Usage(u) => self.usage += *u,
            Delta::ProviderState(state) => self.provider_state = Some(state.clone()),
        }
    }

    /// The assistant message that records this reply in history.
    pub fn into_message(self) -> Message {
        Message::assistant_tool_calls(self.content, self.tool_calls)
            .with_provider_state(self.provider_state)
    }
}

impl LlmResult {
    /// Drains a response stream.
    ///
    /// # Errors
    ///
    /// Returns the stream's terminal error. Output streamed before it is
    /// dropped; consume the stream directly to keep a partial response.
    pub async fn collect(
        mut stream: BoxStream<'_, Result<Delta, LlmError>>,
    ) -> Result<Self, LlmError> {
        let mut result = Self::default();
        while let Some(item) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            result.extend([item?]);
        }
        Ok(result)
    }
}

impl Extend<Delta> for LlmResult {
    fn extend<I: IntoIterator<Item = Delta>>(&mut self, deltas: I) {
        for delta in deltas {
            match delta {
                Delta::ToolCall(c) => self.tool_calls.push(c),
                Delta::ProviderState(state) => self.provider_state = Some(state),
                other => self.apply(&other),
            }
        }
    }
}

/// What a provider adapter can put on the wire. Describes the adapter, not
/// every model behind it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LlmCapabilities {
    /// Image [`ContentPart`](crate::ContentPart)s are rendered.
    pub image_input: bool,
    /// [`StructuredOutput`] is enforced natively.
    pub structured_output: bool,
}

impl LlmCapabilities {
    /// Supports nothing optional.
    pub const NONE: Self = Self {
        image_input: false,
        structured_output: false,
    };

    /// Sets image input support.
    #[must_use]
    pub const fn with_image_input(mut self, yes: bool) -> Self {
        self.image_input = yes;
        self
    }

    /// Sets structured output support.
    #[must_use]
    pub const fn with_structured_output(mut self, yes: bool) -> Self {
        self.structured_output = yes;
        self
    }

    /// Only what both support.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            image_input: self.image_input && other.image_input,
            structured_output: self.structured_output && other.structured_output,
        }
    }
}

/// Why a provider stopped before the model finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IncompleteKind {
    /// An output-length cap cut the response.
    Truncated,
    /// The model's context window filled up mid-response. A larger output
    /// cap cannot help: shorten the conversation (a history window,
    /// compaction) and send it again.
    ContextWindow,
    /// A content policy stopped it. Deterministic for a given prompt.
    Blocked,
    /// Neither: a malformed tool call, or a stop the provider does not
    /// classify.
    Other,
}

/// A provider call failed. `provider` names the adapter (`anthropic`,
/// `openai`, …) and prefixes the message.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LlmError {
    /// The provider rejected the credentials or configuration. Retrying
    /// cannot help: fix the key, project or model access.
    #[error("{provider}: authentication or configuration failed: {message}")]
    Auth {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// Provider's explanation.
        message: String,
    },
    /// Generation stopped early; what streamed is a prefix, not an answer.
    #[error(
        "{provider}: generation stopped early ({reason}): the response is a partial prefix, not a complete answer"
    )]
    Incomplete {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// The provider's own stop reason, verbatim.
        reason: String,
        /// Provider-neutral classification to route on.
        kind: IncompleteKind,
        /// For [`IncompleteKind::Truncated`]: the output-token cap the
        /// adapter sent, when it sent one. Raise it to get a full answer.
        max_tokens: Option<u32>,
        /// The cut landed inside a tool call. The partial call was dropped,
        /// not yielded: the model wanted a tool it never finished naming
        /// the arguments for, so retry with a larger cap.
        partial_tool_call: bool,
    },
    /// A message part this provider cannot render. Failing beats silently
    /// dropping it: a model that never saw the image still answers.
    #[error("{provider}: message carries a media part this provider cannot render: {detail}")]
    UnrenderablePart {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// Which part and why.
        detail: String,
    },
    /// The conversation cannot be put on this provider's wire as given,
    /// such as stored tool-call arguments that are not a JSON object. The
    /// same input fails the same way every time.
    #[error("{provider}: request cannot be built: {detail}")]
    InvalidRequest {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// What is wrong and where.
        detail: String,
    },
    /// The provider answered with an HTTP error status.
    #[error("{provider}: HTTP {status}: {message}")]
    Status {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// HTTP status code.
        status: u16,
        /// Response body or error message.
        message: Box<str>,
        /// The API's own error type, to route on without reading
        /// `message`: `overloaded_error`, `rate_limit_error`,
        /// `invalid_request_error` (Anthropic, `OpenAI`), `INVALID_ARGUMENT`
        /// (Gemini). `None` when the body did not say.
        kind: Option<Box<str>>,
        /// The API's code within that type, when it sends one:
        /// `context_length_exceeded`, `model_not_found` (`OpenAI`).
        code: Option<Box<str>>,
        /// The provider's ID for the request, from its response headers:
        /// what its support asks for.
        request_id: Option<Box<str>>,
        /// Server's `Retry-After`, when sent.
        retry_after: Option<Duration>,
    },
    /// The provider answered in a way this adapter cannot read: an event
    /// of a known type that does not decode, or one past the adapter's
    /// size limit (or, for the test fake, a script run out). Not
    /// transient: the same request meets the same answer.
    #[error("{provider}: response breaks the protocol")]
    Protocol {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// What could not be read.
        source: Box<dyn StdError + Send + Sync>,
    },
    /// The request did not complete: connection, TLS, decoding, and so on.
    #[error("{provider}: request did not complete")]
    Transport {
        /// Adapter name.
        provider: Cow<'static, str>,
        /// Underlying error.
        source: Box<dyn StdError + Send + Sync>,
    },
}

impl LlmError {
    /// Whether sending the same request again may succeed: a transport
    /// failure, or an HTTP status that signals a passing condition (408,
    /// 409, 429, and 5xx, which includes Anthropic's 529 "overloaded").
    /// A 429 whose type or code says the account is out of credit is not
    /// one: it clears when someone pays, not when a caller waits.
    ///
    /// Everything else fails the same way on every attempt: credentials, a
    /// malformed request, an unrenderable part, a content-policy stop. A
    /// truncation is not transient either; the same cap cuts the same
    /// answer, so the fix is a larger cap, not a retry.
    pub fn is_transient(&self) -> bool {
        match self {
            Self::Status {
                status, kind, code, ..
            } => {
                let spent = |s: &Option<Box<str>>| s.as_deref().is_some_and(is_out_of_credit);
                is_transient_status(*status) && !spent(kind) && !spent(code)
            }
            Self::Transport { .. } => true,
            Self::Auth { .. }
            | Self::Incomplete { .. }
            | Self::UnrenderablePart { .. }
            | Self::InvalidRequest { .. }
            | Self::Protocol { .. } => false,
        }
    }

    /// How long the server asked the caller to wait before retrying.
    pub const fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Status { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// The adapter that failed.
    pub fn provider(&self) -> &str {
        match self {
            Self::Auth { provider, .. }
            | Self::Incomplete { provider, .. }
            | Self::UnrenderablePart { provider, .. }
            | Self::InvalidRequest { provider, .. }
            | Self::Status { provider, .. }
            | Self::Protocol { provider, .. }
            | Self::Transport { provider, .. } => provider,
        }
    }
}

/// HTTP statuses worth retrying unchanged: 408 Request Timeout, 409
/// Conflict, 429 Too Many Requests, and every 5xx.
pub const fn is_transient_status(status: u16) -> bool {
    matches!(status, 408 | 409 | 429) || status >= 500
}

/// `OpenAI`'s error types and codes for a spent balance or limit, which
/// come with a 429 like a rate limit does.
fn is_out_of_credit(code: &str) -> bool {
    matches!(
        code,
        "insufficient_quota"
            | "credit_balance_exhausted"
            | "project_spend_limit_exceeded"
            | "organization_spend_limit_exceeded"
    )
}

#[cfg(test)]
mod tests {
    use std::task::{Context, Poll};

    use super::*;

    /// Replays its script once; a second call streams nothing.
    struct Scripted(std::sync::Mutex<Vec<Result<Delta, LlmError>>>);

    impl Scripted {
        fn new(script: Vec<Result<Delta, LlmError>>) -> Self {
            Self(std::sync::Mutex::new(script))
        }
    }

    struct Drain(std::vec::IntoIter<Result<Delta, LlmError>>);

    impl Stream for Drain {
        type Item = Result<Delta, LlmError>;
        fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.0.next())
        }
    }

    impl LlmProvider for Scripted {
        fn stream<'a>(
            &'a self,
            _: &'a GenerateRequest<'a>,
        ) -> BoxStream<'a, Result<Delta, LlmError>> {
            let script = std::mem::take(&mut *self.0.lock().unwrap());
            Box::pin(Drain(script.into_iter()))
        }
    }

    #[test]
    fn collect_folds_deltas_in_order() {
        let provider: Arc<dyn LlmProvider> = Arc::new(Scripted::new(vec![
            Ok(Delta::Thought("thinking".into())),
            Ok(Delta::Text("Hel".into())),
            Ok(Delta::ToolCall(ToolCall::new("c1", "search", "{}"))),
            Ok(Delta::Text("lo".into())),
            Ok(Delta::Usage(TokenUsage::new(10, 2))),
            Ok(Delta::Usage(TokenUsage::new(0, 3))),
        ]));
        let msgs = [Message::user("hi")];
        let req = GenerateRequest::new(&msgs);
        let result = futures_executor::block_on(LlmResult::collect(provider.stream(&req))).unwrap();
        assert_eq!(result.content, "Hello");
        assert_eq!(result.tool_calls, [ToolCall::new("c1", "search", "{}")]);
        assert_eq!(result.usage, TokenUsage::new(10, 5));
        assert_eq!(provider.capabilities(), None);
    }

    #[test]
    fn collect_surfaces_the_terminal_error() {
        let provider = Scripted::new(vec![
            Ok(Delta::Text("partial".into())),
            Err(LlmError::Incomplete {
                provider: "fake".into(),
                reason: "max_tokens".into(),
                kind: IncompleteKind::Truncated,
                max_tokens: Some(1024),
                partial_tool_call: false,
            }),
        ]);
        let msgs = [Message::user("hi")];
        let req = GenerateRequest::new(&msgs);
        let err =
            futures_executor::block_on(LlmResult::collect(provider.stream(&req))).unwrap_err();
        assert_eq!(
            err.to_string(),
            "fake: generation stopped early (max_tokens): the response is a partial prefix, not a complete answer"
        );
    }

    /// E3 regression: the source is reachable through `source()` and is not
    /// repeated in the message.
    #[test]
    fn transport_error_does_not_repeat_its_source() {
        let err = LlmError::Transport {
            provider: "fake".into(),
            source: "connection reset".into(),
        };
        assert_eq!(err.to_string(), "fake: request did not complete");
        assert_eq!(
            StdError::source(&err).map(ToString::to_string).as_deref(),
            Some("connection reset")
        );
    }

    #[test]
    fn transient_errors_are_status_and_transport_only() {
        let status = |status| LlmError::Status {
            provider: "fake".into(),
            status,
            message: "".into(),
            kind: None,
            code: None,
            request_id: None,
            retry_after: Some(Duration::from_secs(2)),
        };
        for code in [408, 409, 429, 500, 503, 529] {
            assert!(status(code).is_transient(), "{code}");
        }
        for code in [400, 401, 404, 413, 422] {
            assert!(!status(code).is_transient(), "{code}");
        }
        assert_eq!(status(429).retry_after(), Some(Duration::from_secs(2)));
        let mut spent = status(429);
        if let LlmError::Status { code, .. } = &mut spent {
            *code = Some("insufficient_quota".into());
        }
        assert!(!spent.is_transient(), "waiting does not refill an account");
        let auth = LlmError::Auth {
            provider: "fake".into(),
            message: String::new(),
        };
        assert!(!auth.is_transient());
        assert_eq!(auth.retry_after(), None);
        assert_eq!(auth.provider(), "fake");
    }

    #[test]
    fn capabilities_intersect() {
        let full = LlmCapabilities::NONE
            .with_image_input(true)
            .with_structured_output(true);
        let text = LlmCapabilities::NONE.with_structured_output(true);
        assert_eq!(full.intersect(text), text);
    }

    /// P7: every `Result` a host or the loop passes around carries this
    /// enum, and clippy flags an `Err` of 128 bytes; callers wrap it once.
    #[test]
    fn error_size_is_budgeted() {
        assert!(size_of::<LlmError>() <= 112, "{}", size_of::<LlmError>());
    }
}
