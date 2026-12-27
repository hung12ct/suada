//! One streaming model call over HTTP, shared by provider crates: build the
//! request, send it with retries, decode its server-sent events, and fold
//! them into [`Delta`]s.
//!
//! An adapter describes where requests go ([`Endpoint`]) and how its events
//! read ([`Decode`]); [`Endpoint::stream`] is the rest.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::stream;
use reqwest::Response;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use suada_core::{BoxFuture, BoxStream, Delta, LlmError};

use crate::http::{self, RetryPolicy};
use crate::sse::{SseDecoder, SseEvent};

/// Output queued for the consumer.
pub type Queue = VecDeque<Result<Delta, LlmError>>;

/// Chunks read past the end of a response before giving the connection up.
/// A well-behaved server sends one: the end of the chunked body.
const DRAIN_CHUNKS: u8 = 4;

/// How long those reads may take in all. The answer is already delivered,
/// and a server that leaves the body open would otherwise hold its end back
/// until the read timeout.
const DRAIN_TIME: Duration = Duration::from_secs(1);

/// Folds one response's events into deltas.
///
/// Whatever ends the response (its last event, an error, the end of the
/// body) must leave [`is_finished`](Self::is_finished) true, and an error
/// is the last item queued.
pub trait Decode: Send {
    /// Applies one event, queueing what it produces.
    fn on_event(&mut self, event: SseEvent<'_>, out: &mut Queue);

    /// The body ended before the response did: either that is a clean end
    /// in this protocol, or an error is queued ([`cut_short`]).
    fn on_eof(&mut self, out: &mut Queue);

    /// Reading the response failed: queue `err`, after what was billed.
    fn on_error(&mut self, err: LlmError, out: &mut Queue);

    /// Whether the response ended.
    fn is_finished(&self) -> bool;

    /// The call was refused with `err` before any response: the body to
    /// send in its place, if another could do. Asked after the retries, and
    /// again if that one is refused too, so it must give up in the end.
    fn on_refused(&mut self, err: &LlmError) -> Option<Vec<u8>> {
        let _ = err;
        None
    }
}

/// Credentials that expire, such as an OAuth access token: asked for the
/// `authorization` header before every call, so a source caches the value
/// and refreshes it as it nears expiry.
pub trait Credentials: Send + Sync {
    /// The `authorization` header value for the next request (`Bearer …`),
    /// marked sensitive.
    ///
    /// # Errors
    ///
    /// [`LlmError::Auth`] when no credentials can be had, a transient
    /// error when the token service did not answer.
    fn authorization(&self) -> BoxFuture<'_, Result<HeaderValue, LlmError>>;
}

/// Where an adapter's calls go.
#[non_exhaustive]
pub struct Endpoint {
    /// The adapter name errors carry.
    pub provider: Cow<'static, str>,
    /// The URL calls are posted to.
    pub url: String,
    /// Headers sent on every call, credentials included.
    pub headers: HeaderMap,
    /// The HTTP client.
    pub client: reqwest::Client,
    /// When a call that fails before its response starts is sent again.
    pub retry: RetryPolicy,
    /// Asked for the `authorization` header of each call, for credentials
    /// that expire; `None` when `headers` hold them.
    pub credentials: Option<Arc<dyn Credentials>>,
}

impl fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: a header may hold a secret not marked sensitive.
        f.debug_struct("Endpoint")
            .field("provider", &self.provider)
            .field("url", &self.url)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("retry", &self.retry)
            .field("credentials", &self.credentials.is_some())
            .finish_non_exhaustive()
    }
}

impl Endpoint {
    /// An endpoint.
    pub const fn new(
        provider: Cow<'static, str>,
        url: String,
        headers: HeaderMap,
        client: reqwest::Client,
        retry: RetryPolicy,
    ) -> Self {
        Self {
            provider,
            url,
            headers,
            client,
            retry,
            credentials: None,
        }
    }

    /// Asks `credentials` for the `authorization` header of every call.
    #[must_use]
    pub fn with_credentials(mut self, credentials: Arc<dyn Credentials>) -> Self {
        self.credentials = Some(credentials);
        self
    }

    /// The headers of the next call: [`headers`](Self::headers), with a
    /// fresh `authorization` when [`credentials`](Self::credentials) give
    /// one.
    ///
    /// # Errors
    ///
    /// What [`Credentials::authorization`] returns.
    pub async fn headers_now(&self) -> Result<Cow<'_, HeaderMap>, LlmError> {
        let Some(credentials) = &self.credentials else {
            return Ok(Cow::Borrowed(&self.headers));
        };
        let mut headers = self.headers.clone();
        headers.insert(AUTHORIZATION, credentials.authorization().await?);
        Ok(Cow::Owned(headers))
    }

    /// Posts `body`, with retries, and returns the successful response.
    /// Credentials are asked once, for every attempt of the call.
    ///
    /// # Errors
    ///
    /// Whatever [`http::send`] or [`Credentials::authorization`] ends with.
    pub async fn post(&self, body: Bytes) -> Result<Response, LlmError> {
        let headers = self.headers_now().await?;
        http::send(self.provider.clone(), &self.retry, || {
            self.client
                .post(&self.url)
                .headers(headers.as_ref().clone())
                .body(body.clone())
        })
        .await
    }

    /// Streams one call. When first polled, `prepare` builds the request
    /// body and the decoder for its response; an error there is the
    /// stream's only item. Otherwise `narration` is yielded as a
    /// [`Delta::Thought`] before the request goes out, so a consumer has
    /// something to show while the model is silent.
    ///
    /// Dropping the stream cancels the call. After the response ends the
    /// rest of its body is read, so the connection can be reused.
    pub fn stream<'a, D, F>(
        &'a self,
        narration: &'a str,
        prepare: F,
    ) -> BoxStream<'a, Result<Delta, LlmError>>
    where
        D: Decode + 'a,
        F: FnOnce() -> Result<(Vec<u8>, D), LlmError> + Send + 'a,
    {
        let call = Call {
            endpoint: self,
            narration,
            phase: Phase::Start(prepare),
            queue: Queue::new(),
        };
        Box::pin(stream::unfold(call, |mut call| async move {
            let item = call.next().await?;
            Some((item, call))
        }))
    }
}

/// One call's progress.
struct Call<'a, D, F> {
    endpoint: &'a Endpoint,
    narration: &'a str,
    phase: Phase<D, F>,
    queue: Queue,
}

enum Phase<D, F> {
    Start(F),
    Connect(Bytes, D),
    /// Boxed: far larger than the other phases, and taken on every chunk.
    Streaming(Box<Streaming<D>>),
    /// After the response ended: reads the rest of the body.
    Draining(Response),
    Done,
}

struct Streaming<D> {
    response: Response,
    sse: SseDecoder,
    decode: D,
}

impl<D, F> Call<'_, D, F>
where
    D: Decode,
    F: FnOnce() -> Result<(Vec<u8>, D), LlmError>,
{
    async fn next(&mut self) -> Option<Result<Delta, LlmError>> {
        loop {
            if let Some(item) = self.queue.pop_front() {
                return Some(item);
            }
            self.phase = match std::mem::replace(&mut self.phase, Phase::Done) {
                Phase::Start(prepare) => self.start(prepare),
                Phase::Connect(body, decode) => self.connect(body, decode).await,
                Phase::Streaming(state) => self.read(state).await,
                Phase::Draining(response) => {
                    drain(response).await;
                    Phase::Done
                }
                Phase::Done => return None,
            };
        }
    }

    fn start(&mut self, prepare: F) -> Phase<D, F> {
        match prepare() {
            Ok((body, decode)) => {
                let narration = Delta::Thought(self.narration.to_owned());
                self.queue.push_back(Ok(narration));
                Phase::Connect(body.into(), decode)
            }
            Err(err) => self.fail(err),
        }
    }

    async fn connect(&mut self, body: Bytes, mut decode: D) -> Phase<D, F> {
        match self.endpoint.post(body).await {
            Ok(response) => Phase::Streaming(Box::new(Streaming {
                response,
                sse: SseDecoder::new(),
                decode,
            })),
            Err(err) => match decode.on_refused(&err) {
                Some(body) => Phase::Connect(body.into(), decode),
                None => self.fail(err),
            },
        }
    }

    fn fail(&mut self, err: LlmError) -> Phase<D, F> {
        self.queue.push_back(Err(err));
        Phase::Done
    }

    /// Decodes buffered events, reading one more chunk when none is ready.
    async fn read(&mut self, mut state: Box<Streaming<D>>) -> Phase<D, F> {
        let Streaming {
            response,
            sse,
            decode,
        } = &mut *state;
        while let Some(event) = sse.next_event() {
            decode.on_event(event, &mut self.queue);
            if decode.is_finished() {
                // The answer is complete and queued; the rest of the body
                // is read only after the consumer has taken it.
                return Phase::Draining(state.response);
            }
            if !self.queue.is_empty() {
                return Phase::Streaming(state);
            }
        }
        let provider = &self.endpoint.provider;
        match response.chunk().await {
            Ok(Some(chunk)) => match sse.push(&chunk) {
                Ok(()) => return Phase::Streaming(state),
                Err(too_large) => {
                    let err = undecodable(provider.clone(), too_large);
                    decode.on_error(err, &mut self.queue);
                }
            },
            Ok(None) => decode.on_eof(&mut self.queue),
            Err(err) => {
                let err = http::transport(provider.clone(), err);
                decode.on_error(err, &mut self.queue);
            }
        }
        Phase::Done
    }
}

/// Reads what follows the response's end, up to the end of the body, so the
/// connection can be reused. An error, or a server that keeps sending or
/// goes quiet, just ends the call.
async fn drain(mut response: Response) {
    let rest = async {
        for _ in 0..DRAIN_CHUNKS {
            if !matches!(response.chunk().await, Ok(Some(_))) {
                break;
            }
        }
    };
    let _ = tokio::time::timeout(DRAIN_TIME, rest).await;
}

/// The client adapters use when none is given: 30 s to connect, and 600 s
/// between chunks. Redirects are not followed: no model API needs them, and
/// the prompt and a key in a custom header (`api-key`) would go along to
/// whatever host they name. The second timeout is not a limit on the whole stream (a long
/// answer is fine, a silent connection is not), and matches the official
/// Anthropic and `OpenAI` SDKs: shorter risks cutting a long silent phase
/// on a live connection.
///
/// # Errors
///
/// When the TLS backend cannot start.
pub fn default_client() -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(600))
        .build()
}

/// A response that ended before it was complete: usually a dropped
/// connection, so transient.
pub fn cut_short(provider: impl Into<Cow<'static, str>>, detail: &'static str) -> LlmError {
    LlmError::Transport {
        provider: provider.into(),
        source: detail.into(),
    }
}

/// A response that cannot be read: a protocol break, so nothing past it can
/// be trusted, and a retry meets the same.
pub fn undecodable(
    provider: impl Into<Cow<'static, str>>,
    source: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> LlmError {
    LlmError::Protocol {
        provider: provider.into(),
        source: source.into(),
    }
}
