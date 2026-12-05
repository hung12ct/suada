//! Anthropic Claude for suada, over the Messages API.
//!
//! [`Anthropic`] implements [`LlmProvider`]: streaming text and thinking,
//! tool calls yielded as soon as each completes, images, prompt-cache
//! breakpoints ([`Message::cache_hint`](suada_core::Message::cache_hint)),
//! native structured output, and adaptive or budgeted thinking.
//!
//! ```no_run
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! use suada_anthropic::Anthropic;
//! use suada_core::{GenerateRequest, LlmProvider, LlmResult, Message};
//!
//! let llm = Anthropic::builder().build()?; // reads ANTHROPIC_API_KEY
//! let msgs = [Message::user("Say hello")];
//! let req = GenerateRequest::new(&msgs);
//! let answer = LlmResult::collect(llm.stream(&req)).await?;
//! println!("{}", answer.content);
//! # Ok(()) }
//! ```

mod config;
mod request;
mod response;
mod schema;
mod state;

use std::fmt;

use bytes::Bytes;
use futures_util::stream;
use reqwest::Response;
use reqwest::header::HeaderMap;
use suada_core::{BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider};
use suada_llm::http;
use suada_llm::sse::SseDecoder;

pub use config::{
    AnthropicBuilder, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, Effort, Error, ThinkingDisplay,
};
/// Header types for [`AnthropicBuilder::header`].
pub use reqwest::header::{HeaderName, HeaderValue};
pub use suada_llm::http::RetryPolicy;

use crate::config::Settings;
use crate::response::{Accumulator, Queue};

/// The adapter name errors and provider state carry.
pub(crate) const PROVIDER: &str = "anthropic";

/// Claude, through the Anthropic Messages API.
///
/// Every call streams. Before each response it yields one
/// [`Delta::Thought`] naming the model, as the Go reference does, then
/// thinking text as more thoughts, answer text, tool calls as each
/// finishes, the usage, and, when the model thought, a
/// [`Delta::ProviderState`] with the signed thinking blocks. Store that on
/// the assistant message ([`LlmResult::into_message`](suada_core::LlmResult::into_message)
/// does) and the next request sends the thinking back in place, as current
/// models expect within a tool loop. A response cut by `max_tokens`, refused, or
/// stopped for another reason ends in [`LlmError::Incomplete`] after the
/// partial output.
///
/// Requests that fail before streaming are retried per the
/// [`RetryPolicy`]; see [`AnthropicBuilder::retry`].
pub struct Anthropic {
    url: String,
    headers: HeaderMap,
    client: reqwest::Client,
    retry: RetryPolicy,
    narration: String,
    settings: Settings,
}

impl Anthropic {
    /// Starts configuring a provider.
    pub fn builder() -> AnthropicBuilder {
        AnthropicBuilder::default()
    }

    /// The model requests name.
    pub fn model(&self) -> &str {
        &self.settings.model
    }

    /// The per-call output-token cap.
    pub const fn max_tokens(&self) -> u32 {
        self.settings.max_tokens
    }
}

impl fmt::Debug for Anthropic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the headers hold the API key.
        f.debug_struct("Anthropic")
            .field("url", &self.url)
            .field("model", &self.settings.model)
            .field("max_tokens", &self.settings.max_tokens)
            .field("retry", &self.retry)
            .finish_non_exhaustive()
    }
}

impl LlmProvider for Anthropic {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        let run = Run {
            provider: self,
            req,
            phase: Phase::Start,
            queue: Queue::new(),
        };
        Box::pin(stream::unfold(run, |mut run| async move {
            let item = run.next().await?;
            Some((item, run))
        }))
    }

    fn capabilities(&self) -> Option<LlmCapabilities> {
        Some(
            LlmCapabilities::NONE
                .with_image_input(true)
                .with_structured_output(true),
        )
    }
}

/// One call's progress.
struct Run<'a> {
    provider: &'a Anthropic,
    req: &'a GenerateRequest<'a>,
    phase: Phase,
    queue: Queue,
}

enum Phase {
    Start,
    Connect(Bytes),
    /// Boxed: three times the size of the other phases, and taken once
    /// per call.
    Streaming(Box<Streaming>),
    /// After `message_stop`: reads the rest of the body, so the connection
    /// goes back to the pool instead of closing. At most
    /// [`DRAIN_CHUNKS`] more chunks; anything in them is ignored.
    Draining(Box<Streaming>, u8),
    Done,
}

/// Chunks read past `message_stop` before giving the connection up. A
/// well-behaved server sends one: the end of the chunked body.
const DRAIN_CHUNKS: u8 = 4;

struct Streaming {
    response: Response,
    decoder: SseDecoder,
    acc: Accumulator,
}

impl Run<'_> {
    async fn next(&mut self) -> Option<Result<Delta, LlmError>> {
        loop {
            if let Some(item) = self.queue.pop_front() {
                return Some(item);
            }
            self.phase = match std::mem::replace(&mut self.phase, Phase::Done) {
                Phase::Start => self.start(),
                Phase::Connect(body) => self.connect(body).await,
                Phase::Streaming(state) => self.read(state).await,
                Phase::Draining(state, left) => drain(state, left).await,
                Phase::Done => return None,
            };
        }
    }

    /// Builds the body; a conversation that cannot be sent fails before
    /// anything streams.
    fn start(&mut self) -> Phase {
        let body = request::build(&self.provider.settings, self.req)
            .and_then(|body| serde_json::to_vec(&body).map_err(|e| invalid(&e)));
        match body {
            Ok(body) => {
                self.queue
                    .push_back(Ok(Delta::Thought(self.provider.narration.clone())));
                Phase::Connect(Bytes::from(body))
            }
            Err(err) => {
                self.queue.push_back(Err(err));
                Phase::Done
            }
        }
    }

    async fn connect(&mut self, body: Bytes) -> Phase {
        let p = self.provider;
        let sent = http::send(PROVIDER, &p.retry, || {
            p.client
                .post(&p.url)
                .headers(p.headers.clone())
                .body(body.clone())
        })
        .await;
        match sent {
            Ok(response) => Phase::Streaming(Box::new(Streaming {
                response,
                decoder: SseDecoder::new(),
                acc: Accumulator::new(p.settings.max_tokens_for(self.req)),
            })),
            Err(err) => {
                self.queue.push_back(Err(err));
                Phase::Done
            }
        }
    }

    /// Decodes buffered events, reading one more chunk when none is ready.
    async fn read(&mut self, mut state: Box<Streaming>) -> Phase {
        let Streaming {
            response,
            decoder,
            acc,
        } = &mut *state;
        while let Some(event) = decoder.next_event() {
            acc.on_event(event, &mut self.queue);
            if acc.is_finished() {
                // The answer is complete and queued; the rest of the body
                // is read only after the consumer has taken it.
                return Phase::Draining(state, DRAIN_CHUNKS);
            }
            if !self.queue.is_empty() {
                return Phase::Streaming(state);
            }
        }
        match response.chunk().await {
            Ok(Some(chunk)) => match decoder.push(&chunk) {
                Ok(()) => Phase::Streaming(state),
                Err(too_large) => {
                    let err = LlmError::Protocol {
                        provider: PROVIDER,
                        source: Box::new(too_large),
                    };
                    acc.on_error(&mut self.queue, err);
                    Phase::Done
                }
            },
            Ok(None) => {
                acc.on_eof(&mut self.queue);
                Phase::Done
            }
            Err(err) => {
                acc.on_error(&mut self.queue, http::transport(PROVIDER, err));
                Phase::Done
            }
        }
    }
}

fn invalid(err: &serde_json::Error) -> LlmError {
    LlmError::InvalidRequest {
        provider: PROVIDER,
        detail: format!("serializing the request: {err}"),
    }
}

/// Reads what follows `message_stop`, up to the end of the body, so the
/// connection can be reused. An error or a server that keeps sending just
/// ends the call: the answer is already delivered.
async fn drain(mut state: Box<Streaming>, left: u8) -> Phase {
    let Some(left) = left.checked_sub(1) else {
        return Phase::Done;
    };
    match state.response.chunk().await {
        Ok(Some(_)) => Phase::Draining(state, left),
        _ => Phase::Done,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn provider_is_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Anthropic>();
    }
}
