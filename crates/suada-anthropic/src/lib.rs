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

mod binding;
mod config;
mod request;
mod response;
mod schema;
mod state;

use std::fmt;

use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider, ModelTarget,
};
use suada_llm::call::{Decode, Endpoint, Queue};
use suada_llm::sse::SseEvent;

pub use config::{
    AnthropicBuilder, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, Effort, Error, ThinkingDisplay,
};
/// Header types for [`AnthropicBuilder::header`].
pub use reqwest::header::{HeaderName, HeaderValue};
pub use suada_llm::http::RetryPolicy;

use crate::binding::{Fingerprint, is_refusal};
use crate::config::Settings;
use crate::request::Replay;
use crate::response::Accumulator;

/// The adapter name errors and provider state carry.
pub(crate) const PROVIDER: &str = "anthropic";

/// Claude, through the Anthropic Messages API.
///
/// Every call streams. Before each response it yields one
/// [`Delta::Thought`] naming the model, then thinking text as more
/// thoughts, answer text, tool calls as each finishes, the usage, and, when
/// the model thought, a [`Delta::ProviderState`] with the signed thinking
/// blocks. Store that on the assistant message
/// ([`LlmResult::into_message`](suada_core::LlmResult::into_message) does)
/// and the next request sends the thinking back in place, as current models
/// expect within a tool loop. Models from Claude Opus 5.5, Sonnet 5.5,
/// Haiku 5.5 and Fable 5.1 on refuse thinking whose conversation changed
/// since, so when anything before it did (the system prompt, a tool, a
/// trimmed message) the turn goes back without it. If the API refuses some
/// all the same (an image URL now serves other bytes, another service
/// signed it), the call is sent once more without any, and the thinking up
/// to there stays out of later calls. Send changing images as bytes to
/// spare each change the detour.
///
/// A response cut by `max_tokens`, refused, or stopped for another reason
/// ends in [`LlmError::Incomplete`] after the partial output.
///
/// Claude Opus 5.5, Sonnet 5.5 and later refuse a forced tool call
/// ([`ToolChoice::Required`](suada_core::ToolChoice::Required) and
/// [`ToolChoice::Tool`](suada_core::ToolChoice::Tool)); ask for the call in
/// the prompt, or use structured output, there.
///
/// Requests that fail before streaming are retried per the
/// [`RetryPolicy`]; see [`AnthropicBuilder::retry`].
pub struct Anthropic {
    endpoint: Endpoint,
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
        f.debug_struct("Anthropic")
            .field("endpoint", &self.endpoint)
            .field("model", &self.settings.model)
            .field("max_tokens", &self.settings.max_tokens)
            .finish_non_exhaustive()
    }
}

impl LlmProvider for Anthropic {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.endpoint.stream(&self.narration, move || {
            let replay = Replay::first(&self.settings);
            let (body, prefix) = encode(&self.settings, req, replay)?;
            let response = Accumulator::new(self.settings.max_tokens_for(req), prefix);
            let call = Answer {
                settings: &self.settings,
                req,
                replay,
                response,
            };
            Ok((body, call))
        })
    }

    fn capabilities(&self) -> Option<LlmCapabilities> {
        Some(
            LlmCapabilities::NONE
                .with_image_input(true)
                .with_structured_output(true),
        )
    }

    fn target<'a>(&'a self, _: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        Some(ModelTarget::new(PROVIDER, &self.settings.model))
    }
}

/// The JSON body `req` sends, and its fingerprint.
fn encode(
    settings: &Settings,
    req: &GenerateRequest<'_>,
    replay: Replay,
) -> Result<(Vec<u8>, Fingerprint), LlmError> {
    let (body, prefix) = request::build(settings, req, replay)?;
    let body = serde_json::to_vec(&body).map_err(|err| LlmError::InvalidRequest {
        provider: PROVIDER.into(),
        detail: format!("serializing the request: {err}"),
    })?;
    Ok((body, prefix))
}

/// One call's response, and the request to send again without thinking if
/// the API refuses what was sent back.
struct Answer<'a> {
    settings: &'a Settings,
    req: &'a GenerateRequest<'a>,
    replay: Replay,
    response: Accumulator,
}

impl Decode for Answer<'_> {
    fn on_event(&mut self, event: SseEvent<'_>, out: &mut Queue) {
        self.response.on_event(event, out);
    }

    fn on_eof(&mut self, out: &mut Queue) {
        self.response.on_eof(out);
    }

    fn on_error(&mut self, err: LlmError, out: &mut Queue) {
        self.response.on_error(err, out);
    }

    fn is_finished(&self) -> bool {
        self.response.is_finished()
    }

    fn on_refused(&mut self, err: &LlmError) -> Option<Vec<u8>> {
        if self.replay == Replay::Never || !is_refusal(err) {
            return None;
        }
        self.replay = Replay::Never;
        let (body, prefix) = encode(self.settings, self.req, self.replay).ok()?;
        self.response = Accumulator::restarted(self.settings.max_tokens_for(self.req), prefix);
        Some(body)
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
