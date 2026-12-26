//! `OpenAI` for suada, and every endpoint that speaks its protocol.
//!
//! [`OpenAi`] implements [`LlmProvider`] over two APIs ([`Api`]):
//!
//! - **Responses**, the default for `OpenAI` itself and Azure: the larger
//!   GPT-6 models take tools only there. Calls are stateless (`store: false`);
//!   the model's encrypted reasoning is kept with the reply and sent back,
//!   so it carries over a tool loop.
//! - **Chat Completions**, the default for [compatible
//!   endpoints](OpenAi::compat): Ollama, vLLM, Groq, `OpenRouter`,
//!   `DeepSeek` and the rest.
//!
//! ```no_run
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! use suada_core::{GenerateRequest, LlmProvider, LlmResult, Message};
//! use suada_openai::OpenAi;
//!
//! let llm = OpenAi::builder().build()?; // reads OPENAI_API_KEY
//! let msgs = [Message::user("Say hello")];
//! let req = GenerateRequest::new(&msgs);
//! let answer = LlmResult::collect(llm.stream(&req)).await?;
//! println!("{}", answer.content);
//! # Ok(()) }
//! ```
//!
//! [`OpenAiEmbedder`] turns text into vectors through the same endpoints,
//! and [`OpenAiTranscriber`] audio into text.

mod chat;
mod config;
mod convert;
mod embed;
mod error;
mod responses;
mod schema;
mod state;
mod transcribe;
mod wire;

use std::fmt;

use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider, ModelTarget,
};
use suada_llm::call::Endpoint;

pub use config::{
    Api, DEFAULT_MODEL, Error, JsonMode, MaxTokensField, OpenAiBuilder, ReasoningEffort,
    ReasoningSummary,
};
pub use embed::{DEFAULT_EMBEDDING_MODEL, OpenAiEmbedder};
/// Header types for [`OpenAiBuilder::header`].
pub use reqwest::header::{HeaderName, HeaderValue};
pub use suada_llm::http::RetryPolicy;
pub use transcribe::{DEFAULT_TRANSCRIPTION_MODEL, OpenAiTranscriber};

use crate::config::Settings;

/// An `OpenAI` model, or one behind a compatible endpoint.
///
/// Every call streams. Before each response it yields one
/// [`Delta::Thought`] saying the model is at work, then reasoning text
/// (where the endpoint sends any) as more thoughts, answer text, tool calls
/// as each completes, a [`Delta::ProviderState`] when the model reasoned,
/// and the usage. Store the state on the assistant message
/// ([`LlmResult::into_message`](suada_core::LlmResult::into_message) does)
/// and the next request sends the reasoning back in place. A response cut
/// by a token cap, filtered, or refused ends in [`LlmError::Incomplete`]
/// after the partial output.
///
/// Requests that fail before streaming are retried per the
/// [`RetryPolicy`]; see [`OpenAiBuilder::retry`].
pub struct OpenAi {
    endpoint: Endpoint,
    narration: String,
    settings: Settings,
}

impl OpenAi {
    /// Starts configuring a provider for `OpenAI`, or for Azure `OpenAI`
    /// through its v1 base URL (see [`OpenAiBuilder::base_url`]).
    pub fn builder() -> OpenAiBuilder {
        OpenAiBuilder::openai()
    }

    /// Starts configuring a provider for a compatible endpoint at
    /// `base_url` (`http://localhost:11434/v1`, say). `name` is what errors
    /// call it, and what ties a reply's stored reasoning to the endpoint
    /// that wrote it. A [model](OpenAiBuilder::model) must be set.
    ///
    /// Nothing is assumed about the endpoint: it declares no image input
    /// and no structured output until [`image_input`](OpenAiBuilder::image_input)
    /// and [`json_mode`](OpenAiBuilder::json_mode) say so. No environment
    /// variable is read, so an `OpenAI` key is never sent to someone else;
    /// without an [API key](OpenAiBuilder::api_key) none is sent at all,
    /// which local servers expect.
    ///
    /// ```
    /// use suada_openai::{JsonMode, OpenAi};
    ///
    /// let llm = OpenAi::compat("ollama", "http://localhost:11434/v1")
    ///     .model("llama3.3")
    ///     .json_mode(JsonMode::Schema)
    ///     .build()?;
    /// assert_eq!(llm.name(), "ollama");
    /// # Ok::<_, suada_openai::Error>(())
    /// ```
    pub fn compat(name: impl Into<String>, base_url: impl Into<String>) -> OpenAiBuilder {
        OpenAiBuilder::compat(name.into(), base_url.into())
    }

    /// The name errors and stored reasoning carry.
    pub fn name(&self) -> &str {
        &self.settings.provider
    }

    /// The model requests name.
    pub fn model(&self) -> &str {
        &self.settings.model
    }
}

impl fmt::Debug for OpenAi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAi")
            .field("endpoint", &self.endpoint)
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

impl LlmProvider for OpenAi {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        let settings = &self.settings;
        match settings.api {
            Api::ChatCompletions => self.endpoint.stream(&self.narration, move || {
                let body = encode(settings, &chat::request::build(settings, req)?)?;
                Ok((body, chat::response::Accumulator::new(settings, req)))
            }),
            Api::Responses => self.endpoint.stream(&self.narration, move || {
                let body = encode(settings, &responses::request::build(settings, req)?)?;
                Ok((body, responses::response::Accumulator::new(settings, req)))
            }),
        }
    }

    fn capabilities(&self) -> Option<LlmCapabilities> {
        Some(
            LlmCapabilities::NONE
                .with_image_input(self.settings.image_input)
                .with_structured_output(self.settings.json_mode != JsonMode::Unsupported),
        )
    }

    fn target<'a>(&'a self, _: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        // An Azure resource is set up by its base URL alone, so the adapter
        // still calls itself `openai`.
        let provider = match self.settings.provider.as_ref() {
            "openai" if is_azure(&self.endpoint.url) => "azure.ai.openai",
            name => name,
        };
        Some(ModelTarget::new(provider, &self.settings.model))
    }
}

/// Whether `url` is on an Azure host, of the public or a national cloud.
fn is_azure(url: &str) -> bool {
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = after_scheme.split(['/', ':']).next().unwrap_or_default();
    [".azure.com", ".azure.us", ".azure.cn"]
        .iter()
        .any(|suffix| host.ends_with(suffix))
}

fn encode(settings: &Settings, body: &impl serde::Serialize) -> Result<Vec<u8>, LlmError> {
    serde_json::to_vec(body)
        .map_err(|err| settings.invalid_request(format!("serializing the request: {err}")))
}

#[cfg(test)]
mod tests {
    use suada_core::{GenerateRequest, LlmProvider as _, ModelTarget};

    use crate::OpenAi;

    #[test]
    fn traces_name_the_service_that_answers() {
        for (builder, provider) in [
            (OpenAi::builder(), "openai"),
            (
                OpenAi::builder().base_url("https://acme.openai.azure.com/openai/v1"),
                "azure.ai.openai",
            ),
            (
                OpenAi::builder().base_url("https://acme.openai.azure.us/openai/v1"),
                "azure.ai.openai",
            ),
            (
                OpenAi::compat("groq", "https://api.groq.com/openai/v1"),
                "groq",
            ),
        ] {
            let llm = builder.api_key("k").model("m").build().unwrap();
            assert_eq!(
                llm.target(&GenerateRequest::new(&[])),
                Some(ModelTarget::new(provider, "m"))
            );
        }
    }

    #[test]
    fn providers_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::OpenAi>();
        check::<crate::OpenAiEmbedder>();
    }
}
