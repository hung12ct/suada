//! Google Gemini for suada, over the Gemini API or Vertex AI.
//!
//! [`Gemini`] implements [`LlmProvider`]: streaming text and thought
//! summaries, tool calls with their thought signatures, images and other
//! media, native structured output, and thinking levels.
//! [`GeminiEmbedder`] turns text into vectors and [`GeminiTranscriber`]
//! audio into text, on the same connection settings.
//!
//! ```no_run
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! use suada_core::{GenerateRequest, LlmProvider, LlmResult, Message};
//! use suada_gemini::Gemini;
//!
//! let llm = Gemini::builder().build()?; // reads GEMINI_API_KEY
//! let msgs = [Message::user("Say hello")];
//! let answer = LlmResult::collect(llm.stream(&GenerateRequest::new(&msgs))).await?;
//! println!("{}", answer.content);
//! # Ok(()) }
//! ```
//!
//! Vertex AI takes credentials that expire, asked for before each call: an
//! implementation of [`Credentials`], or [`AdcCredentials`] with the `adc`
//! feature. With an API key instead, Vertex AI runs in express mode.

#[cfg(feature = "adc")]
mod adc;
mod config;
mod embed;
mod request;
mod response;
mod schema;
mod transcribe;

use std::fmt;

use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider, ModelTarget,
};
use suada_llm::call::Endpoint;

#[cfg(feature = "adc")]
pub use adc::AdcCredentials;
pub use config::{DEFAULT_MODEL, Error, GeminiBuilder, ThinkingLevel};
pub use embed::{DEFAULT_EMBEDDING_MODEL, GeminiEmbedder};
/// Header types for [`GeminiBuilder::header`].
pub use reqwest::header::{HeaderName, HeaderValue};
pub use suada_llm::call::Credentials;
pub use suada_llm::http::RetryPolicy;
pub use transcribe::GeminiTranscriber;

use crate::config::Settings;
use crate::response::Accumulator;

/// The name provider state carries, on either backend: one wire, one
/// signature format.
pub(crate) const PROVIDER: &str = "gemini";

/// Gemini, through the Gemini API or Vertex AI.
///
/// Every call streams. Before each response it yields one
/// [`Delta::Thought`] (`Analyzing with Gemini...`), as the Go reference
/// does, then thought summaries as more thoughts when thinking was asked
/// for, answer text, each tool call as it arrives, and the usage. A call
/// keeps its thought signature in
/// [`provider_meta`](suada_core::ToolCall::provider_meta), and a reply
/// without calls its text's signature in a [`Delta::ProviderState`]; both
/// go back with the conversation, as Gemini 3 and later require within a
/// tool loop. A response cut by the token cap, blocked, or stopped for
/// another reason ends in [`LlmError::Incomplete`] after the partial output.
///
/// Requests that fail before streaming are retried per the
/// [`RetryPolicy`]; see [`GeminiBuilder::retry`].
pub struct Gemini {
    endpoint: Endpoint,
    narration: String,
    settings: Settings,
}

impl Gemini {
    /// Starts configuring a provider on the Gemini API.
    pub fn builder() -> GeminiBuilder {
        GeminiBuilder::gemini()
    }

    /// Starts configuring a provider on Vertex AI.
    pub fn vertex() -> GeminiBuilder {
        GeminiBuilder::vertex()
    }

    /// The model requests name.
    pub fn model(&self) -> &str {
        &self.settings.model
    }
}

impl fmt::Debug for Gemini {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gemini")
            .field("endpoint", &self.endpoint)
            .field("model", &self.settings.model)
            .finish_non_exhaustive()
    }
}

impl LlmProvider for Gemini {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.endpoint.stream(&self.narration, move || {
            let provider = provider_name(&self.endpoint);
            let body = request::build(&self.settings, req)
                .map_err(|err| request::renamed(err, provider))?;
            let body = serde_json::to_vec(&body).map_err(|err| LlmError::InvalidRequest {
                provider: self.endpoint.provider.clone(),
                detail: format!("serializing the request: {err}"),
            })?;
            let max_tokens = self.settings.max_output_tokens_for(req);
            Ok((body, Accumulator::new(provider, max_tokens)))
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
        let provider = match provider_name(&self.endpoint) {
            "vertex" => "gcp.vertex_ai",
            _ => "gcp.gemini",
        };
        Some(ModelTarget::new(provider, &self.settings.model))
    }
}

/// The adapter name errors carry: `gemini` or `vertex`.
pub(crate) fn provider_name(endpoint: &Endpoint) -> &'static str {
    if endpoint.provider == "vertex" {
        "vertex"
    } else {
        PROVIDER
    }
}

/// Call IDs. Most Gemini models give a call none, and the loop keys results
/// by ID, so unnamed calls get the tool's name, numbered from the second
/// call of that tool in a response (`search`, `search#2`): what the Go
/// reference stores, so either reads the other's sessions.
pub(crate) mod ids {
    /// The ID of an unnamed call to `name`, after `prior` calls in the same
    /// response.
    pub(crate) fn synthesize(name: &str, prior: &[String]) -> String {
        let n = prior.iter().filter(|p| *p == name).count();
        if n == 0 {
            name.to_owned()
        } else {
            format!("{name}#{}", n + 1)
        }
    }

    /// `id` when the model gave it, which then goes back with the call and
    /// its result; `None` for one made up here.
    pub(crate) fn model_given<'a>(id: &'a str, name: &str) -> Option<&'a str> {
        let made_up = id.is_empty()
            || id == name
            || id
                .strip_prefix(name)
                .and_then(|rest| rest.strip_prefix('#'))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        (!made_up).then_some(id)
    }
}

#[cfg(test)]
mod tests {
    use suada_core::{GenerateRequest, LlmProvider as _, ModelTarget};

    use super::{Gemini, ids};

    #[test]
    fn traces_name_the_service_that_answers() {
        for (builder, provider) in [
            (Gemini::builder().api_key("k"), "gcp.gemini"),
            (Gemini::vertex().api_key("k"), "gcp.vertex_ai"),
        ] {
            let llm = builder.model("gemini-3.8-flash").build().unwrap();
            assert_eq!(
                llm.target(&GenerateRequest::new(&[])),
                Some(ModelTarget::new(provider, "gemini-3.8-flash"))
            );
        }
    }

    #[test]
    fn provider_is_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Gemini>();
        check::<crate::GeminiEmbedder>();
        check::<crate::GeminiTranscriber>();
    }

    #[test]
    fn made_up_ids_stay_home() {
        assert_eq!(ids::model_given("search", "search"), None);
        assert_eq!(ids::model_given("search#12", "search"), None);
        assert_eq!(ids::model_given("search#", "search"), Some("search#"));
        assert_eq!(ids::model_given("fc-1", "search"), Some("fc-1"));
        assert_eq!(ids::model_given("", "search"), None);
        let prior = ["a".to_owned(), "b".to_owned(), "a".to_owned()];
        assert_eq!(ids::synthesize("a", &prior), "a#3");
        assert_eq!(ids::synthesize("c", &prior), "c");
    }
}
