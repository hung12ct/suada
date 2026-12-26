//! One-shot structured output, outside the loop: [`generate_json`] for raw
//! JSON against a schema, [`generate_typed`] for a Rust type, its schema
//! derived and its reply decoded (and asked again when it does not
//! decode).

use std::num::NonZeroU32;

use futures_util::StreamExt as _;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use suada_core::{Delta, GenerateRequest, LlmProvider, Message, StructuredOutput, TokenUsage};
use suada_tools::ToolSchema;
use tracing::{Instrument as _, Span};

use crate::error::AgentError;
use crate::spans::{Failure, ModelCall};

/// A JSON reply from [`generate_json`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct JsonReply {
    /// The JSON text, as the model wrote it.
    pub text: String,
    /// What the call used.
    pub usage: TokenUsage,
}

/// Asks `llm` for one answer constrained to `output`'s schema and returns
/// the JSON text: no tools, no loop, no session. The request's other
/// fields (thinking budget, output cap) go out as set; any tools it lists
/// are offered as usual, but a reply that calls one has no text and
/// fails.
///
/// Providers enforce the schema natively where they can (Anthropic,
/// `OpenAI`'s strict mode); the text is returned as written, unvalidated.
/// Use [`generate_typed`] to decode it.
///
/// # Errors
///
/// [`AgentError::Llm`] when the call fails, [`AgentError::EmptyReply`]
/// when the reply has no text.
///
/// ```
/// # futures_executor::block_on(async {
/// use suada_agent::generate_json;
/// use suada_core::{GenerateRequest, Message, StructuredOutput};
/// use suada_llm::fake::{ScriptedProvider, Turn};
///
/// let llm = ScriptedProvider::new([Turn::text(r#"{"city":"Hanoi"}"#)]);
/// let schema = serde_json::value::to_raw_value(&serde_json::json!({
///     "type": "object",
///     "properties": { "city": { "type": "string" } },
/// }))?;
/// let output = StructuredOutput::new("place", schema);
/// let messages = [Message::user("Where is Hoan Kiem lake?")];
/// let reply = generate_json(&llm, GenerateRequest::new(&messages), &output).await?;
/// assert_eq!(reply.text, r#"{"city":"Hanoi"}"#);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// # }).unwrap();
/// ```
pub async fn generate_json(
    llm: &dyn LlmProvider,
    request: GenerateRequest<'_>,
    output: &StructuredOutput,
) -> Result<JsonReply, AgentError> {
    let (text, usage) = json_call(llm, request, output, 0, Ok).await;
    text.map(|text| JsonReply { text, usage })
}

/// One structured call in its span, its reply read with `read`, and what
/// it billed even when it failed; `attempt` is the span's. The reply is
/// read before the span ends, so one that does not decode is an error
/// there too.
async fn json_call<T>(
    llm: &dyn LlmProvider,
    request: GenerateRequest<'_>,
    output: &StructuredOutput,
    attempt: u32,
    read: fn(String) -> Result<T, AgentError>,
) -> (Result<T, AgentError>, TokenUsage) {
    let request = request.with_structured_output(output);
    let call = ModelCall {
        attempt,
        ..ModelCall::default()
    };
    let span = call.open(&Span::current(), llm, &request);
    let (text, usage) = ask(llm, &request).instrument(span.clone()).await;
    let result = text.and_then(read);
    let error = result.as_ref().err().map(|e| || Failure::of_run(e));
    call.end(span, usage, error);
    (result, usage)
}

/// Decodes a reply, keeping its text when it does not decode.
fn decode<T: DeserializeOwned>(raw: String) -> Result<T, AgentError> {
    serde_json::from_str(&raw).map_err(|source| AgentError::Decode { raw, source })
}

/// The reply's text, or why there is none, and the call's usage either way.
async fn ask(
    llm: &dyn LlmProvider,
    request: &GenerateRequest<'_>,
) -> (Result<String, AgentError>, TokenUsage) {
    let mut stream = llm.stream(request);
    let mut text = String::new();
    let mut usage = TokenUsage::default();
    let mut tool_calls = 0;
    let mut failure = None;
    while let Some(item) = stream.next().await {
        match item {
            Ok(Delta::Text(t)) => text.push_str(&t),
            Ok(Delta::Usage(u)) => usage += u,
            Ok(Delta::ToolCall(_)) => tool_calls += 1,
            Ok(_) => {}
            Err(err) => {
                failure = Some(err);
                break;
            }
        }
    }
    let result = match failure {
        Some(err) => Err(AgentError::Llm(err)),
        None if text.is_empty() => Err(AgentError::EmptyReply { tool_calls }),
        None => Ok(text),
    };
    (result, usage)
}

/// What [`generate_typed`] sends besides the conversation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TypedRequest<'a> {
    /// The conversation: usually a system message and the task.
    pub messages: &'a [Message],
    /// The schema's name; the type's name by default. `OpenAI` shows it
    /// in errors and allows `[A-Za-z0-9_-]`, at most 64 characters.
    pub name: Option<String>,
    /// What the schema is for.
    pub description: Option<String>,
    /// Ask providers to reject undeclared fields. Default on.
    pub strict: bool,
    /// Times to ask again after a reply that does not decode, telling the
    /// model what was wrong. Default 1.
    pub retries: u32,
    /// The reasoning budget; see [`GenerateRequest::thinking_budget`].
    pub thinking_budget: Option<NonZeroU32>,
    /// A cap on each reply's tokens; see [`GenerateRequest::max_tokens`].
    pub max_tokens: Option<NonZeroU32>,
}

impl<'a> TypedRequest<'a> {
    /// A strict request over `messages`, retried once.
    pub const fn new(messages: &'a [Message]) -> Self {
        Self {
            messages,
            name: None,
            description: None,
            strict: true,
            retries: 1,
            thinking_budget: None,
            max_tokens: None,
        }
    }

    /// Names the schema.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Describes the schema.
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

    /// Sets how many times a reply that does not decode is asked again.
    #[must_use]
    pub const fn with_retries(mut self, retries: u32) -> Self {
        self.retries = retries;
        self
    }

    /// Sets the reasoning budget.
    #[must_use]
    pub const fn with_thinking_budget(mut self, tokens: NonZeroU32) -> Self {
        self.thinking_budget = Some(tokens);
        self
    }

    /// Caps each reply's tokens.
    #[must_use]
    pub const fn with_max_tokens(mut self, tokens: NonZeroU32) -> Self {
        self.max_tokens = Some(tokens);
        self
    }
}

/// A decoded reply from [`generate_typed`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Typed<T> {
    /// The decoded value.
    pub value: T,
    /// What every attempt used, together.
    pub usage: TokenUsage,
    /// The attempts it took, from 1.
    pub attempts: u32,
}

/// Asks `llm` for a `T`: derives `T`'s JSON schema, asks for an answer
/// constrained to it ([`generate_json`]), and decodes the reply. A reply
/// that is empty or does not decode is answered with what was wrong and
/// asked again, up to [`TypedRequest::retries`] times; schema
/// enforcement differs by provider, so a model may still send a field
/// the type rejects.
///
/// A model writes the fields in the order the schema lists them, which here
/// is alphabetical whatever order `T` declares them in. To have reasoning
/// written before the answer, enable `serde_json`'s `preserve_order` feature
/// in your program, or pass [`generate_json`] a schema in that order.
///
/// # Errors
///
/// [`AgentError::OutputSchema`] when `T` has no usable schema (not a struct, or
/// recursive; see [`ToolSchema::for_type`]), [`AgentError::Llm`] when a
/// call fails, and after the last retry [`AgentError::EmptyReply`] or
/// [`AgentError::Decode`].
///
/// ```
/// # futures_executor::block_on(async {
/// use serde::Deserialize;
/// use suada_agent::{TypedRequest, generate_typed};
/// use suada_core::Message;
/// use suada_llm::fake::{ScriptedProvider, Turn};
///
/// #[derive(Deserialize, schemars::JsonSchema)]
/// struct Place {
///     city: String,
/// }
///
/// let llm = ScriptedProvider::new([Turn::text(r#"{"city":"Hanoi"}"#)]);
/// let messages = [Message::user("Where is Hoan Kiem lake?")];
/// let place = generate_typed::<Place>(&llm, TypedRequest::new(&messages)).await?;
/// assert_eq!(place.value.city, "Hanoi");
/// # Ok::<(), suada_agent::AgentError>(())
/// # }).unwrap();
/// ```
pub async fn generate_typed<T>(
    llm: &dyn LlmProvider,
    request: TypedRequest<'_>,
) -> Result<Typed<T>, AgentError>
where
    T: DeserializeOwned + JsonSchema,
{
    let schema = ToolSchema::for_type::<T>().map_err(AgentError::OutputSchema)?;
    let name = request.name.clone().unwrap_or_else(schema_name::<T>);
    let mut output =
        StructuredOutput::new(name, schema.as_raw().to_owned()).with_strict(request.strict);
    output.description.clone_from(&request.description);

    // The conversation is copied only once a reply must be corrected.
    let mut corrected: Vec<Message> = Vec::new();
    let mut usage = TokenUsage::default();
    let mut attempt = 0;
    loop {
        attempt += 1;
        let messages = if corrected.is_empty() {
            request.messages
        } else {
            &corrected
        };
        let mut call = GenerateRequest::new(messages);
        call.thinking_budget = request.thinking_budget;
        call.max_tokens = request.max_tokens;
        let last = attempt > request.retries;
        let (result, spent) = json_call(llm, call, &output, attempt - 1, decode::<T>).await;
        usage += spent;
        let (reply, problem) = match result {
            Ok(value) => {
                return Ok(Typed {
                    value,
                    usage,
                    attempts: attempt,
                });
            }
            Err(AgentError::Decode { raw, source }) if !last => (Some(raw), source.to_string()),
            Err(AgentError::EmptyReply { .. }) if !last => (None, "the reply was empty".to_owned()),
            Err(err) => return Err(err),
        };
        if corrected.is_empty() {
            corrected.extend_from_slice(request.messages);
        }
        // An empty reply is not echoed: providers refuse an empty
        // assistant message.
        if let Some(reply) = reply {
            corrected.push(Message::assistant(reply));
        }
        corrected.push(Message::user(correction(&problem)));
    }
}

/// What the model reads after a reply that did not decode.
fn correction(problem: &str) -> String {
    format!(
        "Your reply could not be read as JSON matching the requested schema: {problem}. Reply again with only the JSON object, matching the schema exactly."
    )
}

/// `T`'s schema name (`#[schemars(rename)]` sets it), kept to the
/// characters and length `OpenAI` allows.
fn schema_name<T: JsonSchema>() -> String {
    let name: String = T::schema_name()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .take(64)
        .collect();
    if name.is_empty() {
        "output".to_owned()
    } else {
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(schemars::JsonSchema)]
    struct Plain;
    #[derive(schemars::JsonSchema)]
    struct Generic<T>(T);
    #[derive(schemars::JsonSchema)]
    #[schemars(rename = "my.answer")]
    struct Renamed;

    #[test]
    fn schema_names_come_from_the_schema_and_keep_allowed_characters() {
        assert_eq!(schema_name::<Plain>(), "Plain");
        assert!(schema_name::<Generic<Plain>>().starts_with("Generic"));
        assert_eq!(schema_name::<Renamed>(), "myanswer");
    }
}
