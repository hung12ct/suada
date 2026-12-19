//! Response pieces both APIs share.

use std::borrow::Cow;
use std::ops::Deref;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use suada_core::{Delta, ToolCall};
use suada_llm::call::Queue;

/// A string borrowed from the event unless it has escapes. A newtype:
/// serde borrows a `Cow<str>` field, but never one inside an `Option`.
#[derive(Debug, Deserialize)]
#[serde(transparent)]
pub(crate) struct Str<'a>(#[serde(borrow)] pub(crate) Cow<'a, str>);

impl Deref for Str<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

/// The text of an optional string, `""` when missing.
pub(crate) fn text<'a>(s: Option<&'a Str<'_>>) -> &'a str {
    s.map_or("", |s| s)
}

/// The cached part of a prompt.
#[derive(Debug, Default, Clone, Copy, Deserialize)]
pub(crate) struct CacheDetails {
    pub(crate) cached_tokens: Option<u64>,
    pub(crate) cache_write_tokens: Option<u64>,
}

impl CacheDetails {
    pub(crate) fn split(details: Option<Self>) -> (u64, u64) {
        let details = details.unwrap_or_default();
        (
            details.cached_tokens.unwrap_or(0),
            details.cache_write_tokens.unwrap_or(0),
        )
    }
}

/// What a router charged, in dollars; `OpenAI` itself sends none of it.
#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct Charge {
    #[serde(default, deserialize_with = "lenient")]
    cost: Option<f64>,
    /// The call was billed to the user's own provider account, and `cost`
    /// is only the router's fee.
    #[serde(default, deserialize_with = "lenient")]
    is_byok: Option<bool>,
    #[serde(default, deserialize_with = "lenient")]
    cost_details: Option<CostDetails>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct CostDetails {
    #[serde(default, deserialize_with = "lenient")]
    upstream_inference_cost: Option<f64>,
}

impl Charge {
    pub(crate) fn usd(self) -> f64 {
        let own = self.cost_details.filter(|_| self.is_byok == Some(true));
        let upstream = own.and_then(|d| d.upstream_inference_cost);
        self.cost.unwrap_or(0.0) + upstream.unwrap_or(0.0)
    }
}

/// Reads a `T`, and any other shape as missing: endpoints put their own
/// things in fields `OpenAI` does not define.
fn lenient<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    let value = serde_json::Value::deserialize(d)?;
    Ok(serde_json::from_value(value).ok())
}

/// A tool call from what the model wrote, with `{}` for no arguments.
pub(crate) fn tool_call(id: String, name: String, arguments: String) -> ToolCall {
    let arguments = if arguments.trim().is_empty() {
        "{}".to_owned()
    } else {
        arguments
    };
    ToolCall::new(id, name, arguments)
}

/// Whether `text` is one complete JSON value.
pub(crate) fn is_json(text: &str) -> bool {
    serde_json::from_str::<&RawValue>(text).is_ok()
}

/// Queues `text` when there is any.
pub(crate) fn push_text(out: &mut Queue, text: Option<Str<'_>>, delta: fn(String) -> Delta) {
    if let Some(text) = text.filter(|t| !t.is_empty()) {
        out.push_back(Ok(delta(text.0.into_owned())));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::Value;
    use suada_core::{LlmError, TokenUsage};
    use suada_llm::call::Decode;
    use suada_llm::sse::SseEvent;

    use super::*;

    /// What a decoder made of a transcript.
    #[derive(Debug, Default)]
    pub(crate) struct Got {
        pub(crate) thoughts: String,
        pub(crate) text: String,
        pub(crate) calls: Vec<(String, String, String)>,
        pub(crate) state: Option<Value>,
        pub(crate) usage: TokenUsage,
        pub(crate) error: Option<LlmError>,
    }

    /// Feeds `events` to `decode`, then the end of the body if the response
    /// had not ended by then.
    pub(crate) fn replay(mut decode: impl Decode, events: &[&str]) -> Got {
        let mut queue = Queue::new();
        for data in events {
            assert!(!decode.is_finished(), "an event after the end: {data}");
            decode.on_event(SseEvent { event: "", data }, &mut queue);
        }
        if !decode.is_finished() {
            decode.on_eof(&mut queue);
        }
        let mut got = Got::default();
        for item in queue {
            assert!(got.error.is_none(), "an error is the last item");
            match item {
                Ok(Delta::Thought(t)) => got.thoughts.push_str(&t),
                Ok(Delta::Text(t)) => got.text.push_str(&t),
                Ok(Delta::ToolCall(c)) => got.calls.push((c.id, c.name, c.arguments)),
                Ok(Delta::Usage(u)) => got.usage += u,
                Ok(Delta::ProviderState(s)) => {
                    got.state = Some(serde_json::from_slice(&s.data).unwrap());
                }
                Ok(other) => panic!("{other:?}"),
                Err(err) => got.error = Some(err),
            }
        }
        got
    }
}
