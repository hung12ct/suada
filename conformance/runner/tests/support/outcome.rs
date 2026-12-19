//! What a provider call streamed, and the inputs fixture cases share.

#![expect(unreachable_pub, reason = "included by test crates as a module")]

use futures_util::StreamExt as _;
use serde_json::Value;
use serde_json::value::RawValue;
use suada_core::{BoxStream, Delta, LlmError, ProviderState, TokenUsage, ToolSpec};

/// What one call streamed.
#[derive(Debug, Default)]
pub struct Outcome {
    pub thoughts: Vec<String>,
    pub text: String,
    pub calls: Vec<(String, String, Value)>,
    pub usage: TokenUsage,
    pub state: Option<ProviderState>,
    pub error: Option<LlmError>,
}

/// The case's tools, sorted by name as Go's registry hands them over.
pub fn tools(case: &Value) -> Vec<ToolSpec> {
    let mut tools: Vec<ToolSpec> = case["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            let schema = RawValue::from_string(t["schema"].to_string()).unwrap();
            ToolSpec::new(
                t["name"].as_str().unwrap(),
                t["description"].as_str().unwrap(),
                schema,
            )
        })
        .collect();
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    tools
}

/// Drains a response, checking that an error is its last item.
pub async fn collect(mut stream: BoxStream<'_, Result<Delta, LlmError>>) -> Outcome {
    let mut out = Outcome::default();
    while let Some(item) = stream.next().await {
        match item {
            Ok(Delta::Thought(t)) => out.thoughts.push(t),
            Ok(Delta::Text(t)) => out.text.push_str(&t),
            Ok(Delta::ToolCall(c)) => out.calls.push((
                c.id,
                c.name,
                serde_json::from_str(&c.arguments).unwrap_or(Value::String(c.arguments)),
            )),
            Ok(Delta::Usage(u)) => out.usage += u,
            Ok(Delta::ProviderState(state)) => {
                assert!(out.state.replace(state).is_none(), "one state per reply");
            }
            Ok(other) => panic!("unexpected delta {other:?}"),
            Err(e) => {
                out.error = Some(e);
                assert!(
                    stream.next().await.is_none(),
                    "an error must end the stream"
                );
                break;
            }
        }
    }
    out
}
