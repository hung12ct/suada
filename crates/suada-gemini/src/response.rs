//! Folds `streamGenerateContent` chunks into [`Delta`]s, and reads a
//! whole `generateContent` response.

use std::borrow::Cow;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use serde_json::value::RawValue;
use suada_core::{Delta, IncompleteKind, LlmError, ProviderState, TokenUsage, ToolCall};
use suada_llm::call::{Decode, Queue, cut_short, undecodable};
use suada_llm::http::status_error;
use suada_llm::sse::SseEvent;

use crate::{PROVIDER, ids};

/// One response, or one chunk of a streamed one.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Chunk<'a> {
    /// The first candidate, the only one asked for; any others are
    /// skipped unread rather than kept in a list.
    #[serde(default, borrow, rename = "candidates", deserialize_with = "first")]
    pub(crate) candidate: Option<Candidate<'a>>,
    #[serde(default)]
    usage_metadata: Option<WireUsage>,
    #[serde(default)]
    prompt_feedback: Option<PromptFeedback>,
    /// An error reported inside the stream.
    #[serde(default, borrow)]
    error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Candidate<'a> {
    #[serde(default, borrow)]
    pub(crate) content: Option<WireContent<'a>>,
    #[serde(default)]
    pub(crate) finish_reason: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct WireContent<'a> {
    #[serde(default, borrow)]
    pub(crate) parts: Vec<WirePart<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WirePart<'a> {
    #[serde(default, borrow)]
    pub(crate) text: Option<Cow<'a, str>>,
    /// A summary of the model's thinking, not part of the answer.
    #[serde(default)]
    pub(crate) thought: bool,
    #[serde(default, borrow)]
    thought_signature: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    function_call: Option<WireCall<'a>>,
}

#[derive(Deserialize)]
struct WireCall<'a> {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default, borrow)]
    args: Option<&'a RawValue>,
}

/// The first element of a list, the rest skipped.
fn first<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct First<T>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for First<T> {
        type Value = Option<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a list")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Option<T>, A::Error> {
            let first = seq.next_element()?;
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(first)
        }

        fn visit_unit<E>(self) -> Result<Option<T>, E> {
            Ok(None)
        }
    }

    d.deserialize_any(First(std::marker::PhantomData))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptFeedback {
    #[serde(default)]
    block_reason: Option<String>,
}

/// Usage as the API reports it, the whole response so far in each chunk.
#[derive(Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "camelCase")]
#[expect(clippy::struct_field_names, reason = "the API's field names")]
pub(crate) struct WireUsage {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
    #[serde(default)]
    cached_content_token_count: u64,
    #[serde(default)]
    tool_use_prompt_token_count: u64,
}

impl WireUsage {
    /// Thinking is billed as output, and a tool's prompt as input: the Go
    /// reference reports neither, so it under-counts a thinking model.
    /// `promptTokenCount` already includes the cached tokens.
    fn to_usage(self) -> TokenUsage {
        let prompt = self.prompt_token_count + self.tool_use_prompt_token_count;
        let completion = self.candidates_token_count + self.thoughts_token_count;
        TokenUsage::new(prompt, completion).with_cache(self.cached_content_token_count, 0)
    }
}

/// The state of one streamed response.
pub(crate) struct Accumulator {
    provider: &'static str,
    max_tokens: Option<u32>,
    usage: Option<WireUsage>,
    finish_reason: Option<String>,
    blocked: Option<String>,
    /// Names of the calls so far, to number unnamed calls.
    calls: Vec<String>,
    /// The signature of the reply's text, when it has no calls.
    signature: Option<Vec<u8>>,
    finished: bool,
}

impl Decode for Accumulator {
    fn is_finished(&self) -> bool {
        self.finished
    }

    fn on_event(&mut self, ev: SseEvent<'_>, out: &mut Queue) {
        if self.finished {
            return;
        }
        let chunk = match serde_json::from_str::<Chunk<'_>>(ev.data) {
            Ok(chunk) => chunk,
            Err(err) => return self.fail(out, undecodable(self.provider, err)),
        };
        if let Some(error) = chunk.error {
            let status = status_of(error);
            let err = status_error(self.provider, status, None, ev.data.as_bytes());
            return self.fail(out, err);
        }
        if let Some(usage) = chunk.usage_metadata {
            self.usage = Some(usage);
        }
        if let Some(reason) = chunk.prompt_feedback.and_then(|f| f.block_reason) {
            self.blocked = Some(reason);
        }
        // Only the first candidate is asked for.
        let Some(candidate) = chunk.candidate else {
            return;
        };
        // Read before the content: a stop by a filter carries its reason on
        // a candidate with no content.
        if let Some(reason) = candidate.finish_reason.filter(|r| !r.is_empty()) {
            self.finish_reason = Some(reason);
        }
        for part in candidate.content.into_iter().flat_map(|c| c.parts) {
            if let Err(err) = self.part(part, out) {
                return self.fail(out, err);
            }
        }
    }

    /// The body ended: the response is whole when a finish reason, or a
    /// blocked prompt, was reported.
    fn on_eof(&mut self, out: &mut Queue) {
        if self.finished {
            return;
        }
        if self.finish_reason.is_none() && self.blocked.is_none() {
            return self.fail(
                out,
                cut_short(self.provider, "stream ended before a finish reason"),
            );
        }
        self.finish(out);
    }

    fn on_error(&mut self, err: LlmError, out: &mut Queue) {
        self.fail(out, err);
    }
}

impl Accumulator {
    pub(crate) const fn new(provider: &'static str, max_tokens: Option<u32>) -> Self {
        Self {
            provider,
            max_tokens,
            usage: None,
            finish_reason: None,
            blocked: None,
            calls: Vec::new(),
            signature: None,
            finished: false,
        }
    }

    fn part(&mut self, part: WirePart<'_>, out: &mut Queue) -> Result<(), LlmError> {
        let signature = match part.thought_signature.as_deref() {
            Some(sig) => Some(
                STANDARD
                    .decode(sig)
                    .map_err(|e| undecodable(self.provider, e))?,
            ),
            None => None,
        };
        if let Some(call) = part.function_call {
            let id = call
                .id
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| ids::synthesize(&call.name, &self.calls));
            let args = call.args.map_or("{}", RawValue::get);
            let mut tool_call = ToolCall::new(id, &call.name, args);
            if let Some(signature) = signature {
                tool_call = tool_call.with_provider_meta(signature);
            }
            self.calls.push(call.name);
            out.push_back(Ok(Delta::ToolCall(tool_call)));
            return Ok(());
        }
        if let Some(signature) = signature {
            self.signature = Some(signature);
        }
        match part.text {
            Some(text) if text.is_empty() => {}
            Some(text) if part.thought => out.push_back(Ok(Delta::Thought(text.into_owned()))),
            Some(text) => out.push_back(Ok(Delta::Text(text.into_owned()))),
            None => {}
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Queue) {
        self.finished = true;
        if self.calls.is_empty()
            && let Some(signature) = self.signature.take()
        {
            out.push_back(Ok(Delta::ProviderState(ProviderState::new(
                PROVIDER, signature,
            ))));
        }
        out.push_back(Ok(Delta::Usage(self.usage.unwrap_or_default().to_usage())));
        let incomplete = match (self.blocked.take(), self.finish_reason.take()) {
            // The prompt itself was refused: nothing was generated.
            (Some(reason), _) => Some((reason, IncompleteKind::Blocked)),
            (None, Some(reason)) => incomplete_kind(&reason).map(|kind| (reason, kind)),
            (None, None) => None,
        };
        if let Some((reason, kind)) = incomplete {
            out.push_back(Err(LlmError::Incomplete {
                provider: self.provider.into(),
                reason,
                kind,
                max_tokens: if kind == IncompleteKind::Truncated {
                    self.max_tokens
                } else {
                    None
                },
                // Calls arrive whole, so a cut never splits one.
                partial_tool_call: false,
            }));
        }
    }

    /// Ends the response with `err`, after the usage billed so far.
    fn fail(&mut self, out: &mut Queue, err: LlmError) {
        self.finished = true;
        if let Some(usage) = self.usage {
            out.push_back(Ok(Delta::Usage(usage.to_usage())));
        }
        out.push_back(Err(err));
    }
}

/// The HTTP status an in-stream error names (`code`), or 500.
fn status_of(error: &RawValue) -> u16 {
    #[derive(Deserialize)]
    struct Code {
        #[serde(default)]
        code: Option<u16>,
    }
    serde_json::from_str::<Code>(error.get())
        .ok()
        .and_then(|c| c.code)
        .unwrap_or(500)
}

/// Maps a finish reason onto the neutral classification; `None` is a
/// complete response. A length cut may pass with a larger cap; the content
/// policies will not; the rest (a malformed call, `OTHER`) say nothing
/// about a retry.
pub(crate) fn incomplete_kind(reason: &str) -> Option<IncompleteKind> {
    match reason {
        "STOP" | "FINISH_REASON_UNSPECIFIED" => None,
        "MAX_TOKENS" => Some(IncompleteKind::Truncated),
        "SAFETY"
        | "RECITATION"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "LANGUAGE"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION" => Some(IncompleteKind::Blocked),
        _ => Some(IncompleteKind::Other),
    }
}

/// The prompt-refusal reason of a whole response.
pub(crate) fn blocked<'a>(chunk: &'a Chunk<'_>) -> Option<&'a str> {
    chunk.prompt_feedback.as_ref()?.block_reason.as_deref()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(frames: &[&str], eof: bool) -> Vec<Result<Delta, LlmError>> {
        let mut acc = Accumulator::new(PROVIDER, Some(64));
        let mut out = Queue::new();
        for data in frames {
            acc.on_event(SseEvent { event: "", data }, &mut out);
        }
        if eof {
            acc.on_eof(&mut out);
        }
        out.into_iter().collect()
    }

    #[test]
    fn unnamed_calls_are_numbered_by_name_and_signatures_kept() {
        let got = run(
            &[r#"{"candidates":[{"content":{"parts":[
                {"functionCall":{"name":"s","args":{"q":1}},"thoughtSignature":"c2ln"},
                {"functionCall":{"name":"s"}},{"functionCall":{"id":"x","name":"t","args":{}}},
                {"functionCall":{"name":"s"}}]},"finishReason":"STOP"}]}"#],
            true,
        );
        let calls: Vec<_> = got
            .iter()
            .filter_map(|d| match d {
                Ok(Delta::ToolCall(c)) => {
                    Some((c.id.as_str(), c.arguments.as_str(), c.provider_meta.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            calls,
            [
                ("s", r#"{"q":1}"#, Some(bytes::Bytes::from_static(b"sig"))),
                ("s#2", "{}", None),
                ("x", "{}", None),
                ("s#3", "{}", None),
            ]
        );
        assert!(!got.iter().any(|d| matches!(d, Ok(Delta::ProviderState(_)))));
    }

    #[test]
    fn thoughts_text_and_a_text_signature_come_through() {
        let got = run(
            &[
                r#"{"candidates":[{"content":{"parts":[{"text":"hmm","thought":true}]}}]}"#,
                r#"{"candidates":[{"content":{"parts":[{"text":"Hi"},{"text":"","thoughtSignature":"c2ln"}]},"finishReason":"STOP"}],
                   "usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":1,"thoughtsTokenCount":5,"cachedContentTokenCount":4}}"#,
            ],
            true,
        );
        assert!(matches!(&got[0], Ok(Delta::Thought(t)) if t == "hmm"));
        assert!(matches!(&got[1], Ok(Delta::Text(t)) if t == "Hi"));
        assert!(matches!(&got[2], Ok(Delta::ProviderState(s)) if &*s.data == b"sig"));
        let Ok(Delta::Usage(usage)) = &got[3] else {
            panic!("{got:?}")
        };
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cache_read_tokens
            ),
            (9, 6, 4)
        );
        assert_eq!(got.len(), 4);
    }

    #[test]
    fn a_stream_without_a_finish_reason_is_cut_short() {
        let got = run(
            &[r#"{"candidates":[{"content":{"parts":[{"text":"par"}]}}]}"#],
            true,
        );
        assert!(
            matches!(got.last(), Some(Err(LlmError::Transport { .. }))),
            "{got:?}"
        );
    }

    #[test]
    fn a_blocked_prompt_is_an_incomplete_blocked_answer() {
        let got = run(
            &[
                r#"{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"},"usageMetadata":{"promptTokenCount":3}}"#,
            ],
            true,
        );
        assert!(
            matches!(got.last(), Some(Err(LlmError::Incomplete { kind: IncompleteKind::Blocked, reason, .. })) if reason == "PROHIBITED_CONTENT"),
            "{got:?}"
        );
    }

    #[test]
    fn a_length_cut_names_the_cap_and_an_in_stream_error_its_status() {
        let cut = run(&[r#"{"candidates":[{"finishReason":"MAX_TOKENS"}]}"#], true);
        assert!(matches!(
            cut.last(),
            Some(Err(LlmError::Incomplete {
                kind: IncompleteKind::Truncated,
                max_tokens: Some(64),
                ..
            }))
        ));
        let err = run(
            &[r#"{"error":{"code":503,"message":"overloaded","status":"UNAVAILABLE"}}"#],
            true,
        );
        assert!(
            matches!(err.last(), Some(Err(LlmError::Status { status: 503, .. }))),
            "{err:?}"
        );
        assert_eq!(err.len(), 1);
    }
}
