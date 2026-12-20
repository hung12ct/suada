//! Speech to text through `generateContent`: Gemini has no transcription
//! endpoint, so a model is told to transcribe the clip verbatim.

use std::fmt::{self, Write as _};

use base64::display::Base64Display;
use base64::engine::general_purpose::STANDARD;
use serde::{Serialize, Serializer};
use suada_core::audio::{Clip, TranscribeError, TranscribeOptions, Transcriber, Transcript};
use suada_core::{BoxFuture, LlmError};
use suada_llm::call::{Endpoint, undecodable};
use suada_llm::http;

use crate::config::{ThinkingLevel, ThinkingStyle};
use crate::response::{self, Chunk};

/// The instruction every clip is sent with, as the Go reference words it.
const INSTRUCTION: &str = "You are a speech transcription engine.
Transcribe the supplied audio verbatim.
Output only the transcribed words. Do not add a preamble, commentary, translation, headings, quotation marks, or speaker labels that are not spoken aloud.
Preserve the original language; do not translate.
If the audio contains no intelligible speech, output nothing at all.";

/// Google's limit on a whole request is 20 MB, and the clip travels as
/// base64, a third larger. This leaves room for the instruction.
const MAX_BYTES: usize = (20_000_000 - 64 * 1024) / 4 * 3;

/// Turns audio into text with a Gemini model, on the Gemini API or Vertex
/// AI. The transcript has text and the language it was given; Gemini
/// reports neither timings nor a duration.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use suada_core::audio::{Clip, TranscribeOptions, Transcriber};
/// use suada_gemini::{DEFAULT_MODEL, Gemini};
///
/// let transcriber = Gemini::builder().build_transcriber(DEFAULT_MODEL)?;
/// let clip = Clip::new("audio/wav", std::fs::read("hello.wav")?);
/// let transcript = transcriber.transcribe(&clip, &TranscribeOptions::default()).await?;
/// println!("{}", transcript.text);
/// # Ok(()) }
/// ```
pub struct GeminiTranscriber {
    endpoint: Endpoint,
    style: ThinkingStyle,
}

impl GeminiTranscriber {
    pub(crate) const fn new(endpoint: Endpoint, style: ThinkingStyle) -> Self {
        Self { endpoint, style }
    }

    async fn run(
        &self,
        clip: &Clip,
        options: &TranscribeOptions,
    ) -> Result<Transcript, TranscribeError> {
        clip.validate()?;
        if clip.data.len() > MAX_BYTES {
            return Err(TranscribeError::TooLarge {
                bytes: clip.data.len(),
                limit: MAX_BYTES,
            });
        }
        let provider = || self.endpoint.provider.clone();
        let body = serde_json::to_vec(&body(clip, options, self.style)).map_err(|err| {
            LlmError::InvalidRequest {
                provider: provider(),
                detail: format!("serializing the request: {err}"),
            }
        })?;
        let response = self.endpoint.post(body.into()).await?;
        let body = response.bytes().await;
        let body = body.map_err(|err| http::transport(provider(), err))?;
        let chunk: Chunk<'_> =
            serde_json::from_slice(&body).map_err(|err| undecodable(provider(), err))?;
        let mut transcript = Transcript::new(text_of(&chunk, provider)?);
        transcript.language = options.language.clone().filter(|l| !l.is_empty());
        Ok(transcript)
    }
}

/// The text of a whole response, or why there is none.
fn text_of(
    chunk: &Chunk<'_>,
    provider: impl Fn() -> std::borrow::Cow<'static, str>,
) -> Result<String, LlmError> {
    let incomplete = |reason: &str, kind| LlmError::Incomplete {
        provider: provider(),
        reason: reason.to_owned(),
        kind,
        max_tokens: None,
        partial_tool_call: false,
    };
    if let Some(reason) = response::blocked(chunk) {
        return Err(incomplete(reason, suada_core::IncompleteKind::Blocked));
    }
    let Some(candidate) = chunk.candidate.as_ref() else {
        return Err(undecodable(provider(), "a response with no candidate"));
    };
    if let Some(reason) = candidate.finish_reason.as_deref()
        && let Some(kind) = response::incomplete_kind(reason)
    {
        return Err(incomplete(reason, kind));
    }
    let mut text = String::new();
    let parts = candidate.content.iter().flat_map(|c| &c.parts);
    for part in parts.filter(|p| !p.thought) {
        text.push_str(part.text.as_deref().unwrap_or_default());
    }
    Ok(text.trim().to_owned())
}

/// The instruction, with the caller's hints.
fn instruction(options: &TranscribeOptions) -> String {
    let mut text = String::from(INSTRUCTION);
    if let Some(language) = options.language.as_deref().filter(|l| !l.is_empty()) {
        let _ = write!(
            text,
            "\nThe audio is expected to be in this language (ISO 639-1): {language}"
        );
    }
    if let Some(prompt) = options.prompt.as_deref().filter(|p| !p.is_empty()) {
        let _ = write!(
            text,
            "\nExpect these terms, spelled exactly as given: {prompt}"
        );
    }
    text
}

/// The request: the clip alone in a user turn, the instruction as the
/// system instruction. Gemini 3 and later keep their default temperature
/// (Google warns that a lower one can make them loop, which in a transcript
/// repeats text) and think little; earlier models get no randomness, as in
/// Go. The media type goes without its parameters (`audio/webm`): Google
/// lists bare types.
fn body<'a>(
    clip: &'a Clip,
    options: &TranscribeOptions,
    style: ThinkingStyle,
) -> impl Serialize + 'a {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Body<'a> {
        contents: [Content<Audio<'a>>; 1],
        system_instruction: Content<Text>,
        generation_config: Config,
    }
    #[derive(Serialize)]
    struct Content<P> {
        role: &'static str,
        parts: [P; 1],
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Audio<'a> {
        inline_data: Blob<'a>,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Blob<'a> {
        mime_type: &'a str,
        #[serde(serialize_with = "base64")]
        data: &'a [u8],
    }
    #[derive(Serialize)]
    struct Text {
        text: String,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Config {
        #[serde(skip_serializing_if = "Option::is_none")]
        temperature: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        thinking_config: Option<Thinking>,
    }
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Thinking {
        thinking_level: ThinkingLevel,
    }
    let mime = clip.mime.split(';').next().unwrap_or_default().trim();
    Body {
        contents: [Content {
            role: "user",
            parts: [Audio {
                inline_data: Blob {
                    mime_type: mime,
                    data: &clip.data,
                },
            }],
        }],
        system_instruction: Content {
            role: "user",
            parts: [Text {
                text: instruction(options),
            }],
        },
        generation_config: match style {
            // Low is the least every Gemini 3 model takes.
            ThinkingStyle::Levels => Config {
                temperature: None,
                thinking_config: Some(Thinking {
                    thinking_level: ThinkingLevel::Low,
                }),
            },
            ThinkingStyle::Budget { .. } | ThinkingStyle::Off => Config {
                temperature: Some(0.0),
                thinking_config: None,
            },
        },
    }
}

fn base64<S: Serializer>(data: &&[u8], s: S) -> Result<S::Ok, S::Error> {
    s.collect_str(&Base64Display::new(data, &STANDARD))
}

impl fmt::Debug for GeminiTranscriber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiTranscriber")
            .field("endpoint", &self.endpoint)
            .field("style", &self.style)
            .finish()
    }
}

impl Transcriber for GeminiTranscriber {
    fn transcribe<'a>(
        &'a self,
        clip: &'a Clip,
        options: &'a TranscribeOptions,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
        Box::pin(self.run(clip, options))
    }
}

#[cfg(test)]
mod tests {
    use suada_core::IncompleteKind;

    use super::*;

    fn read(body: &str) -> Result<String, LlmError> {
        let chunk: Chunk<'_> = serde_json::from_str(body).unwrap();
        text_of(&chunk, || "gemini".into())
    }

    #[test]
    fn the_answer_is_the_trimmed_text_without_thoughts() {
        let got = read(
            r#"{"candidates":[{"content":{"parts":[{"text":"hm","thought":true},{"text":" xin "},{"text":"chào "}]},"finishReason":"STOP"}]}"#,
        );
        assert_eq!(got.unwrap(), "xin chào");
        assert_eq!(
            read(r#"{"candidates":[{"finishReason":"STOP"}]}"#).unwrap(),
            ""
        );
    }

    #[test]
    fn a_stop_or_a_refusal_is_no_transcript() {
        let cut = read(
            r#"{"candidates":[{"content":{"parts":[{"text":"x"}]},"finishReason":"MAX_TOKENS"}]}"#,
        );
        assert!(matches!(
            cut,
            Err(LlmError::Incomplete {
                kind: IncompleteKind::Truncated,
                ..
            })
        ));
        let blocked = read(r#"{"promptFeedback":{"blockReason":"SAFETY"}}"#);
        assert!(matches!(
            blocked,
            Err(LlmError::Incomplete {
                kind: IncompleteKind::Blocked,
                ..
            })
        ));
        assert!(matches!(read("{}"), Err(LlmError::Protocol { .. })));
    }

    #[test]
    fn hints_extend_the_instruction() {
        let plain = instruction(&TranscribeOptions::default());
        assert_eq!(plain, INSTRUCTION);
        let hinted = instruction(&TranscribeOptions {
            language: Some("vi".into()),
            prompt: Some("suada".into()),
        });
        assert!(
            hinted
                .ends_with("(ISO 639-1): vi\nExpect these terms, spelled exactly as given: suada")
        );
        let clip = Clip::new("audio/webm;codecs=opus", vec![1, 2, 3]);
        let options = TranscribeOptions::default();
        let of =
            |model| serde_json::to_value(body(&clip, &options, ThinkingStyle::of(model))).unwrap();
        let body = of("gemini-3.8-flash");
        assert_eq!(
            body["contents"][0]["parts"][0]["inlineData"],
            serde_json::json!({"mimeType": "audio/webm", "data": "AQID"})
        );
        assert_eq!(
            body["generationConfig"],
            serde_json::json!({"thinkingConfig": {"thinkingLevel": "LOW"}})
        );
        assert_eq!(
            of("gemini-2.5-flash")["generationConfig"],
            serde_json::json!({"temperature": 0.0})
        );
    }
}
