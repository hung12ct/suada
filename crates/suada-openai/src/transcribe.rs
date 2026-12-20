//! Speech to text over `POST {base}/audio/transcriptions`.

use std::fmt;
use std::time::Duration;

use reqwest::header::CONTENT_TYPE;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use suada_core::BoxFuture;
use suada_core::audio::{
    Clip, Segment, TranscribeError, TranscribeOptions, Transcriber, Transcript,
};
use suada_llm::call::{Endpoint, undecodable};
use suada_llm::http;

/// `OpenAI`'s transcription model. It returns text alone: for timed
/// [`segments`](Transcript::segments) use `whisper-1`, which `OpenAI` keeps
/// until 26 February 2027.
pub const DEFAULT_TRANSCRIPTION_MODEL: &str = "gpt-transcribe";

/// `OpenAI`'s limit for one file.
const MAX_BYTES: usize = 25 << 20;
/// Room in the request for everything but the clip and the prompt.
const FORM_ROOM: usize = 4 << 10;

/// Containers other backends decode that `OpenAI` does not list.
const REFUSED: [&str; 2] = ["aac", "amr"];

/// Turns audio into text through `OpenAI` or a compatible endpoint (a
/// Whisper server of your own, Groq).
///
/// What comes back depends on the model. A model whose name has `whisper`
/// in it is asked for timed segments, the language and the duration; any
/// other gives the text alone, as asking it for more fails the request.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use suada_core::audio::{Clip, TranscribeOptions, Transcriber};
/// use suada_openai::{DEFAULT_TRANSCRIPTION_MODEL, OpenAi};
///
/// let transcriber = OpenAi::builder().build_transcriber(DEFAULT_TRANSCRIPTION_MODEL)?;
/// let clip = Clip::new("audio/wav", std::fs::read("hello.wav")?);
/// let transcript = transcriber.transcribe(&clip, &TranscribeOptions::default()).await?;
/// println!("{}", transcript.text);
/// # Ok(()) }
/// ```
pub struct OpenAiTranscriber {
    endpoint: Endpoint,
    model: String,
    /// `OpenAI` itself, whose limits are known; a compatible endpoint
    /// checks its own.
    official: bool,
}

impl OpenAiTranscriber {
    pub(crate) const fn new(endpoint: Endpoint, model: String, official: bool) -> Self {
        Self {
            endpoint,
            model,
            official,
        }
    }

    /// The model requests name.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Whether the model gives timed segments (`verbose_json`). Asking a
    /// model that does not fails the whole request, so only a name with
    /// `whisper` in it qualifies: compatible servers name the same weights
    /// `Systran/faster-whisper-large-v3` or `whisper-large-v3-turbo`.
    fn timed(&self) -> bool {
        self.model.to_ascii_lowercase().contains("whisper")
    }

    /// Whether the model takes languages as a list (`languages[]`) rather
    /// than one (`language`); it refuses the other field.
    fn takes_languages(&self) -> bool {
        self.model.starts_with("gpt-transcribe")
    }

    /// Refuses what `OpenAI` would refuse after the upload.
    fn check(
        &self,
        clip: &Clip,
        ext: &str,
        options: &TranscribeOptions,
    ) -> Result<(), TranscribeError> {
        if !self.official {
            return Ok(());
        }
        if REFUSED.contains(&ext) {
            return Err(TranscribeError::UnsupportedFormat {
                mime: clip.mime.clone(),
                backend: Some(self.endpoint.provider.clone()),
            });
        }
        // The limit counts the whole request: leave room for the form's
        // other fields and boundaries.
        let prompt = options.prompt.as_deref().map_or(0, str::len);
        let limit = MAX_BYTES.saturating_sub(FORM_ROOM + prompt);
        if clip.data.len() > limit {
            return Err(TranscribeError::TooLarge {
                bytes: clip.data.len(),
                limit,
            });
        }
        Ok(())
    }

    /// The request's form; built again for each attempt, as a form is
    /// consumed by sending it. The clip's bytes are shared, not copied.
    fn form(&self, clip: &Clip, ext: &str, options: &TranscribeOptions) -> Form {
        let len = u64::try_from(clip.data.len()).unwrap_or(u64::MAX);
        // The endpoint reads the container from the file name.
        let part = || {
            Part::stream_with_length(reqwest::Body::from(clip.data.clone()), len)
                .file_name(format!("clip.{ext}"))
        };
        let base = clip.mime.split(';').next().unwrap_or_default().trim();
        // The name alone is enough; a type reqwest cannot parse is left out.
        let file = part().mime_str(base).unwrap_or_else(|_| part());
        let mut form = Form::new()
            .text("model", self.model.clone())
            .part("file", file);
        if self.timed() {
            form = form
                .text("response_format", "verbose_json")
                .text("timestamp_granularities[]", "segment");
        } else {
            form = form.text("response_format", "json");
        }
        if let Some(language) = options.language.clone().filter(|l| !l.is_empty()) {
            let field = if self.takes_languages() {
                "languages[]"
            } else {
                "language"
            };
            form = form.text(field, language);
        }
        if let Some(prompt) = options.prompt.clone().filter(|p| !p.is_empty()) {
            form = form.text("prompt", prompt);
        }
        form
    }

    async fn run(
        &self,
        clip: &Clip,
        options: &TranscribeOptions,
    ) -> Result<Transcript, TranscribeError> {
        clip.validate()?;
        let ext = clip.extension().unwrap_or_default();
        self.check(clip, ext, options)?;
        let endpoint = &self.endpoint;
        let provider = || endpoint.provider.clone();
        // The multipart body sets its own type; the endpoint's JSON one
        // would be sent beside it, as reqwest adds a header to those set.
        let mut headers = endpoint.headers_now().await?.into_owned();
        headers.remove(CONTENT_TYPE);
        let response = http::send(provider(), &endpoint.retry, || {
            endpoint
                .client
                .post(&endpoint.url)
                .headers(headers.clone())
                .multipart(self.form(clip, ext, options))
        })
        .await?;
        let body = response.bytes().await;
        let body = body.map_err(|err| http::transport(provider(), err))?;
        // serde's message would quote the field it choked on, which can be
        // the user's speech; the kind of error and where are enough.
        let reply: Reply = serde_json::from_slice(&body).map_err(|err| {
            let detail = format!(
                "transcription reply is not the documented JSON ({:?} error at line {}, column {})",
                err.classify(),
                err.line(),
                err.column()
            );
            undecodable(provider(), detail)
        })?;
        Ok(reply.into_transcript())
    }
}

/// A `json`, `verbose_json` or `diarized_json` transcription.
#[derive(Deserialize)]
struct Reply {
    text: String,
    #[serde(default)]
    language: Option<String>,
    /// `gpt-transcribe`'s detected languages.
    #[serde(default)]
    languages: Vec<String>,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    segments: Vec<ReplySegment>,
}

#[derive(Deserialize)]
struct ReplySegment {
    start: f64,
    end: f64,
    text: String,
}

impl Reply {
    fn into_transcript(self) -> Transcript {
        let segments = self.segments.into_iter().map(|s| Segment {
            start: seconds(s.start).unwrap_or_default(),
            end: seconds(s.end).unwrap_or_default(),
            text: s.text.trim().to_owned(),
        });
        let mut transcript = Transcript::new(self.text.trim());
        transcript.language = self
            .language
            .or_else(|| self.languages.into_iter().next())
            .filter(|l| !l.is_empty());
        transcript.duration = self.duration.and_then(seconds);
        transcript.segments = segments.collect();
        transcript
    }
}

impl fmt::Debug for OpenAiTranscriber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiTranscriber")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("official", &self.official)
            .finish()
    }
}

impl Transcriber for OpenAiTranscriber {
    fn transcribe<'a>(
        &'a self,
        clip: &'a Clip,
        options: &'a TranscribeOptions,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
        Box::pin(self.run(clip, options))
    }
}

/// A duration from fractional seconds as the API reports them; `None` for
/// a negative or non-finite value.
fn seconds(secs: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(secs).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verbose_reply_keeps_its_timings_and_a_plain_one_its_text() {
        let verbose = br#"{"task":"transcribe","language":"english","duration":3.32,
            "text":" The beach. ","segments":[{"id":0,"start":0.0,"end":1.5,"text":" The beach."}]}"#;
        let got = serde_json::from_slice::<Reply>(verbose)
            .unwrap()
            .into_transcript();
        assert_eq!(got.text, "The beach.");
        assert_eq!(got.language.as_deref(), Some("english"));
        assert_eq!(got.duration, Some(std::time::Duration::from_millis(3320)));
        assert_eq!(got.segments[0].end, std::time::Duration::from_millis(1500));
        assert_eq!(got.segments[0].text, "The beach.");

        let plain = br#"{"text":"hi","usage":{"type":"duration","seconds":1}}"#;
        let got = serde_json::from_slice::<Reply>(plain)
            .unwrap()
            .into_transcript();
        assert_eq!(got, Transcript::new("hi"));

        let detected = br#"{"text":"xin chao","languages":["vi"]}"#;
        let got = serde_json::from_slice::<Reply>(detected)
            .unwrap()
            .into_transcript();
        assert_eq!(got.language.as_deref(), Some("vi"));
    }

    #[test]
    fn seconds_keep_fractions_and_refuse_nonsense() {
        assert_eq!(seconds(1.25), Some(Duration::from_millis(1250)));
        assert_eq!(seconds(-1.0), None);
        assert_eq!(seconds(f64::NAN), None);
    }
}
