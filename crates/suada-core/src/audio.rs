//! Speech to text, apart from the loop: a [`Transcriber`] turns a [`Clip`]
//! into a [`Transcript`], and the text, not the audio, goes into the
//! conversation.
//!
//! Every provider can then serve an agent fed by voice, and the audio is
//! paid for once: a message's parts are sent again with every later request
//! of the session, so an hour of audio kept in history would be uploaded on
//! every turn after it.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use crate::llm::{BoxFuture, LlmError};

/// One piece of audio: the bytes of an encoded file (a `.wav`, a `.webm`),
/// not decoded samples.
///
/// The whole clip is in memory, as every backend uploads it whole; cut a
/// long recording into chunks. [`Bytes`] makes a retry's copy free.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clip {
    /// The IANA media type (`audio/wav`, `audio/webm;codecs=opus`).
    /// Parameters after `;` and case are ignored.
    pub mime: String,
    /// The encoded file.
    pub data: Bytes,
}

impl Clip {
    /// A clip of `data` encoded as `mime`.
    pub fn new(mime: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self {
            mime: mime.into(),
            data: data.into(),
        }
    }

    /// The file extension of its container ([`extension`]).
    pub fn extension(&self) -> Option<&'static str> {
        extension(&self.mime)
    }

    /// Checks the clip can be sent at all: it has data, in a container
    /// some backend decodes. A backend's own limits are its to check.
    ///
    /// # Errors
    ///
    /// [`TranscribeError::NoAudio`] or [`TranscribeError::UnsupportedFormat`].
    pub fn validate(&self) -> Result<(), TranscribeError> {
        if self.data.is_empty() {
            return Err(TranscribeError::NoAudio);
        }
        if self.extension().is_none() {
            return Err(TranscribeError::UnsupportedFormat {
                mime: self.mime.clone(),
                backend: None,
            });
        }
        Ok(())
    }
}

/// What one transcription is told. The default detects everything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TranscribeOptions {
    /// The spoken language as an ISO-639-1 code (`en`, `vi`). Faster, and
    /// much more accurate on a short clip, than detecting it.
    pub language: Option<String>,
    /// Words to expect: names, products, jargon. For a stream cut into
    /// chunks, the end of the last chunk's text carries context across the
    /// cut.
    pub prompt: Option<String>,
}

/// A timed span of speech.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// From the start of the clip.
    pub start: Duration,
    /// From the start of the clip.
    pub end: Duration,
    /// What was said.
    pub text: String,
}

/// What a clip said.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Transcript {
    /// The whole text.
    pub text: String,
    /// The language, as the backend spells it: Whisper names it
    /// (`english`), another echoes the code it was given. For display,
    /// not for matching.
    pub language: Option<String>,
    /// The length of the clip, when the backend reports it.
    pub duration: Option<Duration>,
    /// Timed spans, when the backend gives them; empty otherwise.
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// A transcript of `text` alone.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }
}

/// Turns audio into text. Provider crates implement it.
///
/// Implementations are shared between tasks: a live capture transcribes
/// overlapping chunks at once to keep up.
pub trait Transcriber: Send + Sync {
    /// Transcribes `clip`.
    fn transcribe<'a>(
        &'a self,
        clip: &'a Clip,
        options: &'a TranscribeOptions,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>>;
}

impl<T: Transcriber + ?Sized> Transcriber for Arc<T> {
    fn transcribe<'a>(
        &'a self,
        clip: &'a Clip,
        options: &'a TranscribeOptions,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
        (**self).transcribe(clip, options)
    }
}

impl<T: Transcriber + ?Sized> Transcriber for Box<T> {
    fn transcribe<'a>(
        &'a self,
        clip: &'a Clip,
        options: &'a TranscribeOptions,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
        (**self).transcribe(clip, options)
    }
}

/// Why a clip was not transcribed. The first three each call for a
/// different fix, and none for sending the same clip again.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TranscribeError {
    /// The clip has no data: a bug of the caller's.
    #[error("audio: the clip has no data")]
    NoAudio,
    /// No backend, or not `backend`, decodes this type: re-encode it.
    #[error("audio: unsupported format {mime:?}")]
    UnsupportedFormat {
        /// The clip's media type.
        mime: String,
        /// The backend that refused it, when only it does.
        backend: Option<Cow<'static, str>>,
    },
    /// The clip is over the backend's limit for one request: cut it
    /// shorter.
    #[error("audio: the clip has {bytes} bytes, over the limit of {limit}")]
    TooLarge {
        /// The clip's size.
        bytes: usize,
        /// The backend's limit.
        limit: usize,
    },
    /// The request failed; [`LlmError::is_transient`] says whether to try
    /// again.
    #[error("audio: transcription failed")]
    Request(#[source] LlmError),
}

impl From<LlmError> for TranscribeError {
    fn from(err: LlmError) -> Self {
        Self::Request(err)
    }
}

/// The file extension a backend reads the container from, for a media
/// type: `None` when it is not a known audio container. Parameters after
/// `;` and case are ignored, so `AUDIO/WEBM;codecs=opus` is `webm`. Both
/// `audio/` and `video/` spellings of the shared containers are known: a
/// browser may record voice alone as `video/webm`.
pub fn extension(mime: &str) -> Option<&'static str> {
    let base = mime.split(';').next().unwrap_or_default().trim();
    let ext = match base.to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "wav",
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/mp4" | "audio/x-m4a" => "m4a",
        "audio/webm" | "video/webm" => "webm",
        "video/mp4" => "mp4",
        "audio/ogg" | "application/ogg" | "audio/opus" => "ogg",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/aac" | "audio/x-aac" => "aac",
        "audio/amr" => "amr",
        _ => return None,
    };
    Some(ext)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions_ignore_parameters_and_case() {
        assert_eq!(extension("AUDIO/WEBM;codecs=opus"), Some("webm"));
        assert_eq!(extension(" audio/x-wav "), Some("wav"));
        assert_eq!(extension("video/webm"), Some("webm"));
        assert_eq!(extension("image/png"), None);
        assert_eq!(extension(""), None);
    }

    #[test]
    fn a_clip_needs_data_and_a_known_container() {
        assert!(matches!(
            Clip::new("audio/wav", Bytes::new()).validate(),
            Err(TranscribeError::NoAudio)
        ));
        let err = Clip::new("text/plain", "x").validate().unwrap_err();
        assert!(
            matches!(&err, TranscribeError::UnsupportedFormat { mime, backend: None } if mime == "text/plain")
        );
        assert_eq!(err.to_string(), r#"audio: unsupported format "text/plain""#);
        assert!(Clip::new("audio/flac", "x").validate().is_ok());
    }
}
