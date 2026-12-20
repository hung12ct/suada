//! [`Analyzer`]: media description over any provider that takes images.

use std::fmt;
use std::num::NonZeroU32;

use suada_core::{
    BoxFuture, ContentPart, GenerateRequest, ImagePart, LlmError, LlmProvider, LlmResult,
    MediaAnalyzer, Message,
};

/// A [`MediaAnalyzer`] on any [`LlmProvider`] that takes images: one user
/// message with the media, then the prompt, and the answer trimmed.
///
/// One analyzer for every provider, where the Go reference has one per
/// provider (`OpenAI`'s and Gemini's), each with its own defaults.
///
#[cfg_attr(feature = "fake", doc = "```")]
#[cfg_attr(not(feature = "fake"), doc = "```ignore")]
/// # futures_executor::block_on(async {
/// use suada_core::{ImagePart, ImageSource, LlmCapabilities, MediaAnalyzer as _};
/// use suada_llm::Analyzer;
/// use suada_llm::fake::{ScriptedProvider, Turn};
///
/// let model = ScriptedProvider::new([Turn::text(" A cat. ")])
///     .with_capabilities(LlmCapabilities::NONE.with_image_input(true));
/// let analyzer = Analyzer::new(model);
/// let photo = ImagePart::new("image/png", ImageSource::Url("https://example.com/cat.png".into()));
/// assert_eq!(analyzer.analyze(&photo, "What is this?").await?, "A cat.");
/// # Ok::<_, suada_core::LlmError>(()) }).unwrap();
/// ```
pub struct Analyzer<P> {
    provider: P,
    max_tokens: Option<NonZeroU32>,
}

impl<P: LlmProvider> Analyzer<P> {
    /// An analyzer asking `provider`.
    pub const fn new(provider: P) -> Self {
        Self {
            provider,
            max_tokens: None,
        }
    }

    /// Caps each answer's output tokens below the provider's own cap.
    #[must_use]
    pub const fn with_max_tokens(mut self, tokens: NonZeroU32) -> Self {
        self.max_tokens = Some(tokens);
        self
    }

    async fn run(&self, media: &ImagePart, prompt: &str) -> Result<String, LlmError> {
        if let Some(caps) = self.provider.capabilities()
            && !caps.image_input
        {
            return Err(LlmError::UnrenderablePart {
                provider: "analyzer".into(),
                detail: "the provider does not take images".into(),
            });
        }
        // The media first, then what to do with it: what providers advise.
        let mut msg = Message::user("");
        msg.parts = vec![
            ContentPart::Image(media.clone()),
            ContentPart::Text {
                text: prompt.to_owned(),
            },
        ];
        let msgs = [msg];
        let mut req = GenerateRequest::new(&msgs);
        if let Some(cap) = self.max_tokens {
            req = req.with_max_tokens(cap);
        }
        let answer = LlmResult::collect(self.provider.stream(&req)).await?;
        Ok(answer.content.trim().to_owned())
    }
}

impl<P: fmt::Debug> fmt::Debug for Analyzer<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Analyzer")
            .field("provider", &self.provider)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

impl<P: LlmProvider> MediaAnalyzer for Analyzer<P> {
    fn analyze<'a>(
        &'a self,
        media: &'a ImagePart,
        prompt: &'a str,
    ) -> BoxFuture<'a, Result<String, LlmError>> {
        Box::pin(self.run(media, prompt))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use futures_executor::block_on;
    use suada_core::{BoxStream, Delta, ImageSource, LlmCapabilities};

    use super::*;

    /// Answers " seen " and keeps each request's message and cap.
    struct Eyes {
        images: bool,
        seen: Mutex<Vec<(Message, Option<NonZeroU32>)>>,
    }

    impl LlmProvider for Eyes {
        fn stream<'a>(
            &'a self,
            req: &'a GenerateRequest<'a>,
        ) -> BoxStream<'a, Result<Delta, LlmError>> {
            self.seen
                .lock()
                .unwrap()
                .push((req.messages[0].clone(), req.max_tokens));
            Box::pin(futures_util_free::once(Delta::Text(" seen ".into())))
        }

        fn capabilities(&self) -> Option<LlmCapabilities> {
            Some(LlmCapabilities::NONE.with_image_input(self.images))
        }
    }

    /// A one-item stream without a stream crate.
    mod futures_util_free {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        use futures_core::Stream;
        use suada_core::{Delta, LlmError};

        pub(super) struct Once(Option<Delta>);

        pub(super) fn once(delta: Delta) -> Once {
            Once(Some(delta))
        }

        impl Stream for Once {
            type Item = Result<Delta, LlmError>;

            fn poll_next(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                Poll::Ready(self.0.take().map(Ok))
            }
        }
    }

    fn photo() -> ImagePart {
        ImagePart::new(
            "image/png",
            ImageSource::Url("https://example.com/a.png".into()),
        )
    }

    #[test]
    fn the_media_goes_first_and_the_answer_comes_back_trimmed() {
        let eyes = Eyes {
            images: true,
            seen: Mutex::new(Vec::new()),
        };
        let analyzer = Analyzer::new(eyes).with_max_tokens(NonZeroU32::new(300).unwrap());
        let got = block_on(analyzer.analyze(&photo(), "Read it."));
        assert_eq!(got.unwrap(), "seen");
        let seen = analyzer.provider.seen.lock().unwrap();
        let (msg, cap) = &seen[0];
        assert_eq!(msg.parts[0], ContentPart::Image(photo()));
        assert_eq!(
            msg.parts[1],
            ContentPart::Text {
                text: "Read it.".into()
            }
        );
        assert_eq!(cap.map(NonZeroU32::get), Some(300));
    }

    #[test]
    fn a_provider_without_eyes_is_refused_before_a_call() {
        let blind = Analyzer::new(Eyes {
            images: false,
            seen: Mutex::new(Vec::new()),
        });
        let got = block_on(blind.analyze(&photo(), "Read it."));
        assert!(matches!(got, Err(LlmError::UnrenderablePart { .. })));
        assert!(blind.provider.seen.lock().unwrap().is_empty());
    }
}
