//! Small stream adapters that keep this crate free of `futures-util`.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;

/// A stream that yields the items of an iterator, each immediately ready.
///
/// Handy for scripted responses:
///
/// ```
/// use suada_core::{BoxStream, Delta, LlmError};
/// use suada_llm::stream::IterStream;
///
/// let s: BoxStream<'static, Result<Delta, LlmError>> =
///     Box::pin(IterStream::new(vec![Ok(Delta::Text("hi".into()))]));
/// ```
#[derive(Debug, Clone)]
pub struct IterStream<I>(I);

impl<I: Iterator> IterStream<I> {
    /// Streams the items of `items`.
    pub fn new(items: impl IntoIterator<IntoIter = I>) -> Self {
        Self(items.into_iter())
    }
}

// The iterator is never pinned structurally, so `IterStream` is `Unpin`
// whatever `I` is.
impl<I> Unpin for IterStream<I> {}

impl<I: Iterator> Stream for IterStream<I> {
    type Item = I::Item;

    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<I::Item>> {
        Poll::Ready(self.0.next())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
