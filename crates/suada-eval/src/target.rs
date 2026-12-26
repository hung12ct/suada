//! [`Target`]: what a trial runs.

use std::sync::Arc;

use suada_agent::Agent;
use suada_core::event::Event;
use suada_core::{BoxFuture, BoxStream, Message};

use crate::BoxError;

/// Something that answers messages: an [`Agent`], or a system around one,
/// such as a service called over the network.
///
/// Its errors are of any type: they are only reported, and nothing here
/// decides by them.
pub trait Target: Send + Sync {
    /// Answers `input` in the session `session_key`, as
    /// [`Agent::run`] does: a `done` or an `error` event comes last.
    /// Dropping the stream stops the run.
    fn run(&self, session_key: &str, input: Message) -> BoxStream<'_, Event>;

    /// The session's messages, from which tool results are read: events do
    /// not carry them. `None` when the target cannot tell; the tool calls
    /// are then recorded without results.
    fn history<'a>(
        &'a self,
        session_key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<Message>>, BoxError>>;
}

impl Target for Agent {
    fn run(&self, session_key: &str, input: Message) -> BoxStream<'_, Event> {
        Box::pin(Self::run(self, session_key, input))
    }

    fn history<'a>(
        &'a self,
        session_key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<Message>>, BoxError>> {
        Box::pin(async move { Ok(Some(self.sessions().history(session_key).await?)) })
    }
}

impl<T: Target + ?Sized> Target for Arc<T> {
    fn run(&self, session_key: &str, input: Message) -> BoxStream<'_, Event> {
        (**self).run(session_key, input)
    }

    fn history<'a>(
        &'a self,
        session_key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<Message>>, BoxError>> {
        (**self).history(session_key)
    }
}

impl<T: Target + ?Sized> Target for Box<T> {
    fn run(&self, session_key: &str, input: Message) -> BoxStream<'_, Event> {
        (**self).run(session_key, input)
    }

    fn history<'a>(
        &'a self,
        session_key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<Message>>, BoxError>> {
        (**self).history(session_key)
    }
}
