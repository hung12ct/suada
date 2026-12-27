//! [`DynamicContext`]: text computed for each request and never stored.

/// Text added to each request at call time and never stored in the
/// session: today's date, per-session flags, a fresh retrieval snippet.
/// Set it with
/// [`AgentBuilder::dynamic_context`](crate::AgentBuilder::dynamic_context).
///
/// The text goes in as a user message at the end of the request, after
/// the stored turns, so the cached prefix (system prompt and history)
/// stays byte-identical however often the text changes. It is rendered
/// once per model call (each iteration and each self-critique round);
/// a retried call reuses it.
///
/// It runs on the loop's own task before every model call: keep it cheap
/// and do no blocking I/O. Return text that is stable across one run's
/// iterations; a timestamp that changes every second defeats prompt
/// caching and can confuse the model between tool rounds.
///
/// The text is part of one request only, so on Claude models that bind
/// their thinking to the conversation, each reply's thinking is left out
/// of the requests after it (`suada-anthropic` does so by itself). For
/// facts that hold for the whole session, use the system prompt.
///
/// Any `Fn(&str) -> Option<String>` (given the session key) is a
/// dynamic context:
///
/// ```
/// # use std::sync::Arc;
/// # use suada_agent::Agent;
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
/// let agent = Agent::builder(llm, sessions)
///     .dynamic_context(|_session: &str| Some("Today is 2026-01-02.".to_owned()))
///     .build();
/// ```
///
/// There are no forwarding impls for `Arc<T>` or `Box<T>`: they would
/// overlap the closure impl (`Box<F>` is itself a closure, and std may
/// make `Arc` one). A shared value goes in through a closure:
/// `move |key: &str| shared.render(key)`.
pub trait DynamicContext: Send + Sync {
    /// The text for the next request of `session_key`. `None` and an
    /// empty string both add nothing.
    fn render(&self, session_key: &str) -> Option<String>;
}

impl<F> DynamicContext for F
where
    F: Fn(&str) -> Option<String> + Send + Sync,
{
    fn render(&self, session_key: &str) -> Option<String> {
        self(session_key)
    }
}
