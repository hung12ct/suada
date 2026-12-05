//! [`Agent`]: the configured loop, shared across sessions.

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use suada_core::event::ErrorEvent;
use suada_core::{LlmProvider, Message, SessionManager};
use suada_tools::Registry;

use crate::error::AgentError;
use crate::sink::{AnswerSink, Queue, RunStream, Sink as _, StreamSink};
use crate::turn::Turn;

/// Iterations a run may take when the builder does not set a cap.
const DEFAULT_MAX_ITERS: NonZeroU32 = NonZeroU32::MIN.saturating_add(14);

/// An agent: a model, its tools and a session store, driven as a `ReAct`
/// loop. Cheap to clone and safe to share; one `Agent` serves any number of
/// concurrent sessions.
///
/// ```
/// # futures_executor::block_on(async {
/// use std::sync::Arc;
///
/// use suada_agent::Agent;
/// use suada_core::Message;
/// use suada_history::InMemorySessions;
/// use suada_llm::fake::{ScriptedProvider, Turn};
///
/// let llm = Arc::new(ScriptedProvider::new([Turn::text("Hello!")]));
/// let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
/// let agent = Agent::builder(llm, sessions).build();
///
/// let answer = agent.answer("session-1", Message::user("hi")).await?;
/// assert_eq!(answer, "Hello!");
/// # Ok::<(), suada_agent::AgentError>(())
/// # }).unwrap();
/// ```
#[derive(Clone)]
pub struct Agent {
    inner: Arc<Inner>,
}

/// Everything a run reads. Immutable once built.
pub(crate) struct Inner {
    pub(crate) llm: Arc<dyn LlmProvider>,
    pub(crate) sessions: Arc<dyn SessionManager>,
    pub(crate) tools: Registry,
    pub(crate) max_iters: NonZeroU32,
    emit_thoughts: bool,
    /// Set once the missing-approval-handler warning has been logged.
    pub(crate) warned_unconfirmed: AtomicBool,
}

impl Agent {
    /// A builder for an agent on `llm` that stores sessions in `sessions`.
    pub fn builder(llm: Arc<dyn LlmProvider>, sessions: Arc<dyn SessionManager>) -> AgentBuilder {
        AgentBuilder {
            llm,
            sessions,
            tools: Registry::default(),
            max_iters: DEFAULT_MAX_ITERS,
            emit_thoughts: true,
        }
    }

    /// Starts a run that adds `input` to the session `session_key` and
    /// streams what happens until the final answer.
    ///
    /// The run makes progress only while the stream is polled, and the
    /// stream ends with [`DoneEvent`](suada_core::event::DoneEvent) or
    /// [`ErrorEvent`]. Dropping it cancels the run; see [`RunStream`].
    ///
    /// ```
    /// # futures_executor::block_on(async {
    /// use std::sync::Arc;
    ///
    /// use futures_util::StreamExt as _;
    /// use suada_agent::Agent;
    /// use suada_core::Message;
    /// use suada_core::event::EventKind;
    /// use suada_history::InMemorySessions;
    /// use suada_llm::fake::{ScriptedProvider, Turn};
    ///
    /// let llm = Arc::new(ScriptedProvider::new([Turn::text("Hello!")]));
    /// let agent = Agent::builder(llm, Arc::new(InMemorySessions::new())).build();
    ///
    /// let mut run = agent.run("session-1", Message::user("hi"));
    /// while let Some(ev) = run.next().await {
    ///     match ev.kind {
    ///         EventKind::Content(c) => print!("{}", c.text),
    ///         EventKind::Error(e) => return Err(e.message),
    ///         _ => {}
    ///     }
    /// }
    /// # Ok::<(), String>(())
    /// # }).unwrap();
    /// ```
    pub fn run(&self, session_key: impl Into<String>, input: Message) -> RunStream {
        let inner = Arc::clone(&self.inner);
        let key = session_key.into();
        let queue = Arc::new(Queue::default());
        let mut sink = StreamSink::new(Arc::clone(&queue), inner.emit_thoughts);
        let run = async move {
            if let Err(err) = Turn::new(&inner, &key, &mut sink).run(input).await {
                sink.emit(ErrorEvent::new(err).into()).await;
            }
        };
        RunStream::new(Box::pin(run), queue)
    }

    /// Runs `input` to completion and returns the answer text: every
    /// [`ContentEvent`](suada_core::event::ContentEvent) of the run,
    /// concatenated.
    ///
    /// # Errors
    ///
    /// The [`AgentError`] that ended the run.
    pub async fn answer(&self, session_key: &str, input: Message) -> Result<String, AgentError> {
        let mut sink = AnswerSink::default();
        Turn::new(&self.inner, session_key, &mut sink)
            .run(input)
            .await?;
        Ok(sink.text)
    }
}

impl fmt::Debug for Agent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the provider and store are trait objects.
        f.debug_struct("Agent")
            .field("tools", &self.inner.tools)
            .field("max_iters", &self.inner.max_iters)
            .field("emit_thoughts", &self.inner.emit_thoughts)
            .finish_non_exhaustive()
    }
}

/// Configures an [`Agent`]. Start from [`Agent::builder`].
#[must_use = "call `build` to get an agent"]
pub struct AgentBuilder {
    llm: Arc<dyn LlmProvider>,
    sessions: Arc<dyn SessionManager>,
    tools: Registry,
    max_iters: NonZeroU32,
    emit_thoughts: bool,
}

impl AgentBuilder {
    /// The tools the model may call. None by default.
    pub fn tools(mut self, tools: Registry) -> Self {
        self.tools = tools;
        self
    }

    /// Caps the model calls of one run. A run still asking for tools at the
    /// cap ends with [`AgentError::MaxIterations`]. Default 15.
    pub const fn max_iters(mut self, max_iters: NonZeroU32) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Whether [`Agent::run`] streams
    /// [`ThoughtEvent`](suada_core::event::ThoughtEvent)s: model reasoning
    /// and loop narration. Default on.
    pub const fn emit_thoughts(mut self, emit: bool) -> Self {
        self.emit_thoughts = emit;
        self
    }

    /// The agent.
    pub fn build(self) -> Agent {
        Agent {
            inner: Arc::new(Inner {
                llm: self.llm,
                sessions: self.sessions,
                tools: self.tools,
                max_iters: self.max_iters,
                emit_thoughts: self.emit_thoughts,
                warned_unconfirmed: AtomicBool::new(false),
            }),
        }
    }
}

impl fmt::Debug for AgentBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentBuilder")
            .field("tools", &self.tools)
            .field("max_iters", &self.max_iters)
            .field("emit_thoughts", &self.emit_thoughts)
            .finish_non_exhaustive()
    }
}
