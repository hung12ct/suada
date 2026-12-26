//! A scripted [`LlmProvider`] for deterministic tests (Go: `llmfake`).
//!
//! [`ScriptedProvider`] answers each call with the next [`Turn`] of its
//! script, so a test can drive an agent through an exact sequence of model
//! replies, tool calls and failures.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use suada_core::{
    BoxStream, Delta, GenerateRequest, LlmCapabilities, LlmError, LlmProvider, ModelTarget,
    TokenUsage, ToolCall,
};

use crate::stream::IterStream;

/// Builds a fresh error each time a failing turn plays.
type ErrorFn = dyn Fn() -> LlmError + Send + Sync;

/// Produces the whole response stream of a dynamic turn.
type TurnFn =
    dyn Fn(&GenerateRequest<'_>) -> BoxStream<'static, Result<Delta, LlmError>> + Send + Sync;

/// What one call of a [`ScriptedProvider`] answers. Cheap to clone.
#[derive(Clone)]
pub struct Turn(TurnKind);

#[derive(Clone)]
enum TurnKind {
    Reply {
        content: String,
        tool_calls: Vec<ToolCall>,
        usage: TokenUsage,
    },
    Deltas(Arc<[Delta]>),
    Fail(Arc<ErrorFn>),
    Func(Arc<TurnFn>),
}

impl Turn {
    /// Answers with `content` as one text chunk.
    pub fn text(content: impl Into<String>) -> Self {
        Self(TurnKind::Reply {
            content: content.into(),
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
        })
    }

    /// Requests `calls`, with no text.
    pub fn tool_calls(calls: impl Into<Vec<ToolCall>>) -> Self {
        Self(TurnKind::Reply {
            content: String::new(),
            tool_calls: calls.into(),
            usage: TokenUsage::default(),
        })
    }

    /// Streams `deltas` exactly as given, for tests of chunking and order.
    pub fn deltas(deltas: impl Into<Arc<[Delta]>>) -> Self {
        Self(TurnKind::Deltas(deltas.into()))
    }

    /// Fails with the error `make` builds. A function rather than a value
    /// because [`LlmError`] is not `Clone` and a turn may replay after
    /// [`ScriptedProvider::reset`].
    pub fn fail(make: impl Fn() -> LlmError + Send + Sync + 'static) -> Self {
        Self(TurnKind::Fail(Arc::new(make)))
    }

    /// Answers with whatever `f` streams for the request, for replies that
    /// depend on the conversation or that stream slowly.
    pub fn func(
        f: impl Fn(&GenerateRequest<'_>) -> BoxStream<'static, Result<Delta, LlmError>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self(TurnKind::Func(Arc::new(f)))
    }

    /// Reports `usage` after a text or tool-call reply. Zero usage is
    /// reported as nothing, matching a provider that sends none. Other
    /// turns ignore it.
    #[must_use]
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        if let TurnKind::Reply { usage: u, .. } = &mut self.0 {
            *u = usage;
        }
        self
    }

    fn play(&self, req: &GenerateRequest<'_>) -> BoxStream<'static, Result<Delta, LlmError>> {
        match &self.0 {
            TurnKind::Reply {
                content,
                tool_calls,
                usage,
            } => {
                let mut out = Vec::with_capacity(tool_calls.len() + 2);
                if !content.is_empty() {
                    out.push(Ok(Delta::Text(content.clone())));
                }
                out.extend(tool_calls.iter().cloned().map(|c| Ok(Delta::ToolCall(c))));
                if *usage != TokenUsage::default() {
                    out.push(Ok(Delta::Usage(*usage)));
                }
                Box::pin(IterStream::new(out))
            }
            TurnKind::Deltas(deltas) => Box::pin(IterStream::new(
                deltas.iter().cloned().map(Ok).collect::<Vec<_>>(),
            )),
            TurnKind::Fail(make) => Box::pin(IterStream::new(vec![Err(make())])),
            TurnKind::Func(f) => f(req),
        }
    }
}

impl fmt::Debug for Turn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: failing and dynamic turns hold closures.
        match &self.0 {
            TurnKind::Reply {
                content,
                tool_calls,
                usage,
            } => f
                .debug_struct("Reply")
                .field("content", content)
                .field("tool_calls", tool_calls)
                .field("usage", usage)
                .finish(),
            TurnKind::Deltas(d) => f.debug_tuple("Deltas").field(d).finish(),
            TurnKind::Fail(_) => f.write_str("Fail(..)"),
            TurnKind::Func(_) => f.write_str("Func(..)"),
        }
    }
}

/// A provider that replays a script, one [`Turn`] per call.
///
/// Past the end of the script it answers with the default turn (`"done"`
/// unless [`with_default`](Self::with_default) set one), so most tests end
/// cleanly without scripting the final reply. In
/// [strict](Self::strict) mode an over-run fails instead, for tests that
/// assert an exact number of calls.
///
/// It reports [`LlmCapabilities::NONE`] unless told otherwise: it never
/// reads the messages, so a caller that needs image input must not take
/// its confident answer as proof the model saw one.
///
/// Concurrent calls each take exactly one turn, in script order.
///
/// ```
/// # futures_executor::block_on(async {
/// use suada_core::{GenerateRequest, LlmProvider, LlmResult, Message};
/// use suada_llm::fake::{ScriptedProvider, Turn};
///
/// let llm = ScriptedProvider::new([Turn::text("hello")]);
/// let msgs = [Message::user("hi")];
/// let req = GenerateRequest::new(&msgs);
/// assert_eq!(LlmResult::collect(llm.stream(&req)).await?.content, "hello");
/// assert_eq!(LlmResult::collect(llm.stream(&req)).await?.content, "done");
/// assert_eq!(llm.turns_taken(), 1);
/// # Ok::<_, suada_core::LlmError>(())
/// # }).unwrap();
/// ```
#[derive(Debug)]
pub struct ScriptedProvider {
    turns: Box<[Turn]>,
    default: Turn,
    strict: bool,
    capabilities: LlmCapabilities,
    target: Option<(String, String)>,
    next: AtomicUsize,
}

impl ScriptedProvider {
    /// A provider that plays `turns` in order.
    pub fn new(turns: impl IntoIterator<Item = Turn>) -> Self {
        Self {
            turns: turns.into_iter().collect(),
            default: Turn::text("done"),
            strict: false,
            capabilities: LlmCapabilities::NONE,
            target: None,
            next: AtomicUsize::new(0),
        }
    }

    /// Sets the turn played once the script is exhausted.
    #[must_use]
    pub fn with_default(mut self, turn: Turn) -> Self {
        self.default = turn;
        self
    }

    /// Fails every call past the end of the script.
    #[must_use]
    pub const fn strict(mut self) -> Self {
        self.strict = true;
        self
    }

    /// Sets the reported capabilities.
    #[must_use]
    pub const fn with_capabilities(mut self, capabilities: LlmCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Names the provider and model it stands for, for traces.
    #[must_use]
    pub fn with_target(mut self, provider: impl Into<String>, model: impl Into<String>) -> Self {
        self.target = Some((provider.into(), model.into()));
        self
    }

    /// How many scripted turns have been played. Default turns do not
    /// count.
    pub fn turns_taken(&self) -> usize {
        self.next.load(Ordering::Acquire)
    }

    /// Rewinds to the first turn.
    pub fn reset(&self) {
        self.next.store(0, Ordering::Release);
    }

    /// Claims the next scripted turn, if any is left.
    fn claim(&self) -> Option<&Turn> {
        // A CAS loop rather than `fetch_update`, which newer toolchains
        // deprecate for `try_update` (beyond the MSRV).
        let mut index = self.next.load(Ordering::Acquire);
        loop {
            let turn = self.turns.get(index)?;
            match self.next.compare_exchange_weak(
                index,
                index + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(turn),
                Err(current) => index = current,
            }
        }
    }
}

impl LlmProvider for ScriptedProvider {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        match self.claim() {
            Some(turn) => turn.play(req),
            None if self.strict => {
                let turns = self.turns.len();
                // Not transient: a retry policy must not paper over a
                // script that is too short.
                Box::pin(IterStream::new(vec![Err(LlmError::Protocol {
                    provider: "llmfake".into(),
                    source: Box::new(ScriptExhausted { turns }),
                })]))
            }
            None => self.default.play(req),
        }
    }

    fn capabilities(&self) -> Option<LlmCapabilities> {
        Some(self.capabilities)
    }

    fn target<'a>(&'a self, _: &GenerateRequest<'_>) -> Option<ModelTarget<'a>> {
        let (provider, model) = self.target.as_ref()?;
        Some(ModelTarget::new(provider, model))
    }
}

/// A strict [`ScriptedProvider`] was called more times than it has turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("llmfake: script exhausted after {turns} turns")]
#[non_exhaustive]
pub struct ScriptExhausted {
    /// Length of the script.
    pub turns: usize,
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use futures_executor::block_on;
    use suada_core::{LlmResult, Message};

    use super::*;

    fn call(p: &ScriptedProvider) -> Result<LlmResult, LlmError> {
        let msgs = [Message::user("hi")];
        let req = GenerateRequest::new(&msgs);
        block_on(LlmResult::collect(p.stream(&req)))
    }

    #[test]
    fn strict_over_run_names_the_script_length() {
        let p = ScriptedProvider::new([Turn::text("only")]).strict();
        assert_eq!(call(&p).unwrap().content, "only");
        let err = call(&p).unwrap_err();
        assert_eq!(
            err.source().map(ToString::to_string).as_deref(),
            Some("llmfake: script exhausted after 1 turns")
        );
        assert_eq!(p.turns_taken(), 1);
    }

    #[test]
    fn reset_replays_failures_with_fresh_errors() {
        let p = ScriptedProvider::new([Turn::fail(|| LlmError::Auth {
            provider: "fake".into(),
            message: "bad key".into(),
        })]);
        assert!(matches!(call(&p), Err(LlmError::Auth { .. })));
        p.reset();
        assert!(matches!(call(&p), Err(LlmError::Auth { .. })));
    }

    #[test]
    fn func_turn_sees_the_request() {
        let p = ScriptedProvider::new([Turn::func(|req| {
            let n = req.messages.len().to_string();
            Box::pin(IterStream::new(vec![Ok(Delta::Text(n))]))
        })]);
        assert_eq!(call(&p).unwrap().content, "1");
    }

    #[test]
    fn provider_and_turns_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<ScriptedProvider>();
        check::<Turn>();
    }

    #[test]
    fn concurrent_callers_each_take_one_turn() {
        let p = Arc::new(ScriptedProvider::new(
            (0..64).map(|i| Turn::text(i.to_string())),
        ));
        let mut seen: Vec<usize> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..64)
                .map(|_| s.spawn(|| call(&p).unwrap().content.parse::<usize>().unwrap()))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        seen.sort_unstable();
        assert_eq!(seen, (0..64).collect::<Vec<_>>());
        assert_eq!(p.turns_taken(), 64);
        assert_eq!(call(&p).unwrap().content, "done");
        assert_eq!(p.turns_taken(), 64);
    }
}
