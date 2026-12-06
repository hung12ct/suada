//! [`Agent`]: the configured loop, shared across sessions.

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use suada_core::event::ErrorEvent;
use suada_core::{LlmProvider, Message, SessionManager};
use suada_tools::Registry;

use crate::anti_loop::LoopPolicy;
use crate::budget::{BudgetLimit, BudgetTracker};
use crate::compaction::Compactor;
use crate::context::{DEFAULT_COMPACTION_WINDOW, Policy, PromptCache, tool_tokens};
use crate::cost::ModelPricing;
use crate::dynamic::DynamicContext;
use crate::error::AgentError;
use crate::hint::ToolErrorFormatter;
use crate::reflect::Reflection;
use crate::retry::RetryPolicy;
use crate::session_lock::SessionLocks;
use crate::sink::{AnswerSink, Queue, RunStream, Sink as _, StreamSink};
use crate::turn::Turn;

/// Iterations a run may take when the builder does not set a cap.
const DEFAULT_MAX_ITERS: NonZeroU32 = NonZeroU32::MIN.saturating_add(14);

/// Tool calls of one wave that run at once when the builder does not set a
/// cap. Waves are usually smaller, so the cap only bites on wide fan-outs.
const DEFAULT_MAX_PARALLEL_TOOL_CALLS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(7);

/// An agent: a model, its tools and a session store, driven as a `ReAct`
/// loop. Cheap to clone and safe to share; one `Agent` serves any number of
/// concurrent sessions.
///
/// Runs on one session key take turns: a run started while another on the
/// key is in progress waits for it to end (or for its stream to be
/// dropped), so neither saves over the other's turn. This holds for one
/// `Agent` and its clones; agents in other processes sharing a store are
/// not coordinated.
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
    pub(crate) limits: ToolLimits,
    pub(crate) retry: Option<RetryPolicy>,
    /// Whether requests carry the tool-chaining hint: enabled, and the
    /// agent has two or more tools to chain.
    pub(crate) chaining_hint: bool,
    pub(crate) error_formatter: Option<Box<dyn ToolErrorFormatter>>,
    pub(crate) reflection: Option<Reflection>,
    pub(crate) loop_policy: LoopPolicy,
    pub(crate) session_locks: SessionLocks,
    pub(crate) context: ContextConfig,
    pub(crate) spending: SpendConfig,
    /// The thinking budget every model call asks for.
    pub(crate) thinking_budget: Option<NonZeroU32>,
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
            limits: ToolLimits::default(),
            retry: None,
            chaining_hint: true,
            error_formatter: None,
            reflection: None,
            loop_policy: LoopPolicy::new(),
            history_window: None,
            token_budget: None,
            prompt_cache: PromptCache::Conversation,
            dynamic: None,
            compactor: None,
            spending: SpendConfig::default(),
            thinking_budget: None,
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

    /// Runs `input` to completion and returns the answer text: the
    /// content of the run's last model response, or the self-critique
    /// revision that replaced it (see [`AgentBuilder::reflect`]). Text a
    /// response streamed before calling tools is left out; [`Agent::run`]
    /// shows every [`ContentEvent`](suada_core::event::ContentEvent).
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
            .field("limits", &self.inner.limits)
            .field("retry", &self.inner.retry)
            .field("chaining_hint", &self.inner.chaining_hint)
            .field(
                "tool_error_formatter",
                &self.inner.error_formatter.is_some(),
            )
            .field("reflection", &self.inner.reflection)
            .field("loop_policy", &self.inner.loop_policy)
            .field("context", &self.inner.context)
            .field("spending", &self.inner.spending)
            .field("thinking_budget", &self.inner.thinking_budget)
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
    limits: ToolLimits,
    retry: Option<RetryPolicy>,
    chaining_hint: bool,
    error_formatter: Option<Box<dyn ToolErrorFormatter>>,
    reflection: Option<Reflection>,
    loop_policy: LoopPolicy,
    history_window: Option<NonZeroUsize>,
    token_budget: Option<NonZeroU64>,
    prompt_cache: PromptCache,
    dynamic: Option<Box<dyn DynamicContext>>,
    compactor: Option<Compactor>,
    spending: SpendConfig,
    thinking_budget: Option<NonZeroU32>,
    emit_thoughts: bool,
}

/// How a run prices its calls and whose budget it spends.
#[derive(Debug, Default)]
pub(crate) struct SpendConfig {
    /// The agent model's name and rates.
    pub(crate) pricing: Option<(String, ModelPricing)>,
    pub(crate) budget: Option<Arc<BudgetTracker>>,
}

/// What shapes the messages each request sends.
pub(crate) struct ContextConfig {
    pub(crate) policy: Policy,
    /// Requests ask for a prompt-cache breakpoint after their system
    /// prompt.
    pub(crate) prompt_cache: PromptCache,
    pub(crate) dynamic: Option<Box<dyn DynamicContext>>,
    pub(crate) compactor: Option<Compactor>,
}

impl fmt::Debug for ContextConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the dynamic context is a trait object.
        f.debug_struct("ContextConfig")
            .field("policy", &self.policy)
            .field("prompt_cache", &self.prompt_cache)
            .field("dynamic_context", &self.dynamic.is_some())
            .field("compactor", &self.compactor)
            .finish()
    }
}

/// How a run executes tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ToolLimits {
    /// Calls of one turn that run at once; `None` is unlimited.
    pub(crate) parallel: Option<NonZeroUsize>,
    /// Calls of one turn that run at all; `None` is unlimited.
    pub(crate) per_turn: Option<NonZeroUsize>,
    /// Calls of one run before it stops; `None` is unlimited.
    pub(crate) per_run: Option<NonZeroU32>,
    /// Start safe calls while the model is still streaming.
    pub(crate) speculative: bool,
}

impl Default for ToolLimits {
    fn default() -> Self {
        Self {
            parallel: Some(DEFAULT_MAX_PARALLEL_TOOL_CALLS),
            per_turn: None,
            per_run: None,
            speculative: false,
        }
    }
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

    /// Caps how many tool calls of one model turn run at the same time;
    /// the rest wait for a free slot, so the turn's results are the same
    /// either way. `None` lifts the cap. Default 8.
    ///
    /// ```
    /// # use std::{num::NonZeroUsize, sync::Arc};
    /// # use suada_agent::Agent;
    /// # use suada_history::InMemorySessions;
    /// # use suada_llm::fake::ScriptedProvider;
    /// # let llm = Arc::new(ScriptedProvider::new([]));
    /// # let sessions = Arc::new(InMemorySessions::new());
    /// let agent = Agent::builder(llm, sessions)
    ///     .max_parallel_tool_calls(NonZeroUsize::new(4))
    ///     .build();
    /// ```
    pub const fn max_parallel_tool_calls(mut self, limit: Option<NonZeroUsize>) -> Self {
        self.limits.parallel = limit;
        self
    }

    /// Caps how many tool calls of one model turn run at all. Calls past
    /// the cap do not run; each is answered with an error result telling
    /// the model to ask for fewer. Unlimited by default.
    pub const fn max_tool_calls_per_turn(mut self, limit: NonZeroUsize) -> Self {
        self.limits.per_turn = Some(limit);
        self
    }

    /// Caps the tool calls of one run. The turn that reaches the cap still
    /// runs all its calls. The model is then asked once more, with tools
    /// forbidden ([`ToolChoice::None`](suada_core::ToolChoice::None)) and an
    /// instruction to answer from the results it has and to say what is
    /// unfinished; that call counts toward
    /// [`max_iters`](Self::max_iters). If no iteration is left, or the reply
    /// is empty or still asks for tools, the run ends with
    /// [`AgentError::ToolCallsExhausted`] and nothing more is stored.
    /// Either way a
    /// [`LimitExhaustedEvent`](suada_core::event::LimitExhaustedEvent)
    /// reports the cap. Unlimited by default.
    pub const fn max_tool_calls_per_run(mut self, limit: NonZeroU32) -> Self {
        self.limits.per_run = Some(limit);
        self
    }

    /// Starts each tool call as soon as the model has finished streaming
    /// its arguments, while the rest of the response is still arriving.
    /// Only calls that are safe to run unasked are started early: the tool
    /// exists, is marked
    /// [`read_only`](suada_tools::ToolDescriptor::read_only), needs no
    /// confirmation, and the call is within the per-turn and parallel caps.
    /// A response that then fails cancels them, but a started call may
    /// already have run, which is why side-effecting tools never start
    /// early. Off by default. (Go speculates every tool without
    /// confirmation.)
    pub const fn speculative_tools(mut self, enable: bool) -> Self {
        self.limits.speculative = enable;
        self
    }

    /// Retries a model call that failed with a transient error; see
    /// [`RetryPolicy`]. Off by default: a failed call ends the run.
    ///
    /// HTTP providers retry too, but only before their response starts
    /// (the Anthropic provider: two retries). This layer also covers a
    /// response that fails partway, before anything reached the consumer.
    /// The two multiply for a failure before the response: with both at
    /// their defaults, an overloaded API is tried (1 + 2) x (1 + 3) = 12
    /// times. Keep one of them small, or turn the provider's off.
    pub const fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = Some(policy);
        self
    }

    /// Whether requests tell the model it may chain tool calls within one
    /// turn by writing `<output_of:ID.field>` in an argument. On by default;
    /// sent only when the agent has two or more tools and no system
    /// message already mentions `<output_of:`. References are resolved
    /// either way.
    pub const fn tool_chaining_hint(mut self, enable: bool) -> Self {
        self.chaining_hint = enable;
        self
    }

    /// Shapes the result the model reads for a failed tool call, in place
    /// of the default recovery hint; see [`ToolErrorFormatter`].
    pub fn tool_error_formatter(mut self, formatter: impl ToolErrorFormatter + 'static) -> Self {
        self.error_formatter = Some(Box::new(formatter));
        self
    }

    /// Reviews each final answer in self-critique rounds before the run
    /// ends; see [`Reflection`]. Off by default.
    ///
    /// Each round streams its draft as
    /// [`ContentEvent`](suada_core::event::ContentEvent)s tagged with the
    /// source `reflect:<round>`, and a revision that is kept arrives as a
    /// [`ReflectedEvent`](suada_core::event::ReflectedEvent): the last one
    /// is the answer, and the one stored. [`Agent::answer`] returns it.
    pub fn reflect(mut self, reflection: Reflection) -> Self {
        self.reflection = Some(reflection);
        self
    }

    /// When the loop detector warns the model and stops the run; see
    /// [`LoopPolicy`]. On by default: a warning at a streak of three model
    /// decisions repeating one tool to no effect, a stop
    /// ([`AgentError::LoopDetected`]) at five.
    pub const fn loop_detection(mut self, policy: LoopPolicy) -> Self {
        self.loop_policy = policy;
        self
    }

    /// Bounds each request to the system prompt plus about the last
    /// `window` messages of the stored history, so cost and latency stop
    /// growing with the age of a session. Off by default: requests carry
    /// the whole history.
    ///
    /// The cut is request-only: the session keeps every message. It
    /// always starts at a user message, so tool calls stay paired with
    /// their results, and it moves in steps of half the window, so the
    /// request prefix stays stable for provider prompt caching. A request
    /// holds half the window to the whole of it, more when a single turn
    /// is longer than the window. Each cut is reported on a
    /// [`ContextTraceEvent`](suada_core::event::ContextTraceEvent). The
    /// window runs before the token budget, which then trims payloads
    /// inside it.
    pub const fn history_window(mut self, window: NonZeroUsize) -> Self {
        self.history_window = Some(window);
        self
    }

    /// Sets the estimated token ceiling of a request (four bytes per
    /// token). Off by default; long tool and assistant messages outside
    /// the last three are trimmed either way.
    ///
    /// The estimate counts four bytes of text or tool-call arguments a
    /// token and 1600 tokens an image; the tools' definitions, counted the
    /// same way, are taken off the budget up front.
    ///
    /// Past 85% of the budget, every tool result is clipped to its first
    /// 500 characters; if the request is still over it, everything but
    /// the last message is trimmed. The stored history keeps every
    /// message whole. Each rewrite is reported on a
    /// [`ContextTraceEvent`](suada_core::event::ContextTraceEvent).
    pub const fn max_token_budget(mut self, budget: NonZeroU64) -> Self {
        self.token_budget = Some(budget);
        self
    }

    /// Folds the turns the history window drops into a running summary;
    /// see [`Compactor`]. Without a
    /// [`history_window`](Self::history_window), a window of 100 messages
    /// applies.
    pub fn compactor(mut self, compactor: Compactor) -> Self {
        self.compactor = Some(compactor);
        self
    }

    /// Adds text computed at call time to each request; see
    /// [`DynamicContext`].
    pub fn dynamic_context(mut self, context: impl DynamicContext + 'static) -> Self {
        self.dynamic = Some(Box::new(context));
        self
    }

    /// Where each request asks for prompt-cache breakpoints; see
    /// [`PromptCache`]. Default [`PromptCache::Conversation`]. Providers
    /// without a prompt cache ignore it; the stored history is not marked.
    pub const fn prompt_cache(mut self, cache: PromptCache) -> Self {
        self.prompt_cache = cache;
        self
    }

    /// Prices the agent's model calls at `pricing`, so a run's
    /// [`RunCostEvent`](suada_core::event::RunCostEvent) reports dollars,
    /// labelled with `model`. A call whose provider reported what it billed
    /// ([`TokenUsage::cost_usd`](suada_core::TokenUsage::cost_usd)) counts
    /// that instead. Without pricing, a run reports its cost only when a
    /// provider billed something or the compactor is priced.
    ///
    /// The event comes before the run's last event, `done` or the error,
    /// whatever ended it. Usage of every model call the run made counts,
    /// critique rounds and the compactor's included (see
    /// [`Compactor::with_pricing`] for a summarizer on another model).
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use suada_agent::{Agent, ModelPricing};
    /// # use suada_history::InMemorySessions;
    /// # use suada_llm::fake::ScriptedProvider;
    /// # let llm = Arc::new(ScriptedProvider::new([]));
    /// # let sessions = Arc::new(InMemorySessions::new());
    /// let agent = Agent::builder(llm, sessions)
    ///     .pricing("claude-sonnet-4-5", ModelPricing::new(3.0, 15.0))
    ///     .build();
    /// ```
    pub fn pricing(mut self, model: impl Into<String>, pricing: ModelPricing) -> Self {
        self.spending.pricing = Some((model.into(), pricing));
        self
    }

    /// Records every model call's spend in `tracker`, under the run's
    /// session key, and stops the session's runs once it reaches the
    /// tracker's limit; see [`BudgetTracker`]. Dollars are resolved as for
    /// [`pricing`](Self::pricing). This caps what a session spends across
    /// calls; [`max_token_budget`](Self::max_token_budget) bounds the size
    /// of one request.
    pub fn budget(mut self, tracker: Arc<BudgetTracker>) -> Self {
        self.spending.budget = Some(tracker);
        self
    }

    /// Asks every call to the agent's model (main calls, retries, critique
    /// rounds, so they share the main calls' prompt cache) to reason for
    /// about `tokens` before it answers; the compactor's summaries, perhaps
    /// on another model, go without. Providers map it to their own setting (Anthropic: an effort
    /// level on current models, a `budget_tokens` cap on older ones; see
    /// [`GenerateRequest::thinking_budget`](suada_core::GenerateRequest::thinking_budget));
    /// those without one ignore it. Off by default.
    pub const fn thinking_budget(mut self, tokens: NonZeroU32) -> Self {
        self.thinking_budget = Some(tokens);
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
        if self.spending.pricing.is_none()
            && let Some(BudgetLimit::Usd(_)) = self.spending.budget.as_ref().and_then(|b| b.limit())
        {
            tracing::warn!(
                "agent: a dollar budget without pricing counts only provider-billed calls; set AgentBuilder::pricing"
            );
        }
        // The tool definitions ride on every request.
        let token_budget = self.token_budget.map(|budget| {
            let tools = tool_tokens(self.tools.specs());
            NonZeroU64::new(budget.get().saturating_sub(tools)).unwrap_or(NonZeroU64::MIN)
        });
        Agent {
            inner: Arc::new(Inner {
                llm: self.llm,
                sessions: self.sessions,
                chaining_hint: self.chaining_hint && self.tools.len() >= 2,
                tools: self.tools,
                max_iters: self.max_iters,
                limits: self.limits,
                retry: self.retry,
                error_formatter: self.error_formatter,
                reflection: self.reflection,
                loop_policy: self.loop_policy,
                session_locks: SessionLocks::default(),
                context: ContextConfig {
                    policy: Policy {
                        // A compactor alone still bounds the request.
                        window: self
                            .history_window
                            .or_else(|| self.compactor.as_ref().map(|_| DEFAULT_COMPACTION_WINDOW)),
                        token_budget,
                    },
                    prompt_cache: self.prompt_cache,
                    dynamic: self.dynamic,
                    compactor: self.compactor,
                },
                spending: self.spending,
                thinking_budget: self.thinking_budget,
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
            .field("limits", &self.limits)
            .field("retry", &self.retry)
            .field("chaining_hint", &self.chaining_hint)
            .field("tool_error_formatter", &self.error_formatter.is_some())
            .field("reflection", &self.reflection)
            .field("loop_policy", &self.loop_policy)
            .field("history_window", &self.history_window)
            .field("token_budget", &self.token_budget)
            .field("prompt_cache", &self.prompt_cache)
            .field("dynamic_context", &self.dynamic.is_some())
            .field("compactor", &self.compactor)
            .field("spending", &self.spending)
            .field("thinking_budget", &self.thinking_budget)
            .field("emit_thoughts", &self.emit_thoughts)
            .finish_non_exhaustive()
    }
}
