//! Phase 4a–4g gate: the agent loop streams the same events, sends the
//! same requests and stores the same history as the Go reference's
//! `AgentLoop`, including concurrent tool waves, call caps, speculative
//! tool execution, model-call retry, tool chaining through `<output_of:>`
//! references, partial-success (degraded) results, a custom tool-error
//! formatter, the loop detector, self-critique rounds with a scorer, and
//! request derivation: trimming, the token budget, the history window,
//! compaction (the summarizer's requests compared too), dynamic context,
//! the system cache breakpoint, the run-cost rollup, the token budget and
//! the thinking budget each request carries, the permission policy, the
//! approval gate (deferred approvals and resume included), continue,
//! regenerate and plan mode.
//!
//! Every case runs three times: on the scripted model, and with the same
//! turns served over HTTP to `suada_openai::OpenAi` through each of its two
//! APIs (the Phase 5 gate), so the loop is checked on a real provider too.
//!
//! Each fixture case is data (script, tools, seed, inputs, knobs), so this
//! test builds the Rust setup from it rather than restating it. It runs on
//! a paused tokio clock: tools that wait for each other or sleep do so in
//! virtual time, and a wait that would deadlock times out and fails the
//! case. Correlation IDs are labelled after the call they answered
//! (`corr-<tool_call_id>`), and in cases with concurrent waves each run of
//! wave events is sorted, as the harness does. Ten documented
//! differences are handled before comparing:
//! - At the per-run tool-call cap Go ends the run with an error; Rust asks
//!   the model once more with tools forbidden and the tool-budget hint, and
//!   stores the answer. The harness scripts that closing turn (Go never
//!   plays it), so everything up to the cap is compared with Go as is and
//!   the closing call is checked against the script (see `closing_call`).
//! - Go reports an unknown tool with a non-terminal `error` event; Rust
//!   keeps `error` terminal and reports it as a `thought` with the same text.
//! - Error messages carry the whole chain in both, but the provider and
//!   store layers word their own errors, so a terminal error must match
//!   Go's agent layer at the start and Go's root cause at the end. The
//!   retry thought quotes the model-call error the same way.
//! - v0.48.0 emits `degraded` and `run_cost` after the terminal event,
//!   from defers; v0.49.0 emits them just before it, as Rust does. The
//!   harness records v0.49.0's order, so nothing is mapped here.
//! - When the loop detector stops a run, Go discards the result of the call
//!   that tripped it and records it as never run; Rust keeps it, as Go's
//!   own comment intends (see `loop_kill`). The fixture's kill cases have
//!   one call per wave, so the tripping call is the one Go aborted.
//! - A failed self-critique round's thought quotes the model-call error as
//!   a chain ending in Go's error, like the retry thought. So does a failed
//!   compaction's `compacted` event.
//! - A run's cost in dollars is compared to a relative 1e-12: Go on arm64
//!   fuses each call's multiply-add, so the last bit is platform-specific.
//! - Go reports a spent token budget (an agent-layer error from a
//!   `BeforeLLMHook`) wrapped as a failed model call, though no call was
//!   made; Rust ends with the budget error itself, Go's inner message.
//! - Go refuses a resume, continue or regenerate it cannot do before
//!   returning a stream; Rust checks under the session lock, inside the
//!   stream, and ends it with the error as its only event.
//! - A regenerate that cuts back to the system prompt announces
//!   `session_created` in Go; Rust does not, the session is not new.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

#[path = "support/http.rs"]
mod http;
#[path = "support/openai_wire.rs"]
mod openai_wire;

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{StreamExt as _, stream};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;
use suada_agent::{
    Agent, ApprovalRequest, BudgetLimit, BudgetTracker, Candidate, Compactor, Consolidator,
    Decision, FirePolicy, HookError, LlmCall, MemoryConfig, ModelPricing, PermissionRules,
    PlanProposal, PromptCache, Reflection, RetryPolicy, RunStart, ScoreError, ToolCallInfo,
    ToolErrorContext, generate_json,
};
use suada_conformance::{fixtures_root, load_dir, normalize};
use suada_core::event::Event;
use suada_core::memory::{Note, NoteQuery, NoteStore};
use suada_core::{
    BoxFuture, BoxStream, Delta, Embedder, GenerateRequest, LlmError, LlmProvider, Message,
    SessionError, SessionManager, StructuredOutput, TokenUsage, ToolCall,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_memory::InMemoryNotes;
use suada_openai::Api;
use suada_tools::{
    Degradation, Registry, Selector, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput,
    ToolSchema,
};
use tokio::sync::watch;

const SESSION: &str = "s-1";

/// Bounds every wait a case sets up, like the harness's `syncTimeout`.
const SYNC_TIMEOUT: Duration = Duration::from_secs(5);

/// Rust's text for the closing call after the per-run tool-call cap.
const TOOL_BUDGET_NOTICE: &str = "System: Tool-call budget for this run is used up; asking the agent for a final answer without tools.";
const TOOL_BUDGET_HINT: &str = "[tool-budget] The tool-call budget for this run is used up, so no more tools can run. Write the final answer to the user now, using only the conversation and the tool results above. If part of the request is unfinished, say so plainly and say what is missing. Do not claim work that did not happen, do not invent results, and do not ask to call a tool.";
const TOOL_CAP_ERROR: &str = "agent: cumulative tool-call cap exceeded";

/// Go's error when the loop detector stops a run, and the result it
/// records for the call that tripped it.
const LOOP_ERROR: &str = "agent: infinite loop detected";
const LOOP_ABORTED: &str = "tools: not executed — the turn was aborted mid-wave after a repeated-call loop was detected; do not repeat the same call.";

/// The events a tool wave emits per call; runs of them are sorted in
/// cases with concurrent waves.
const WAVE_EVENTS: [&str; 4] = ["tool_call", "thought", "action_required", "tool_progress"];

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    max_iters: u32,
    seed: Option<Vec<Message>>,
    script: Option<Vec<TurnSpec>>,
    tools: Option<Vec<ToolSpec>>,
    save_error: Option<String>,
    inputs: Option<Vec<String>>,
    runs: Vec<Run>,
    #[serde(default)]
    max_tool_calls_per_turn: usize,
    max_parallel_tool_calls: Option<usize>,
    #[serde(default)]
    max_tool_calls_per_session: u32,
    #[serde(default)]
    speculative_tools: bool,
    #[serde(default)]
    unordered_waves: bool,
    #[serde(flatten)]
    resilience: Resilience,
    #[serde(flatten)]
    context: ContextKnobs,
    #[serde(flatten)]
    spending: SpendKnobs,
    #[serde(flatten)]
    control: ControlKnobs,
    #[serde(flatten)]
    extras: ExtraKnobs,
}

/// The Phase 4h knobs of a case.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ExtraKnobs {
    hooks: Option<HookSpec>,
    memory: Option<MemorySpec>,
    selector: Option<SelectorSpec>,
}

#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default)]
struct HookSpec {
    reject_run: String,
    record: bool,
    tool_result: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct NoteSpec {
    key: String,
    content: String,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct MemorySpec {
    notes: Vec<NoteSpec>,
    seed_scope: String,
    scope: String,
    token_budget: u32,
    max_notes: usize,
    consolidator: Option<ConsolidatorSpec>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ConsolidatorSpec {
    script: Vec<TurnSpec>,
    max_notes: usize,
    min_messages: usize,
    prompt: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SelectorSpec {
    top_k: usize,
    pinned: Vec<String>,
    fail: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct ToolResultRecord {
    tool: String,
    args: String,
    #[serde(default)]
    result: String,
    #[serde(default)]
    error: String,
}

/// The Phase 4g knobs of a case.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ControlKnobs {
    permissions: Option<PermissionSpec>,
    approvals: Option<Vec<String>>,
    approval_timeout_ms: u64,
    defer_approvals: bool,
    plan_mode: bool,
    plan_approvals: Option<Vec<String>>,
    actions: Option<Vec<ActionSpec>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PermissionSpec {
    allow: Vec<String>,
    deny: Vec<String>,
    confirm: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ActionSpec {
    kind: String,
    #[serde(default)]
    input: String,
    #[serde(default)]
    decisions: HashMap<String, bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct AskRecord {
    tool: String,
    args: String,
}

/// The harness's scripted approvals: each prompt takes the next answer
/// ("approve", "deny", or "wait", which never answers) and is recorded;
/// a prompt past the script is denied.
#[derive(Default)]
struct Approvals {
    answers: Mutex<std::collections::VecDeque<String>>,
    asked: Mutex<Vec<AskRecord>>,
}

impl Approvals {
    fn next(&self, tool: &str, args: &str) -> String {
        self.asked.lock().unwrap().push(AskRecord {
            tool: tool.to_owned(),
            args: args.to_owned(),
        });
        self.answers
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| "deny".to_owned())
    }

    async fn decide(answer: String) -> Decision {
        match answer.as_str() {
            "approve" => Decision::Approve,
            "wait" => std::future::pending().await,
            _ => Decision::Deny,
        }
    }
}

/// The Phase 4f knobs of a case.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SpendKnobs {
    pricing: Option<PricingSpec>,
    token_budget: u64,
    thinking_budget: u32,
}

#[derive(Debug, Deserialize)]
struct PricingSpec {
    model: String,
    input: f64,
    output: f64,
}

/// The Phase 4e knobs of a case.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ContextKnobs {
    max_token_budget: u64,
    history_window: usize,
    compactor: Option<CompactorSpec>,
    dynamic_context: String,
    auto_cache_system: bool,
}

#[derive(Debug, Deserialize)]
struct CompactorSpec {
    script: Vec<TurnSpec>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    max_summary_runes: usize,
}

/// The Phase 4c and 4d knobs of a case.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Resilience {
    retry: Option<RetrySpec>,
    chaining_hint: bool,
    custom_error_hint: bool,
    reflect: u32,
    reflect_prompt: String,
    scores: Option<HashMap<String, f64>>,
}

#[derive(Debug, Deserialize)]
struct RetrySpec {
    max_retries: u32,
    base_delay_ms: u64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TurnSpec {
    content: String,
    tool_calls: Vec<CallSpec>,
    usage: Option<TokenUsage>,
    error: String,
    await_tool: String,
}

#[derive(Debug, Deserialize)]
struct CallSpec {
    id: String,
    name: String,
    args: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ToolSpec {
    name: String,
    #[serde(default)]
    result: String,
    #[serde(default)]
    error: String,
    #[serde(default)]
    inline: bool,
    #[serde(default)]
    requires_confirmation: bool,
    #[serde(default)]
    rendezvous: usize,
    #[serde(default)]
    delay_ms: u64,
    #[serde(default)]
    echo: bool,
    degraded: Option<DegradedSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct DegradedSpec {
    reason: String,
    #[serde(default)]
    artifacts: Vec<String>,
    #[serde(default)]
    unreliable: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct Run {
    events: Vec<Value>,
    requests: Vec<Vec<Value>>,
    history: Vec<Value>,
    #[serde(default)]
    peak_in_flight: usize,
    #[serde(default)]
    compactor_requests: Vec<Vec<Value>>,
    #[serde(default)]
    thinking_budgets: Vec<u32>,
    #[serde(default)]
    asked: Vec<AskRecord>,
    start_error: Option<String>,
    pending: Option<Vec<String>>,
    plan_mode: Option<bool>,
    #[serde(default)]
    hook_runs: Vec<String>,
    #[serde(default)]
    hook_llm_calls: usize,
    #[serde(default)]
    hook_events: Vec<String>,
    #[serde(default)]
    hook_tool_results: Vec<ToolResultRecord>,
    #[serde(default)]
    consolidated: Vec<Value>,
    #[serde(default)]
    tool_lists: Vec<Vec<String>>,
    #[serde(default)]
    notes: Vec<NoteSpec>,
    #[serde(default)]
    consolidator_requests: Vec<Vec<Value>>,
}

/// How a case's scripted turns reach the agent.
#[derive(Debug, Clone, Copy)]
enum Via {
    /// As deltas, from the scripted provider.
    Script,
    /// As server-sent events, through `suada_openai::OpenAi`.
    OpenAi(Api),
}

impl Via {
    const ALL: [Self; 3] = [
        Self::Script,
        Self::OpenAi(Api::Responses),
        Self::OpenAi(Api::ChatCompletions),
    ];

    fn model<'t>(
        self,
        turns: impl IntoIterator<Item = &'t TurnSpec>,
        state: &Arc<CaseState>,
    ) -> Box<dyn LlmProvider> {
        match self {
            Self::Script => {
                let turns = turns.into_iter().map(|t| t.to_turn(state));
                Box::new(ScriptedProvider::new(turns))
            }
            Self::OpenAi(api) => {
                let turns = turns.into_iter().map(|t| WireTurn {
                    reply: openai_wire::reply(
                        api,
                        &openai_wire::Scripted {
                            text: &t.content,
                            calls: t
                                .tool_calls
                                .iter()
                                .map(|c| (c.id.as_str(), c.name.as_str(), c.args.as_str()))
                                .collect(),
                            usage: t.usage,
                            error: &t.error,
                        },
                    ),
                    await_tool: t.await_tool.clone(),
                });
                Box::new(WireModel {
                    api,
                    turns: Mutex::new(turns.collect()),
                    state: Arc::clone(state),
                })
            }
        }
    }
}

/// One scripted turn as the HTTP reply that carries it.
struct WireTurn {
    reply: Value,
    await_tool: String,
}

/// The `OpenAI` adapter, answered by a server that plays the script and
/// rejects a request the API would reject.
///
/// The exchange runs in real time, off the test's paused clock, and its
/// deltas are then played on it; `await_tool` holds them after the calls,
/// where a server would hold the stream. That the adapter yields each call
/// before the stream ends is checked by its own tests.
struct WireModel {
    api: Api,
    turns: Mutex<std::collections::VecDeque<WireTurn>>,
    state: Arc<CaseState>,
}

impl LlmProvider for WireModel {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        let turn = self.turns.lock().unwrap().pop_front();
        let turn = turn.unwrap_or_else(|| panic!("the script ran out"));
        let reply = async move {
            let items = openai_wire::exchange(self.api, turn.reply, req).await;
            let mut head = items;
            let answer = |i: &_| matches!(i, Ok(Delta::Text(_) | Delta::ToolCall(_)));
            let end = head.iter().position(|i| !answer(i)).unwrap_or(head.len());
            let tail = head.split_off(end);
            let wait = self.state.started(turn.await_tool);
            stream::iter(head)
                .chain(stream::once(wait).filter_map(std::future::ready))
                .chain(stream::iter(tail))
        };
        Box::pin(stream::once(reply).flatten())
    }
}

impl TurnSpec {
    /// Plays the turn as a streaming provider does: text, then each tool
    /// call as it completes, then (once `await_tool` has started, if set)
    /// the usage. A failing turn streams its text, if any, then fails.
    fn to_turn(&self, state: &Arc<CaseState>) -> Turn {
        if !self.error.is_empty() {
            let text = self.error.clone();
            if self.content.is_empty() {
                return Turn::fail(move || transport(text.clone()));
            }
            let content = self.content.clone();
            return Turn::func(move |_| {
                let items = [
                    Ok(Delta::Text(content.clone())),
                    Err(transport(text.clone())),
                ];
                Box::pin(stream::iter(items))
            });
        }
        let mut head = Vec::new();
        if !self.content.is_empty() {
            head.push(Delta::Text(self.content.clone()));
        }
        head.extend(
            self.tool_calls
                .iter()
                .map(|c| Delta::ToolCall(ToolCall::new(&c.id, &c.name, &c.args))),
        );
        let usage = self.usage;
        if self.await_tool.is_empty() {
            head.extend(usage.map(Delta::Usage));
            return Turn::deltas(head);
        }
        let await_tool = self.await_tool.clone();
        let state = Arc::clone(state);
        Turn::func(move |_| {
            let state = Arc::clone(&state);
            let tool = await_tool.clone();
            let wait = async move { state.started(tool).await };
            let head = stream::iter(head.clone().into_iter().map(Ok));
            let wait = stream::once(wait).filter_map(std::future::ready);
            let tail = stream::iter(usage.map(|u| Ok(Delta::Usage(u))));
            Box::pin(head.chain(wait).chain(tail))
        })
    }
}

fn transport(text: String) -> LlmError {
    LlmError::Transport {
        provider: "llmfake".into(),
        source: text.into(),
    }
}

/// What a case's tools and turns share, like the harness's `caseState`.
#[derive(Default)]
struct CaseState {
    signals: Mutex<HashMap<String, Arc<watch::Sender<bool>>>>,
    meetings: Mutex<HashMap<String, Arc<watch::Sender<usize>>>>,
    /// Calls in flight and the peak since the last take.
    flight: Mutex<(usize, usize)>,
}

impl CaseState {
    fn signal(&self, tool: &str) -> Arc<watch::Sender<bool>> {
        let mut signals = self.signals.lock().unwrap();
        let tx = signals
            .entry(tool.to_owned())
            .or_insert_with(|| Arc::new(watch::Sender::new(false)));
        Arc::clone(tx)
    }

    /// Waits for `tool` to start (none named: not at all); the item to
    /// stream if it does not.
    async fn started(&self, tool: String) -> Option<Result<Delta, LlmError>> {
        if tool.is_empty() {
            return None;
        }
        let mut started = self.signal(&tool).subscribe();
        match tokio::time::timeout(SYNC_TIMEOUT, started.wait_for(|s| *s)).await {
            Ok(Ok(_)) => None,
            _ => Some(Err(transport(format!(
                "tool {tool} did not start while the response streamed"
            )))),
        }
    }

    async fn meet(&self, tool: &str, n: usize) -> Result<(), ToolError> {
        let tx = {
            let mut meetings = self.meetings.lock().unwrap();
            let tx = meetings
                .entry(tool.to_owned())
                .or_insert_with(|| Arc::new(watch::Sender::new(0)));
            Arc::clone(tx)
        };
        tx.send_modify(|arrived| *arrived += 1);
        let mut rx = tx.subscribe();
        match tokio::time::timeout(SYNC_TIMEOUT, rx.wait_for(|&a| a >= n)).await {
            Ok(Ok(_)) => Ok(()),
            _ => Err(ToolError::other(
                "rendezvous timed out: the calls did not run concurrently",
            )),
        }
    }

    async fn hold(&self, delay: Duration) {
        {
            let mut flight = self.flight.lock().unwrap();
            flight.0 += 1;
            flight.1 = flight.1.max(flight.0);
        }
        tokio::time::sleep(delay).await;
        self.flight.lock().unwrap().0 -= 1;
    }

    fn take_peak(&self) -> usize {
        std::mem::take(&mut self.flight.lock().unwrap().1)
    }
}

/// The harness's stub tool: fixed result or error, optionally echoing its
/// arguments, meeting its siblings or sleeping first.
struct StubTool {
    spec: ToolSpec,
    descriptor: ToolDescriptor,
    state: Arc<CaseState>,
}

impl StubTool {
    fn new(spec: &ToolSpec, state: &Arc<CaseState>) -> Self {
        let descriptor = ToolDescriptor::new(&spec.name, "stub tool", ToolSchema::object())
            .with_inline(spec.inline)
            .with_confirmation(spec.requires_confirmation)
            // Go speculates any tool without confirmation; the stubs have
            // no side effects, so marking them read-only matches it.
            .with_read_only(true);
        Self {
            spec: spec.clone(),
            descriptor,
            state: Arc::clone(state),
        }
    }

    async fn execute(&self, args: &str) -> Result<ToolOutput, ToolError> {
        let spec = &self.spec;
        self.state.signal(&spec.name).send_replace(true);
        if spec.rendezvous > 0 {
            self.state.meet(&spec.name, spec.rendezvous).await?;
        }
        if spec.delay_ms > 0 {
            self.state.hold(Duration::from_millis(spec.delay_ms)).await;
        }
        if !spec.error.is_empty() {
            return Err(ToolError::other(spec.error.clone()));
        }
        let mut output = if spec.echo {
            ToolOutput::text(format!("{}:{args}", spec.result))
        } else {
            ToolOutput::text(spec.result.clone())
        };
        if let Some(d) = &spec.degraded {
            let mut degradation = Degradation::new(&d.reason);
            degradation.artifacts.clone_from(&d.artifacts);
            degradation.unreliable.clone_from(&d.unreliable);
            output = output.with_degradation(degradation);
        }
        Ok(output)
    }
}

impl Tool for StubTool {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(self.execute(args.get()))
    }
}

/// Keeps a copy of every message list it is sent, and the thinking
/// budget each request carried.
struct Recording {
    inner: Box<dyn LlmProvider>,
    sent: Mutex<Vec<Vec<Message>>>,
    thinking: Mutex<Vec<u32>>,
    /// The tool names each request offered, sorted (Go's registry lists
    /// them by name).
    tools: Mutex<Vec<Vec<String>>>,
    /// The structured output each request asked for.
    outputs: Mutex<Vec<Option<Value>>>,
}

impl Recording {
    fn new(inner: impl LlmProvider + 'static) -> Self {
        Self {
            inner: Box::new(inner),
            sent: Mutex::new(Vec::new()),
            thinking: Mutex::new(Vec::new()),
            tools: Mutex::new(Vec::new()),
            outputs: Mutex::new(Vec::new()),
        }
    }

    /// The thinking budget of each request since the last call, or none
    /// when no request carried one (as the harness records it).
    fn take_thinking(&self) -> Vec<u32> {
        let budgets = std::mem::take(&mut *self.thinking.lock().unwrap());
        if budgets.iter().all(|&b| b == 0) {
            return Vec::new();
        }
        budgets
    }
}

impl LlmProvider for Recording {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.sent.lock().unwrap().push(req.messages.to_vec());
        let budget = req.thinking_budget.map_or(0, NonZeroU32::get);
        self.thinking.lock().unwrap().push(budget);
        let mut names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
        names.sort();
        self.tools.lock().unwrap().push(names);
        let output = req.structured_output.map(|so| {
            let mut out = serde_json::json!({
                "name": so.name,
                "strict": so.strict,
                "schema": serde_json::from_str::<Value>(so.schema.get()).unwrap(),
            });
            if let Some(d) = &so.description {
                out["description"] = Value::from(d.clone());
            }
            out
        });
        self.outputs.lock().unwrap().push(output);
        self.inner.stream(req)
    }
}

/// Reads from a store but fails every save, like Go's
/// `historyfake.SessionManager.SaveErr`.
struct FailingSaves {
    inner: InMemorySessions,
    error: String,
}

impl SessionManager for FailingSaves {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        self.inner.history(key)
    }

    fn save_history<'a>(
        &'a self,
        _: &'a str,
        _: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        let err = SessionError::Storage {
            backend: "failing".into(),
            source: self.error.clone().into(),
        };
        Box::pin(std::future::ready(Err(err)))
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<
        'a,
        Result<std::collections::BTreeMap<String, suada_core::AsyncTask>, SessionError>,
    > {
        self.inner.async_tasks(key)
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a std::collections::BTreeMap<String, suada_core::AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.save_async_tasks(key, tasks)
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.delete(key)
    }
}

/// Labels each correlation ID after the call it answered,
/// `corr-<tool_call_id>`, as the harness does; an ID that never reached
/// history becomes `corr-unrecorded`. Also maps approval IDs, which the
/// pinned Go does not have, back to the calls' own.
#[derive(Default)]
struct Correlation {
    labels: HashMap<String, String>,
    /// Call ID by approval ID.
    approvals: HashMap<String, String>,
}

impl Correlation {
    fn learn(&mut self, history: &[Value]) {
        for msg in history {
            if let (Some(corr), Some(call)) =
                (msg["correlation_id"].as_str(), msg["tool_call_id"].as_str())
            {
                self.labels.insert(corr.to_owned(), format!("corr-{call}"));
            }
            for call in msg["tool_calls"].as_array().into_iter().flatten() {
                if let Some(key) = call["approval_id"].as_str() {
                    let id = call["id"].as_str().unwrap().to_owned();
                    self.approvals.insert(key.to_owned(), id);
                }
            }
        }
    }

    /// The call `key` approves; `key` itself for a call without one.
    fn call_of(&self, key: &str) -> String {
        self.approvals.get(key).map_or(key, |id| id).to_owned()
    }

    /// `action`, its decisions keyed by approval ID.
    fn keyed(&self, action: &ActionSpec) -> ActionSpec {
        let mut action = action.clone();
        action.decisions = action
            .decisions
            .into_iter()
            .map(|(id, ok)| {
                let key = self.approvals.iter().find(|(_, call)| **call == id);
                (key.map_or(id, |(key, _)| key.clone()), ok)
            })
            .collect();
        action
    }

    fn label(&self, id: &mut Value) {
        let Some(raw) = id.as_str() else { return };
        let label = self
            .labels
            .get(raw)
            .cloned()
            .unwrap_or_else(|| "corr-unrecorded".to_owned());
        *id = Value::String(label);
    }

    fn event(&self, ev: &mut Value) {
        let key = match ev["type"].as_str() {
            Some("tool_call") => "id",
            Some("tool_progress") => "tool_call_id",
            Some("action_required") => {
                if let Some(key) = ev["payload"]["id"].as_str() {
                    // A call of this process waits under its approval ID.
                    let own = self.approvals.values().any(|call| call == key);
                    assert!(!own, "a waiting call is named by the model's ID: {key}");
                    ev["payload"]["id"] = self.call_of(key).into();
                }
                return;
            }
            Some("context_trace") => {
                let changes = ev["payload"]["changes"].as_array_mut();
                for change in changes.into_iter().flatten() {
                    if let Some(id) = change.get_mut("correlation_id") {
                        self.label(id);
                    }
                }
                return;
            }
            _ => return,
        };
        self.label(&mut ev["payload"][key]);
    }

    fn history(&self, msgs: &mut [Value]) {
        for msg in msgs {
            if let Some(id) = msg.get_mut("correlation_id") {
                self.label(id);
            }
            let calls = msg.get_mut("tool_calls").and_then(Value::as_array_mut);
            for call in calls.into_iter().flatten() {
                call.as_object_mut().unwrap().remove("approval_id");
            }
        }
    }
}

/// Sorts each maximal run of wave events, so concurrent calls compare
/// whatever order they announced and finished in.
fn sort_wave_events(events: &mut [Value]) {
    let is_wave = |e: &Value| e["type"].as_str().is_some_and(|t| WAVE_EVENTS.contains(&t));
    let mut i = 0;
    while i < events.len() {
        let len = events[i..].iter().take_while(|e| is_wave(e)).count();
        events[i..i + len].sort_by_cached_key(Value::to_string);
        i += len.max(1);
    }
}

/// `msgs` as the fixtures write them. The state `OpenAi` keeps with a reply
/// is left out: the scripted Go model has none (the adapter's own tests
/// check it, and [`openai_wire`] that the API would take it back).
fn values(msgs: &[Message]) -> Vec<Value> {
    msgs.iter()
        .map(|m| {
            let mut v = serde_json::to_value(m).unwrap();
            if m.provider_state
                .as_ref()
                .is_some_and(|s| s.provider == "openai")
            {
                v.as_object_mut().unwrap().remove("provider_state");
            }
            normalize(&mut v);
            v
        })
        .collect()
}

fn normalized(mut values: Vec<Value>) -> Vec<Value> {
    values.iter_mut().for_each(normalize);
    values
}

/// Checks a terminal error message: same agent layer and root cause as Go,
/// with any provider or store layers in between.
fn assert_error_message(want: &str, got: &str, label: &str) {
    // Go wraps a hook's agent-layer rejection (the spent token budget) as
    // a failed model call; Rust reports the rejection itself.
    if let Some(inner) = want.strip_prefix("agent: LLM generation failed: ")
        && inner.starts_with("agent: ")
    {
        assert_eq!(got, inner, "{label}: error");
        return;
    }
    match want
        .strip_prefix("agent: ")
        .and_then(|rest| rest.split_once(": "))
    {
        Some((layer, cause)) => {
            let head = format!("agent: {layer}: ");
            let tail = format!(": {cause}");
            assert!(
                got.starts_with(&head) && got.ends_with(&tail),
                "{label}: error {got:?} does not wrap {want:?}"
            );
        }
        None => assert_eq!(got, want, "{label}: error"),
    }
}

/// Checks a failed self-critique round's thought: Go's text, with the
/// model-call error quoted as a chain that ends in Go's error.
fn assert_reflect_thought(want: &str, got: &str, label: &str) -> bool {
    let split = |s: &str| -> Option<(String, String)> {
        let rest = s.strip_prefix("Self-critique aborted: agent: reflect round ")?;
        let (round, cause) = rest.split_once(": ")?;
        Some((round.to_owned(), cause.to_owned()))
    };
    let Some((want_round, want_cause)) = split(want) else {
        return false;
    };
    let (got_round, got_cause) = split(got).unwrap_or_else(|| panic!("{label}: {got:?}"));
    assert_eq!(got_round, want_round, "{label}: reflect round");
    assert!(
        got_cause == want_cause || got_cause.ends_with(&format!(": {want_cause}")),
        "{label}: reflect cause {got_cause:?} does not wrap {want_cause:?}"
    );
    true
}

/// Checks a retry thought: Go's text, with the model-call error quoted
/// as a chain that ends in Go's error.
fn assert_retry_thought(want: &str, got: &str, label: &str) -> bool {
    let split = |s: &str| -> Option<(String, String)> {
        let rest = s.strip_prefix("LLM error (")?;
        let (cause, tail) = rest.rsplit_once("). Retrying in ")?;
        Some((cause.to_owned(), tail.to_owned()))
    };
    let Some((want_cause, want_tail)) = split(want) else {
        return false;
    };
    let (got_cause, got_tail) = split(got).unwrap_or_else(|| panic!("{label}: {got:?}"));
    assert_eq!(got_tail, want_tail, "{label}: retry thought");
    assert!(
        got_cause.ends_with(&format!(": {want_cause}")),
        "{label}: retry cause {got_cause:?} does not wrap {want_cause:?}"
    );
    true
}

/// Checks a run-cost event: dollars to a relative 1e-12 (Go fuses each
/// call's multiply-add on arm64, so the last bit differs by platform),
/// everything else exactly.
fn assert_run_cost(want: &Value, got: &Value, label: &str) {
    let (mut w, mut g) = (want.clone(), got.clone());
    let usd = |v: &mut Value| v["payload"]["usd"].take().as_f64().unwrap();
    let (w_usd, g_usd) = (usd(&mut w), usd(&mut g));
    assert!(
        (w_usd - g_usd).abs() <= w_usd.abs() * 1e-12,
        "{label}: usd {g_usd} vs {w_usd}"
    );
    assert_eq!(g, w, "{label}");
}

fn assert_events(want: &[Value], got: &[Value], label: &str) {
    let types = |evs: &[Value]| -> Vec<String> {
        evs.iter()
            .map(|e| e["type"].as_str().unwrap().to_owned())
            .collect()
    };
    let mut expected: Vec<Value> = want.to_vec();
    let last = expected.len().saturating_sub(1);
    for (i, ev) in expected.iter_mut().enumerate() {
        if ev["type"] == "error" && i != last {
            let message = ev["payload"]["message"].clone();
            *ev = serde_json::json!({"type": "thought", "payload": {"message": message}});
        }
    }
    assert_eq!(types(got), types(&expected), "{label}: event types");
    for (i, (w, g)) in expected.iter().zip(got).enumerate() {
        let text = |v: &Value| {
            v["payload"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };
        let at = format!("{label}: event {i}");
        if w["type"] == "error" {
            assert_error_message(&text(w), &text(g), &at);
        } else if w["type"] == "compacted" && w["payload"]["error"].is_string() {
            let (mut w, mut g) = (w.clone(), g.clone());
            let error = |v: &mut Value| {
                v["payload"]["error"]
                    .take()
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
            };
            assert_error_message(&error(&mut w), &error(&mut g), &at);
            assert_eq!(g, w, "{at}");
        } else if w["type"] == "run_cost" {
            assert_run_cost(w, g, &at);
        } else if w["type"] == "thought"
            && (assert_retry_thought(&text(w), &text(g), &at)
                || assert_reflect_thought(&text(w), &text(g), &at)
                || assert_selector_thought(&text(w), &text(g), &at))
        {
        } else {
            assert_eq!(g, w, "{label}: event {i}");
        }
    }
}

/// What Rust records where Go stopped at the per-run tool-call cap: the
/// error gives way to the closing call, which plays `turn` (the next
/// scripted turn) and is sent Go's final history plus the tool-budget hint.
fn closing_call(want: &Run, turn: Option<&TurnSpec>) -> Run {
    let mut want = want.clone();
    let stopped_at_cap = want.events.last().is_some_and(|e| {
        e["type"] == "error"
            && e["payload"]["message"]
                .as_str()
                .is_some_and(|m| m.starts_with(TOOL_CAP_ERROR))
    });
    let Some(turn) = turn.filter(|_| stopped_at_cap) else {
        return want;
    };
    want.events.pop();
    let thought =
        serde_json::json!({"type": "thought", "payload": {"message": TOOL_BUDGET_NOTICE}});
    want.events.push(thought);
    want.events
        .push(serde_json::json!({"type": "content", "payload": {"text": turn.content}}));
    if let Some(usage) = turn.usage {
        want.events
            .push(serde_json::json!({"type": "usage", "payload": {"usage": usage}}));
    }
    want.events
        .push(serde_json::json!({"type": "done", "payload": {}}));
    let mut request = want.history.clone();
    request.push(serde_json::json!({"role": "system", "content": TOOL_BUDGET_HINT}));
    want.requests.push(request);
    want.history
        .push(serde_json::json!({"role": "assistant", "content": turn.content}));
    want
}

/// What Rust records where the loop detector stopped a Go run: the call
/// that tripped it keeps its result (the stub's), with its correlation ID,
/// where Go recorded it as never run and never labelled its dispatch.
fn loop_kill(want: &Run, case: &Case) -> Run {
    let mut want = want.clone();
    let killed = want.events.last().is_some_and(|e| {
        e["type"] == "error"
            && e["payload"]["message"]
                .as_str()
                .is_some_and(|m| m.starts_with(LOOP_ERROR))
    });
    if !killed {
        return want;
    }
    let calls: Vec<Value> = want
        .history
        .iter()
        .flat_map(|m| m["tool_calls"].as_array().cloned().unwrap_or_default())
        .collect();
    let aborted = want
        .history
        .iter_mut()
        .find(|m| m["content"] == LOOP_ABORTED)
        .unwrap_or_else(|| panic!("{}: no aborted call", case.name));
    let id = aborted["tool_call_id"].as_str().unwrap().to_owned();
    let call = calls.iter().find(|c| c["id"] == id.as_str()).unwrap();
    let spec = case
        .tools
        .iter()
        .flatten()
        .find(|t| t.name == call["name"].as_str().unwrap())
        .unwrap();
    assert!(spec.error.is_empty(), "{}: map a failing stub", case.name);
    let mut content = spec.result.clone();
    if spec.echo {
        content = format!("{content}:{}", call["arguments"].as_str().unwrap());
    }
    let label = format!("corr-{id}");
    *aborted = serde_json::json!({
        "role": "tool", "content": content, "tool_call_id": id, "correlation_id": label,
    });
    for ev in &mut want.events {
        if ev["type"] == "tool_call" && ev["payload"]["id"] == "corr-unrecorded" {
            ev["payload"]["id"] = Value::String(label.clone());
        }
    }
    want
}

/// Replays `case` with the scripted model itself, then with its turns
/// served over HTTP to the `OpenAI` adapter, through each of its APIs.
async fn replay(case: &Case) {
    for via in Via::ALL {
        replay_via(case, via).await;
    }
}

async fn replay_via(case: &Case, via: Via) {
    let state = Arc::new(CaseState::default());
    let script = case.script.iter().flatten();
    let llm = Arc::new(Recording::new(via.model(script, &state)));
    let sessions = store(case).await;
    let summarizer = case
        .context
        .compactor
        .as_ref()
        .map(|spec| Arc::new(Recording::new(via.model(&spec.script, &state))));
    let approvals = Arc::new(Approvals::default());
    let mut extras = Extras::new(case, &state).await;
    let agent = build_agent(
        case,
        &state,
        llm.clone(),
        summarizer.clone(),
        Arc::clone(&sessions),
        &approvals,
        &mut extras,
    );
    if case.control.plan_mode {
        agent.set_plan_mode(SESSION, true);
    }

    let actions = actions(case);
    assert_eq!(actions.len(), case.runs.len(), "{}", case.name);
    let mut ids = Correlation::default();
    let mut played = 0;
    for (n, (action, want)) in actions.iter().zip(&case.runs).enumerate() {
        let label = format!("{}[{n}] via {via:?}", case.name);
        let next_turn = case
            .script
            .as_ref()
            .and_then(|s| s.get(played + want.requests.len()));
        let want = &loop_kill(&closing_call(want, next_turn), case);
        played += want.requests.len();
        let events: Vec<_> = start(&agent, &ids.keyed(action)).collect().await;
        // Consolidations run in the background, like Go's goroutine.
        agent.shutdown().await;
        let mut history = values(&sessions.history(SESSION).await.unwrap());
        ids.learn(&history);
        ids.history(&mut history);

        let mut got_events: Vec<Value> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .collect();
        for ev in &mut got_events {
            ids.event(ev);
        }
        let mut want_events = normalized(want.events.clone());
        let mut got_events = normalized(got_events);
        control_departures(action, want, &mut want_events, &mut got_events, &label);
        check_control(&agent, case, want, &approvals, &ids, &label).await;
        extras.check(case, want, &llm, &label).await;
        if case.unordered_waves {
            sort_wave_events(&mut want_events);
            sort_wave_events(&mut got_events);
        }
        assert_events(&want_events, &got_events, &label);
        assert_eq!(
            state.take_peak(),
            want.peak_in_flight,
            "{label}: peak in flight"
        );

        assert_eq!(
            llm.take_thinking(),
            want.thinking_budgets,
            "{label}: thinking budgets"
        );
        let sent = std::mem::take(&mut *llm.sent.lock().unwrap());
        llm.outputs.lock().unwrap().clear();
        assert_eq!(sent.len(), want.requests.len(), "{label}: request count");
        let mut want_requests = want.requests.clone();
        strip_memory_sentinel(&mut want_requests);
        for (i, (req, want_req)) in sent.iter().zip(&want_requests).enumerate() {
            let mut got = values(req);
            ids.history(&mut got);
            assert_eq!(got, normalized(want_req.clone()), "{label}: request {i}");
        }
        let compactor_sent = summarizer
            .as_ref()
            .map(|s| std::mem::take(&mut *s.sent.lock().unwrap()))
            .unwrap_or_default();
        let compactor_sent: Vec<Vec<Value>> =
            compactor_sent.iter().map(|req| values(req)).collect();
        let want_compactor_sent: Vec<Vec<Value>> = want
            .compactor_requests
            .iter()
            .map(|req| normalized(req.clone()))
            .collect();
        assert_eq!(
            compactor_sent, want_compactor_sent,
            "{label}: compactor requests"
        );
        assert_eq!(
            history,
            normalized(want.history.clone()),
            "{label}: history"
        );
    }
}

/// The case's store, seeded, failing saves if the case says so.
async fn store(case: &Case) -> Arc<dyn SessionManager> {
    let store = InMemorySessions::new();
    if let Some(seed) = &case.seed {
        store.save_history(SESSION, seed).await.unwrap();
    }
    match &case.save_error {
        Some(error) => Arc::new(FailingSaves {
            inner: store,
            error: error.clone(),
        }),
        None => Arc::new(store),
    }
}

/// Compares what a run left behind in the Phase 4g state: the approval
/// prompts it raised, the approvals still pending, and plan mode.
async fn check_control(
    agent: &Agent,
    case: &Case,
    want: &Run,
    approvals: &Approvals,
    ids: &Correlation,
    label: &str,
) {
    let asked = std::mem::take(&mut *approvals.asked.lock().unwrap());
    assert_eq!(asked, want.asked, "{label}: approval prompts");
    if case.control.defer_approvals {
        let pending: Vec<String> = agent
            .pending_approvals(SESSION)
            .await
            .unwrap()
            .into_iter()
            .map(|a| ids.call_of(&a.id))
            .collect();
        assert_eq!(
            pending,
            want.pending.clone().unwrap_or_default(),
            "{label}: pending approvals"
        );
    }
    if case.control.plan_mode {
        assert_eq!(
            Some(agent.is_plan_mode(SESSION)),
            want.plan_mode,
            "{label}: plan mode"
        );
    }
}

/// The case's actions, or one run per input.
fn actions(case: &Case) -> Vec<ActionSpec> {
    if let Some(actions) = &case.control.actions {
        return actions.clone();
    }
    let inputs = case.inputs.iter().flatten();
    inputs
        .map(|input| ActionSpec {
            kind: "run".to_owned(),
            input: input.clone(),
            decisions: HashMap::new(),
        })
        .collect()
}

fn start(agent: &Agent, action: &ActionSpec) -> suada_agent::RunStream {
    match action.kind.as_str() {
        "run" => agent.run(SESSION, Message::user(&action.input)),
        "resume" => {
            let decisions = action
                .decisions
                .iter()
                .map(|(id, &ok)| (id.clone(), Decision::from_approved(ok)))
                .collect();
            agent.resume(SESSION, decisions)
        }
        "continue" => agent.continue_run(SESSION),
        "regenerate" => agent.regenerate(SESSION),
        other => panic!("unknown action {other}"),
    }
}

/// Maps the Phase 4g differences: Go refuses a resume, continue or
/// regenerate it cannot do before any stream, and Rust ends the stream
/// with the error instead; and Go announces `session_created` when a
/// regenerate leaves only the system prompt, which Rust does not.
fn control_departures(
    action: &ActionSpec,
    want: &Run,
    want_events: &mut Vec<Value>,
    got_events: &mut Vec<Value>,
    label: &str,
) {
    if let Some(error) = &want.start_error {
        assert!(want_events.is_empty(), "{label}: Go streamed nothing");
        assert_eq!(got_events.len(), 1, "{label}: one error event");
        assert_eq!(got_events[0]["type"], "error", "{label}");
        assert_eq!(
            got_events[0]["payload"]["message"].as_str(),
            Some(error.as_str()),
            "{label}: start error"
        );
        got_events.clear();
    }
    if action.kind == "regenerate" {
        want_events.retain(|e| e["type"] != "session_created");
    }
}

fn build_agent(
    case: &Case,
    state: &Arc<CaseState>,
    llm: Arc<Recording>,
    summarizer: Option<Arc<Recording>>,
    sessions: Arc<dyn SessionManager>,
    approvals: &Arc<Approvals>,
    extras: &mut Extras,
) -> Agent {
    let registry = registry_of(case, state);
    // Rust takes the tool definitions off the budget; Go does not count
    // them. Adding them back gives the same effective budget, so the
    // fixtures still pin Go's pruning.
    let tool_tokens: u64 = registry
        .specs()
        .iter()
        .map(|s| ((s.name.len() + s.description.len() + s.parameters.get().len()) / 4) as u64)
        .sum();
    let mut builder = Agent::builder(llm, sessions)
        .tools(registry)
        .max_iters(NonZeroU32::new(case.max_iters).unwrap())
        .speculative_tools(case.speculative_tools)
        .tool_chaining_hint(case.resilience.chaining_hint)
        // Go marks the system prompt only, and only when asked.
        .prompt_cache(if case.context.auto_cache_system {
            PromptCache::SystemPrompt
        } else {
            PromptCache::Off
        });
    builder = context_knobs(builder, &case.context, tool_tokens, summarizer);
    if let Some(retry) = &case.resilience.retry {
        let policy = RetryPolicy::new(retry.max_retries)
            .with_base_delay(Duration::from_millis(retry.base_delay_ms))
            // Go waits exactly; the retry thought prints the wait.
            .with_jitter(false);
        builder = builder.retry(policy);
    }
    if case.resilience.custom_error_hint {
        // The harness's `customErrorHint`.
        builder = builder.tool_error_formatter(|cx: &ToolErrorContext<'_>| {
            format!(
                "custom: {} failed at iteration {} with args {}: {}",
                cx.tool, cx.iteration, cx.arguments, cx.error
            )
        });
    }
    if let Some(rounds) = NonZeroU32::new(case.resilience.reflect) {
        let mut reflection = Reflection::new(rounds);
        if !case.resilience.reflect_prompt.is_empty() {
            reflection = reflection.with_prompt(case.resilience.reflect_prompt.clone());
        }
        if let Some(scores) = case.resilience.scores.clone() {
            // The harness's `tableScorer`.
            reflection = reflection.with_scorer(move |c: Candidate<'_>| {
                scores
                    .get(c.answer)
                    .copied()
                    .ok_or_else(|| ScoreError::new("unscored"))
            });
        }
        builder = builder.reflect(reflection);
    }
    if let Some(parallel) = case.max_parallel_tool_calls {
        // Go: 0 means unlimited.
        builder = builder.max_parallel_tool_calls(NonZeroUsize::new(parallel));
    }
    if let Some(cap) = NonZeroUsize::new(case.max_tool_calls_per_turn) {
        builder = builder.max_tool_calls_per_turn(cap);
    }
    if let Some(cap) = NonZeroU32::new(case.max_tool_calls_per_session) {
        builder = builder.max_tool_calls_per_run(cap);
    }
    builder = control_knobs(builder, &case.control, approvals);
    builder = extra_knobs(builder, case, extras);
    spending_knobs(builder, &case.spending).build()
}

/// The case's stub tools.
fn registry_of(case: &Case, state: &Arc<CaseState>) -> Registry {
    let mut tools = Registry::builder();
    for spec in case.tools.iter().flatten() {
        tools.register(StubTool::new(spec, state)).unwrap();
    }
    tools.build().unwrap()
}

/// Applies a case's Phase 4g knobs.
fn control_knobs(
    mut builder: suada_agent::AgentBuilder,
    knobs: &ControlKnobs,
    approvals: &Arc<Approvals>,
) -> suada_agent::AgentBuilder {
    if let Some(p) = &knobs.permissions {
        let rules = PermissionRules::new()
            .allow(&p.allow)
            .and_then(|r| r.deny(&p.deny))
            .and_then(|r| r.confirm(&p.confirm))
            .unwrap();
        builder = builder.permissions(rules);
    }
    let mut answers = approvals.answers.lock().unwrap();
    if let Some(script) = &knobs.approvals {
        answers.extend(script.iter().cloned());
        let a = Arc::clone(approvals);
        builder = builder
            .approver(move |r: ApprovalRequest| Approvals::decide(a.next(&r.tool, &r.arguments)));
    }
    if knobs.approval_timeout_ms > 0 {
        builder = builder.approval_timeout(Duration::from_millis(knobs.approval_timeout_ms));
    }
    if let Some(script) = &knobs.plan_approvals {
        answers.extend(script.iter().cloned());
        let a = Arc::clone(approvals);
        builder = builder.plan_approver(move |p: PlanProposal| {
            Approvals::decide(a.next("exit_plan_mode", &p.plan))
        });
    }
    builder.defer_approvals(knobs.defer_approvals)
}

/// Applies a case's Phase 4f knobs.
fn spending_knobs(
    mut builder: suada_agent::AgentBuilder,
    knobs: &SpendKnobs,
) -> suada_agent::AgentBuilder {
    if let Some(p) = &knobs.pricing {
        builder = builder.pricing(p.model.clone(), ModelPricing::new(p.input, p.output));
    }
    if knobs.token_budget > 0 {
        let limit = BudgetLimit::Tokens(knobs.token_budget);
        builder = builder.budget(Arc::new(BudgetTracker::new(limit)));
    }
    if let Some(tokens) = NonZeroU32::new(knobs.thinking_budget) {
        builder = builder.thinking_budget(tokens);
    }
    builder
}

/// Applies a case's Phase 4e knobs.
fn context_knobs(
    mut builder: suada_agent::AgentBuilder,
    knobs: &ContextKnobs,
    tool_tokens: u64,
    summarizer: Option<Arc<Recording>>,
) -> suada_agent::AgentBuilder {
    if let Some(budget) =
        NonZeroU64::new(knobs.max_token_budget).and_then(|b| b.checked_add(tool_tokens))
    {
        builder = builder.max_token_budget(budget);
    }
    if let Some(window) = NonZeroUsize::new(knobs.history_window) {
        builder = builder.history_window(window);
    }
    if let (Some(spec), Some(llm)) = (&knobs.compactor, summarizer) {
        let mut compactor = Compactor::new(llm);
        if !spec.prompt.is_empty() {
            compactor = compactor.with_prompt(spec.prompt.clone());
        }
        if let Some(max) = NonZeroUsize::new(spec.max_summary_runes) {
            compactor = compactor.with_max_summary_chars(max);
        }
        builder = builder.compactor(compactor);
    }
    if !knobs.dynamic_context.is_empty() {
        // The harness's `dynamicContext`.
        let text = knobs.dynamic_context.clone();
        builder = builder
            .dynamic_context(move |session: &str| Some(format!("{text} (session {session})")));
    }
    builder
}

// --- Phase 4h: hooks, memory, selector ---------------------------------

/// What the hooks saw during one action, as the harness's `hookRecorder`.
#[derive(Default)]
struct HookLog {
    runs: Mutex<Vec<String>>,
    llm_calls: Mutex<usize>,
    events: Mutex<Vec<String>>,
    tool_results: Mutex<Vec<ToolResultRecord>>,
    consolidated: Mutex<Vec<Value>>,
}

/// A case's Phase 4h fixtures: the hook log, the note store, the
/// consolidator's provider and the selector, built before the agent.
struct Extras {
    log: Arc<HookLog>,
    notes: Option<Arc<InMemoryNotes>>,
    consolidator_llm: Option<Arc<Recording>>,
    selector: Option<Selector>,
}

/// Go's in-memory store lists notes a `ReplaceAll` stored by key,
/// descending; the cases list seeds in that order, which Rust keeps.
async fn seeded_notes(spec: &MemorySpec) -> Arc<InMemoryNotes> {
    let store = Arc::new(InMemoryNotes::new());
    let notes = spec
        .notes
        .iter()
        .map(|n| Note::new(&n.key, &n.content).with_tags(n.tags.clone()));
    store
        .replace_all(&spec.seed_scope, notes.collect())
        .await
        .unwrap();
    store
}

/// The harness's `failAfterEmbedder`: letter counts for the selector's
/// own tool embeddings, then every query fails.
struct FailAfter(Mutex<usize>);

impl Embedder for FailAfter {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        let mut calls = self.0.lock().unwrap();
        *calls += 1;
        if *calls > 1 {
            return Box::pin(std::future::ready(Err(transport(
                "embedder offline".to_owned(),
            ))));
        }
        Box::pin(std::future::ready(Ok(letter_counts(texts))))
    }
}

/// The harness's `letterEmbedder`.
struct Letters;

impl Embedder for Letters {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        Box::pin(std::future::ready(Ok(letter_counts(texts))))
    }
}

fn letter_counts(texts: &[&str]) -> Vec<Vec<f32>> {
    texts
        .iter()
        .map(|t| {
            let mut v = vec![0.0_f32; 26];
            for b in t.to_lowercase().bytes().filter(u8::is_ascii_lowercase) {
                v[usize::from(b - b'a')] += 1.0;
            }
            v
        })
        .collect()
}

impl Extras {
    async fn new(case: &Case, state: &Arc<CaseState>) -> Self {
        let knobs = &case.extras;
        let notes = match &knobs.memory {
            Some(spec) => Some(seeded_notes(spec).await),
            None => None,
        };
        let consolidator_llm = knobs
            .memory
            .as_ref()
            .and_then(|m| m.consolidator.as_ref())
            .map(|c| {
                let script = c.script.iter().map(|t| t.to_turn(state));
                Arc::new(Recording::new(ScriptedProvider::new(script)))
            });
        let selector = match &knobs.selector {
            Some(spec) => {
                let embedder: Arc<dyn Embedder> = if spec.fail {
                    Arc::new(FailAfter(Mutex::new(0)))
                } else {
                    Arc::new(Letters)
                };
                let mut builder = Selector::builder(registry_of(case, state), embedder)
                    .pinned(spec.pinned.iter().cloned());
                if let Some(k) = NonZeroUsize::new(spec.top_k) {
                    builder = builder.top_k(k);
                }
                Some(builder.build().await.unwrap())
            }
            None => None,
        };
        Self {
            log: Arc::default(),
            notes,
            consolidator_llm,
            selector,
        }
    }

    /// Compares what the action left in the Phase 4h state with Go's.
    async fn check(&self, case: &Case, want: &Run, llm: &Recording, label: &str) {
        let log = &self.log;
        let take = |m: &Mutex<Vec<String>>| std::mem::take(&mut *m.lock().unwrap());
        assert_eq!(take(&log.runs), want.hook_runs, "{label}: run hook inputs");
        let calls = std::mem::take(&mut *log.llm_calls.lock().unwrap());
        assert_eq!(calls, want.hook_llm_calls, "{label}: model-call hook calls");
        assert_eq!(
            take(&log.events),
            want.hook_events,
            "{label}: hooked events"
        );
        let results = std::mem::take(&mut *log.tool_results.lock().unwrap());
        assert_eq!(results, want.hook_tool_results, "{label}: tool-result hook");
        let consolidated = std::mem::take(&mut *log.consolidated.lock().unwrap());
        assert_eq!(
            consolidated.len(),
            want.consolidated.len(),
            "{label}: consolidations"
        );
        for (got, want) in consolidated.iter().zip(&want.consolidated) {
            // Each side words its own layers of a failure; the root cause
            // is the script's.
            let (mut got, mut want) = (got.clone(), want.clone());
            let error = |v: &mut Value| v["payload"]["error"].take();
            if let (Value::String(g), Value::String(w)) = (error(&mut got), error(&mut want)) {
                assert_root_cause(&w, &g, label);
            }
            assert_eq!(got, want, "{label}: consolidation");
        }
        let tools = std::mem::take(&mut *llm.tools.lock().unwrap());
        if case.extras.selector.is_some() {
            assert_eq!(tools, want.tool_lists, "{label}: offered tools");
        }
        if let (Some(store), Some(spec)) = (&self.notes, &case.extras.memory) {
            let mut stored: Vec<NoteSpec> = store
                .list(&spec.seed_scope, &NoteQuery::default())
                .await
                .unwrap()
                .into_iter()
                .map(|n| NoteSpec {
                    key: n.key,
                    content: n.content,
                    tags: n.tags,
                })
                .collect();
            stored.sort_by(|a, b| a.key.cmp(&b.key));
            assert_eq!(stored, want.notes, "{label}: stored notes");
        }
        let sent = self
            .consolidator_llm
            .as_ref()
            .map(|c| std::mem::take(&mut *c.sent.lock().unwrap()))
            .unwrap_or_default();
        let sent: Vec<Vec<Value>> = sent.iter().map(|r| values(r)).collect();
        let want_sent: Vec<Vec<Value>> = want
            .consolidator_requests
            .iter()
            .map(|r| normalized(r.clone()))
            .collect();
        assert_eq!(sent, want_sent, "{label}: consolidator requests");
    }
}

/// Applies a case's Phase 4h knobs: the harness's hooks, memory and
/// selector.
fn extra_knobs(
    mut builder: suada_agent::AgentBuilder,
    case: &Case,
    extras: &mut Extras,
) -> suada_agent::AgentBuilder {
    let knobs = &case.extras;
    let hooks = knobs.hooks.clone().unwrap_or_default();
    let log = &extras.log;
    if !hooks.reject_run.is_empty() || hooks.record {
        let (log, reject) = (Arc::clone(log), hooks.reject_run.clone());
        builder = builder.before_run(move |run: RunStart<'_>| {
            let input = run.input.map(|m| m.content.clone()).unwrap_or_default();
            log.runs.lock().unwrap().push(input);
            let verdict = if reject.is_empty() {
                Ok(())
            } else {
                Err(HookError::msg(&reject))
            };
            std::future::ready(verdict)
        });
    }
    if hooks.record {
        let log = Arc::clone(log);
        builder = builder.before_llm(move |_: LlmCall<'_>| {
            *log.llm_calls.lock().unwrap() += 1;
            std::future::ready(Ok(()))
        });
    }
    let (event_log, record) = (Arc::clone(log), hooks.record);
    builder = builder.on_event(move |_: &str, event: &Event| {
        if event.wire_type() == "memory_consolidated" {
            let raw = serde_json::to_value(event).unwrap();
            event_log.consolidated.lock().unwrap().push(raw);
        } else if record {
            event_log
                .events
                .lock()
                .unwrap()
                .push(event.wire_type().to_owned());
        }
    });
    if !hooks.tool_result.is_empty() {
        let (log, mode) = (Arc::clone(log), hooks.tool_result.clone());
        builder = builder.on_tool_result(
            move |call: &ToolCallInfo<'_>, result: Result<ToolOutput, ToolError>| {
                let (text, error) = match &result {
                    Ok(out) => (out.text.clone(), String::new()),
                    Err(e) => (String::new(), e.to_string()),
                };
                log.tool_results.lock().unwrap().push(ToolResultRecord {
                    tool: call.tool.to_owned(),
                    args: call.arguments.to_owned(),
                    result: text,
                    error,
                });
                match (mode.as_str(), result) {
                    ("rewrite", Ok(mut out)) => {
                        out.text.push_str(" [rewritten]");
                        Ok(out)
                    }
                    ("veto", Ok(_)) => Err(ToolError::other("vetoed by hook")),
                    ("recover", Err(e)) => Ok(ToolOutput::text(format!("recovered: {e}"))),
                    ("replace", Err(e)) => Err(ToolError::other(format!("replaced: {e}"))),
                    (_, result) => result,
                }
            },
        );
    }
    if let (Some(spec), Some(store)) = (&knobs.memory, &extras.notes) {
        let mut config = MemoryConfig::new();
        if let Some(n) = NonZeroUsize::new(spec.max_notes) {
            config = config.with_max_notes(n);
        }
        if let Some(t) = NonZeroU32::new(spec.token_budget) {
            config = config.with_token_budget(t);
        }
        builder = builder.memory(Arc::clone(store) as Arc<dyn NoteStore>, config);
        if !spec.scope.is_empty() {
            // The harness's resolver: a fixed scope, "-" for none.
            let scope = (spec.scope != "-").then(|| spec.scope.clone());
            builder = builder.memory_scope(move |_: &str| scope.clone());
        }
        if let (Some(c), Some(llm)) = (&spec.consolidator, &extras.consolidator_llm) {
            let llm: Arc<dyn LlmProvider> = Arc::clone(llm) as _;
            let mut consolidator = Consolidator::new(llm, Arc::clone(store) as _).with_fire_policy(
                FirePolicy::Throttled {
                    min_interval: Duration::ZERO,
                    runs: NonZeroU32::MIN,
                },
            );
            if let Some(n) = NonZeroUsize::new(c.max_notes) {
                consolidator = consolidator.with_max_notes(n);
            }
            if let Some(n) = NonZeroUsize::new(c.min_messages) {
                consolidator = consolidator.with_min_messages(n);
            }
            if !c.prompt.is_empty() {
                consolidator = consolidator.with_prompt(c.prompt.clone());
            }
            builder = builder.memory_consolidator(consolidator);
        }
    }
    if let Some(selector) = extras.selector.take() {
        builder = builder.tool_selector(selector);
    }
    builder
}

/// Go marks the system message its memory notes joined with a sentinel
/// comment, so a retry does not add them twice; Rust builds each request
/// once and sends the notes alone.
fn strip_memory_sentinel(requests: &mut [Vec<Value>]) {
    for msg in requests.iter_mut().flatten() {
        if let Some(text) = msg["content"].as_str()
            && text.contains(MEMORY_SENTINEL)
        {
            msg["content"] = Value::from(text.replace(MEMORY_SENTINEL, ""));
        }
    }
}

const MEMORY_SENTINEL: &str = "<!-- memory-notes -->";

/// Checks the thought of a failed tool selection: Go's text, with the
/// embedder's error quoted as a chain that ends in Go's error.
fn assert_selector_thought(want: &str, got: &str, label: &str) -> bool {
    const HEAD: &str = "Tool selector error, falling back to full registry: ";
    let Some(want_chain) = want.strip_prefix(HEAD) else {
        return false;
    };
    // Each side words its own layers; the root cause is the embedder's.
    let want_cause = want_chain.rsplit(": ").next().unwrap_or(want_chain);
    let got_cause = got
        .strip_prefix(HEAD)
        .unwrap_or_else(|| panic!("{label}: {got:?}"));
    assert!(
        got_cause.ends_with(&format!(": {want_cause}")),
        "{label}: selector cause {got_cause:?} does not wrap {want_cause:?}"
    );
    true
}

#[tokio::test(start_paused = true)]
async fn agent_hitl_matches_go() {
    let cases = load_cases("agent.hitl");
    assert!(cases.len() >= 30);
    for case in &cases {
        replay(case).await;
    }
}

fn load_cases(kind: &str) -> Vec<Case> {
    let fixture = load_dir(&fixtures_root().join("agent"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap_or_else(|| panic!("no {kind} fixture; run the Go harness"));
    serde_json::from_value(fixture.payload).unwrap()
}

#[tokio::test(start_paused = true)]
async fn agent_loop_matches_go() {
    let cases = load_cases("agent.loop");
    assert!(cases.len() >= 13, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_tool_execution_matches_go() {
    let cases = load_cases("agent.tools");
    assert!(cases.len() >= 7, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_resilience_matches_go() {
    let cases = load_cases("agent.resilience");
    assert!(cases.len() >= 12, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_anti_loop_matches_go() {
    let cases = load_cases("agent.anti_loop");
    assert!(cases.len() >= 4, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_reflect_matches_go() {
    let cases = load_cases("agent.reflect");
    assert!(cases.len() >= 7, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_budget_matches_go() {
    let cases = load_cases("agent.budget");
    assert!(cases.len() >= 13, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_context_matches_go() {
    let cases = load_cases("agent.context");
    assert!(cases.len() >= 25, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

#[tokio::test(start_paused = true)]
async fn agent_hooks_match_go() {
    let cases = load_cases("agent.hooks");
    assert!(cases.len() >= 19, "fixture lost cases");
    for case in &cases {
        replay(case).await;
    }
}

// --- Phase 4h: consolidator and generate_json on their own --------------

#[derive(Debug, Deserialize)]
struct ConsolidatorCase {
    name: String,
    #[serde(default)]
    existing: Vec<NoteSpec>,
    transcript: Vec<Message>,
    script: Vec<TurnSpec>,
    #[serde(default)]
    max_notes: usize,
    #[serde(default)]
    min_messages: usize,
    #[serde(default)]
    prompt: String,
    requests: Vec<Vec<Value>>,
    outputs: Vec<Option<Value>>,
    before: usize,
    after: usize,
    error: Option<String>,
    notes: Vec<NoteSpec>,
}

#[derive(Debug, Deserialize)]
struct GenerateJsonCase {
    name: String,
    messages: Vec<Message>,
    output: Value,
    script: Vec<TurnSpec>,
    requests: Vec<Vec<Value>>,
    outputs: Vec<Option<Value>>,
    #[serde(default)]
    text: String,
    error: Option<String>,
}

/// `schema` with every `required` list sorted: Go lists a hand-written
/// schema's fields in its own order, schemars in declaration order.
fn sorted_required(mut schema: Value) -> Value {
    fn walk(v: &mut Value) {
        match v {
            Value::Object(map) => {
                if let Some(Value::Array(req)) = map.get_mut("required") {
                    req.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
                }
                map.values_mut().for_each(walk);
            }
            Value::Array(items) => items.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut schema);
    schema
}

/// Each side words its own layers of a failed call; the root cause is the
/// script's.
fn assert_root_cause(want: &str, got: &str, label: &str) {
    let cause = want.rsplit(": ").next().unwrap_or(want);
    assert!(
        got.ends_with(&format!(": {cause}")),
        "{label}: error {got:?} does not end in {cause:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn agent_consolidator_matches_go() {
    let cases: Vec<ConsolidatorCase> = load_cases_as("agent.consolidator");
    assert!(cases.len() >= 5, "fixture lost cases");
    for (case, via) in cases.iter().flat_map(|c| Via::ALL.map(|via| (c, via))) {
        let label = &format!("{} via {via:?}", case.name);
        let state = Arc::new(CaseState::default());
        let llm = Arc::new(Recording::new(via.model(&case.script, &state)));
        let store = Arc::new(InMemoryNotes::new());
        let scope = "user:42";
        let existing = case
            .existing
            .iter()
            .map(|n| Note::new(&n.key, &n.content).with_tags(n.tags.clone()));
        store.replace_all(scope, existing.collect()).await.unwrap();
        let mut consolidator = Consolidator::new(llm.clone(), store.clone());
        if let Some(n) = NonZeroUsize::new(case.max_notes) {
            consolidator = consolidator.with_max_notes(n);
        }
        if let Some(n) = NonZeroUsize::new(case.min_messages) {
            consolidator = consolidator.with_min_messages(n);
        }
        if !case.prompt.is_empty() {
            consolidator = consolidator.with_prompt(case.prompt.clone());
        }
        match (
            consolidator.consolidate(scope, &case.transcript).await,
            &case.error,
        ) {
            (Ok(done), None) => {
                assert_eq!(
                    (done.before, done.after),
                    (case.before, case.after),
                    "{label}"
                );
            }
            (Err(err), Some(want)) => {
                // Go's result keeps the count before; after is 0.
                assert_eq!((err.before, 0), (case.before, case.after), "{label}");
                let got = suada_core::event::ErrorEvent::message_for(&err.source);
                assert_root_cause(want, &got, label);
            }
            (got, want) => panic!("{label}: got {got:?}, want error {want:?}"),
        }
        let sent: Vec<Vec<Value>> = llm.sent.lock().unwrap().iter().map(|r| values(r)).collect();
        let want_sent: Vec<Vec<Value>> = case
            .requests
            .iter()
            .map(|r| normalized(r.clone()))
            .collect();
        assert_eq!(sent, want_sent, "{label}: requests");
        let outputs: Vec<Option<Value>> = llm
            .outputs
            .lock()
            .unwrap()
            .iter()
            .map(|o| o.clone().map(sorted_required))
            .collect();
        let want_outputs: Vec<Option<Value>> = case
            .outputs
            .iter()
            .map(|o| o.clone().map(sorted_required))
            .collect();
        assert_eq!(outputs, want_outputs, "{label}: structured outputs");
        let mut stored: Vec<NoteSpec> = store
            .list(scope, &NoteQuery::default())
            .await
            .unwrap()
            .into_iter()
            .map(|n| NoteSpec {
                key: n.key,
                content: n.content,
                tags: n.tags,
            })
            .collect();
        stored.sort_by(|a, b| a.key.cmp(&b.key));
        assert_eq!(stored, case.notes, "{label}: stored notes");
    }
}

#[tokio::test(start_paused = true)]
async fn agent_generate_json_matches_go() {
    let cases: Vec<GenerateJsonCase> = load_cases_as("agent.generate_json");
    assert!(cases.len() >= 3, "fixture lost cases");
    for (case, via) in cases.iter().flat_map(|c| Via::ALL.map(|via| (c, via))) {
        let label = &format!("{} via {via:?}", case.name);
        let state = Arc::new(CaseState::default());
        let llm = Recording::new(via.model(&case.script, &state));
        let schema = serde_json::value::to_raw_value(&case.output["schema"]).unwrap();
        let mut output = StructuredOutput::new(case.output["name"].as_str().unwrap(), schema)
            .with_strict(case.output["strict"].as_bool().unwrap_or_default());
        if let Some(d) = case.output["description"].as_str() {
            output = output.with_description(d);
        }
        let result = generate_json(&llm, GenerateRequest::new(&case.messages), &output).await;
        match (result, &case.error) {
            (Ok(reply), None) => assert_eq!(reply.text, case.text, "{label}: text"),
            (Err(err), Some(want)) => {
                let got = suada_core::event::ErrorEvent::message_for(&err);
                // Go's empty-reply error is its own; both say so.
                if want.contains("empty content") {
                    assert!(
                        matches!(err, suada_agent::AgentError::EmptyReply { .. }),
                        "{label}"
                    );
                } else {
                    assert_root_cause(want, &got, label);
                }
            }
            (got, want) => panic!("{label}: got {got:?}, want error {want:?}"),
        }
        let sent: Vec<Vec<Value>> = llm.sent.lock().unwrap().iter().map(|r| values(r)).collect();
        let want_sent: Vec<Vec<Value>> = case
            .requests
            .iter()
            .map(|r| normalized(r.clone()))
            .collect();
        assert_eq!(sent, want_sent, "{label}: requests");
        assert_eq!(
            *llm.tools.lock().unwrap(),
            vec![Vec::<String>::new()],
            "{label}: no tools"
        );
        assert_eq!(
            *llm.outputs.lock().unwrap(),
            case.outputs,
            "{label}: structured output"
        );
    }
}

fn load_cases_as<T: serde::de::DeserializeOwned>(kind: &str) -> Vec<T> {
    let fixture = load_dir(&fixtures_root().join("agent"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap_or_else(|| panic!("no {kind} fixture; run the Go harness"));
    serde_json::from_value(fixture.payload).unwrap()
}
