//! Phase 8 gate: a sub-agent's events, requests and report, the
//! background-task tools and the task-list tools match Go's
//! (`call_sub_agent`, `AsyncTaskManager`, the `builtin` task tools).
//!
//! Each case is data, like those of `agent.rs`. IDs that differ on each run
//! are labelled as the harness labels them. Documented differences:
//! - A worker is a configured agent, so the tool's `agent_name` argument
//!   means nothing to Rust; each spec's worker is registered as
//!   `call_sub_agent` under its own name.
//! - The caller's dynamic context is rendered for the user's session in a
//!   worker too; Go passes the worker's made-up key.
//! - Errors of the provider layer are worded differently: the agent layer
//!   must match at the start and Go's root cause at the end.
//! - An unknown task ID is refused in one wording by `update_async_task`
//!   and `cancel_async_task`, and as `agent: task …` by `check_async_task`.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use futures_util::StreamExt as _;
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;
use suada_agent::{Agent, ApprovalRequest, AsyncTasks, Decision, SubAgent};
use suada_conformance::{fixtures_root, load_dir, normalize};
use suada_core::event::Event;
use suada_core::{
    AsyncTask, BoxStream, Delta, GenerateRequest, LlmError, LlmProvider, Message,
    SessionManager as _, TokenUsage, ToolCall,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::{
    EventSink, FnTool, InMemoryTaskLists, Registry, ToolCx, ToolError, ToolOutput,
    register_task_list,
};

const SESSION: &str = "s-1";

fn cases<T: serde::de::DeserializeOwned>(dir: &str, kind: &str) -> Vec<T> {
    let fixture = load_dir(&fixtures_root().join(dir))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap();
    // Through text: some types only decode from a JSON reader.
    serde_json::from_str(&fixture.payload.to_string()).unwrap()
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TurnSpec {
    content: String,
    tool_calls: Vec<CallSpec>,
    usage: Option<TokenUsage>,
    error: String,
}

#[derive(Debug, Deserialize)]
struct CallSpec {
    id: String,
    name: String,
    args: String,
}

impl TurnSpec {
    fn to_turn(&self) -> Turn {
        if !self.error.is_empty() {
            let text = self.error.clone();
            return Turn::fail(move || LlmError::Transport {
                provider: "llmfake".into(),
                source: text.clone().into(),
            });
        }
        let mut deltas = Vec::new();
        if !self.content.is_empty() {
            deltas.push(Delta::Text(self.content.clone()));
        }
        let calls = self.tool_calls.iter();
        deltas.extend(calls.map(|c| Delta::ToolCall(ToolCall::new(&c.id, &c.name, &c.args))));
        deltas.extend(self.usage.map(Delta::Usage));
        Turn::deltas(deltas)
    }
}

/// Plays a script and keeps every message list it is sent.
struct Recording {
    inner: ScriptedProvider,
    sent: Mutex<Vec<Vec<Message>>>,
}

impl Recording {
    fn new(script: &[TurnSpec]) -> Arc<Self> {
        Arc::new(Self {
            inner: ScriptedProvider::new(script.iter().map(TurnSpec::to_turn)).strict(),
            sent: Mutex::default(),
        })
    }

    fn take(&self) -> Value {
        serde_json::to_value(std::mem::take(&mut *self.sent.lock().unwrap())).unwrap()
    }
}

impl LlmProvider for Recording {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.sent.lock().unwrap().push(req.messages.to_vec());
        self.inner.stream(req)
    }
}

#[derive(Debug, Deserialize)]
struct ToolSpec {
    name: String,
    result: String,
    #[serde(default)]
    requires_confirmation: bool,
}

#[derive(Debug, Deserialize)]
struct WorkerSpec {
    name: String,
    script: Vec<TurnSpec>,
    #[serde(default)]
    tools: Vec<ToolSpec>,
    worker: Option<Box<WorkerSpec>>,
    requests: Value,
}

#[derive(Debug, Deserialize)]
struct WorkerCase {
    name: String,
    script: Vec<TurnSpec>,
    worker: WorkerSpec,
    #[serde(default)]
    dynamic_context: String,
    #[serde(default)]
    hide_thoughts: bool,
    approvals: Option<VecDeque<String>>,
    #[serde(default)]
    approval_timeout_ms: u64,
    input: String,
    events: Vec<Value>,
    #[serde(default)]
    asked: Vec<Value>,
    requests: Value,
    history: Value,
}

/// A worker's spec and its model, for comparing the requests.
type Models<'a> = Vec<(&'a WorkerSpec, Arc<Recording>)>;

fn registry<'a>(
    stubs: &[ToolSpec],
    worker: Option<&'a WorkerSpec>,
    models: &mut Models<'a>,
) -> Registry {
    let mut tools = Registry::builder();
    for stub in stubs {
        let confirm = stub.requires_confirmation;
        let tool = FakeTool::new(&stub.name)
            .with_result(&stub.result)
            .with_descriptor(|d| d.with_confirmation(confirm));
        tools.register(tool).unwrap();
    }
    if let Some(spec) = worker {
        let model = Recording::new(&spec.script);
        let inner = registry(&spec.tools, spec.worker.as_deref(), models);
        let agent = Agent::builder(model.clone(), Arc::new(InMemorySessions::new()))
            .tools(inner)
            .tool_chaining_hint(false)
            .prompt_cache(suada_agent::PromptCache::Off)
            .build();
        models.push((spec, model));
        let tool = SubAgent::new(&spec.name, "worker", agent)
            .unwrap()
            .with_tool_name("call_sub_agent");
        tools.register(tool).unwrap();
    }
    tools.build().unwrap()
}

/// The harness's labels: IDs by order of appearance, one name for every
/// worker key.
#[derive(Default)]
struct Labels(Vec<String>);

impl Labels {
    fn apply(&mut self, value: &mut Value) {
        match value {
            Value::Array(items) => items.iter_mut().for_each(|v| self.apply(v)),
            Value::Object(map) => {
                for (key, v) in map {
                    match v {
                        Value::String(text) => self.text(key, text),
                        other => self.apply(other),
                    }
                }
            }
            _ => {}
        }
    }

    fn text(&mut self, key: &str, text: &mut String) {
        if let Some(at) = text.find("subagent-") {
            let end = at + "subagent-".len() + 16;
            assert!(text.len() >= end, "{text}");
            text.replace_range(at..end, "WORKER");
        }
        let is_id = matches!(key, "id" | "tool_call_id" | "correlation_id")
            && text.len() >= 16
            && text.chars().all(|c| c.is_ascii_hexdigit() || c == '-');
        if is_id {
            let at = self.0.iter().position(|id| id == text);
            let at = at.unwrap_or_else(|| {
                self.0.push(text.clone());
                self.0.len() - 1
            });
            *text = format!("corr-{}", at + 1);
        }
    }
}

/// Compares `got` with Go's `want`, except where a provider's error is
/// quoted: there the text before and after it must match.
fn assert_same(want: &Value, got: &Value, at: &str) {
    const GO: &str = "LLM generation failed: model is down";
    match (want, got) {
        (Value::String(want), Value::String(got)) if want.contains(GO) => {
            let (before, after) = want.split_once(GO).unwrap();
            assert!(got.starts_with(before), "{at}: {got}");
            assert!(
                got.ends_with(&format!("model is down{after}")),
                "{at}: {got}"
            );
        }
        (Value::Array(want), Value::Array(got)) => {
            assert_eq!(want.len(), got.len(), "{at}: {want:#?}\n!=\n{got:#?}");
            for (i, (want, got)) in want.iter().zip(got).enumerate() {
                assert_same(want, got, &format!("{at}[{i}]"));
            }
        }
        (Value::Object(want), Value::Object(got)) => {
            let keys = |m: &serde_json::Map<String, Value>| m.keys().cloned().collect::<Vec<_>>();
            assert_eq!(keys(want), keys(got), "{at}: {want:#?}\n!=\n{got:#?}");
            for (key, want) in want {
                assert_same(want, &got[key], &format!("{at}.{key}"));
            }
        }
        _ => assert_eq!(want, got, "{at}"),
    }
}

fn compare(want: &Value, mut got: Value, labels: &mut Labels, at: &str) {
    labels.apply(&mut got);
    let mut want = want.clone();
    normalize(&mut want);
    normalize(&mut got);
    assert_same(&want, &got, at);
}

async fn replay(case: &WorkerCase) {
    let mut models = Models::new();
    let model = Recording::new(&case.script);
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
    let mut builder = Agent::builder(model.clone(), sessions.clone())
        .tools(registry(&[], Some(&case.worker), &mut models))
        .tool_chaining_hint(false)
        .prompt_cache(suada_agent::PromptCache::Off)
        .emit_thoughts(!case.hide_thoughts);
    if !case.dynamic_context.is_empty() {
        let text = case.dynamic_context.clone();
        builder = builder.dynamic_context(move |key: &str| Some(format!("{text} (session {key})")));
    }
    let asked = Arc::new(Mutex::new(Vec::new()));
    if let Some(answers) = case.approvals.clone() {
        let answers = Mutex::new(answers);
        let asked = Arc::clone(&asked);
        builder = builder.approver(move |request: ApprovalRequest| {
            let answer = answers.lock().unwrap().pop_front().unwrap();
            asked.lock().unwrap().push(serde_json::json!({
                "tool": request.tool,
                "args": request.arguments,
            }));
            async move {
                match answer.as_str() {
                    "approve" => Decision::Approve,
                    "wait" => std::future::pending().await,
                    _ => Decision::Deny,
                }
            }
        });
    }
    if case.approval_timeout_ms > 0 {
        builder = builder.approval_timeout(Duration::from_millis(case.approval_timeout_ms));
    }
    let agent = builder.build();

    let events: Vec<Event> = agent
        .run(SESSION, Message::user(&case.input))
        .collect()
        .await;
    let name = &case.name;
    let mut labels = Labels::default();
    let events = serde_json::to_value(&events).unwrap();
    let want = Value::Array(case.events.clone());
    compare(&want, events, &mut labels, &format!("{name}: events"));
    assert_eq!(*asked.lock().unwrap(), case.asked, "{name}: asked");
    compare(
        &case.requests,
        model.take(),
        &mut labels,
        &format!("{name}: requests"),
    );
    for (spec, model) in models {
        // Go renders the caller's context for the worker's own key.
        let want = spec
            .requests
            .to_string()
            .replace("(session WORKER)", "(session s-1)");
        let want = serde_json::from_str(&want).unwrap();
        let at = format!("{name}: requests of {}", spec.name);
        compare(&want, model.take(), &mut labels, &at);
    }
    let history = sessions.history(SESSION).await.unwrap();
    let history = serde_json::to_value(history).unwrap();
    compare(
        &case.history,
        history,
        &mut labels,
        &format!("{name}: history"),
    );
}

#[tokio::test(start_paused = true)]
async fn sub_agents_match_go() {
    let cases: Vec<WorkerCase> = cases("agent", "agent.subagents");
    assert!(cases.len() >= 8, "found {}", cases.len());
    for case in &cases {
        // A replay that hangs fails here, not the whole suite.
        let replayed = tokio::time::timeout(Duration::from_secs(600), replay(case));
        replayed.await.expect("the replay hung");
    }
}

#[derive(Debug, Deserialize)]
struct Step {
    session: String,
    tool: String,
    #[serde(default)]
    args: String,
    #[serde(default)]
    result: String,
    #[serde(default)]
    error: String,
    #[serde(default)]
    events: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct AsyncCase {
    name: String,
    #[serde(default)]
    seed: BTreeMap<String, AsyncTask>,
    script: Option<Vec<TurnSpec>>,
    steps: Vec<Step>,
    opening: Option<Value>,
}

/// Keeps what a tool emits.
#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl EventSink for Collect {
    fn offer(&self, ev: Event) {
        self.0.lock().unwrap().push(ev);
    }

    fn push(&self, ev: Event) -> Option<u64> {
        self.0.lock().unwrap().push(ev);
        None
    }

    fn poll_taken(&self, _: u64, _: &mut Context<'_>) -> Poll<()> {
        Poll::Ready(())
    }
}

/// Calls the step's tool as the loop would.
async fn call(tools: &Registry, step: &Step, args: &str) -> (Result<String, String>, Vec<Event>) {
    let sink = Arc::new(Collect::default());
    let cx = ToolCx::new("c")
        .with_session(step.session.as_str())
        .with_events(sink.clone());
    let args = RawValue::from_string(args.to_owned()).unwrap();
    let tool = tools.get(&step.tool).unwrap();
    let out = tool.call(&args, &cx).await;
    let events = std::mem::take(&mut *sink.0.lock().unwrap());
    let out = out.map(|o| o.text).map_err(|e| e.message().to_owned());
    (out, events)
}

/// Go's error in the words Rust uses.
fn reworded(go: &str) -> String {
    if let Some(id) = go
        .strip_prefix("tools: task_id ")
        .and_then(|rest| rest.strip_suffix(" not found"))
    {
        return format!("agent: task {id:?} not found");
    }
    go.replace(
        "is not active or not running locally",
        "not found or already completed",
    )
}

async fn replay_async(case: &AsyncCase) {
    let sessions = Arc::new(InMemorySessions::new());
    sessions
        .save_async_tasks(SESSION, &case.seed)
        .await
        .unwrap();
    let model = Recording::new(case.script.as_deref().unwrap_or_default());
    let mut inner = Registry::builder();
    inner
        .register(
            FnTool::new(
                "hold",
                "holds",
                |_: serde_json::Map<String, Value>, _: ToolCx| {
                    std::future::pending::<Result<ToolOutput, ToolError>>()
                },
            )
            .unwrap(),
        )
        .unwrap();
    let worker = Agent::builder(model.clone(), Arc::new(InMemorySessions::new()))
        .tools(inner.build().unwrap())
        .prompt_cache(suada_agent::PromptCache::Off)
        .build();
    let tasks = AsyncTasks::builder(sessions)
        .worker("writer", "Writes.", worker)
        .build();
    let mut tools = Registry::builder();
    tasks.register(&mut tools).unwrap();
    let tools = tools.build().unwrap();

    let mut started: Vec<String> = Vec::new();
    for (i, step) in case.steps.iter().enumerate() {
        let at = format!("{}: step {i} ({})", case.name, step.tool);
        if step.tool == "settle" {
            tasks.shutdown().await;
            continue;
        }
        let mut args = step.args.clone();
        for (n, id) in started.iter().enumerate() {
            args = args.replace(&format!("TASK-{}", n + 1), id);
        }
        let (out, events) = call(&tools, step, &args).await;
        assert!(events.is_empty(), "{at}");
        if let Ok(text) = &out
            && let Some((_, id)) = text.split_once("started. task_id: ")
        {
            started.push(id.to_owned());
        }
        let label = |mut text: String| {
            for (n, id) in started.iter().enumerate() {
                text = text.replace(id, &format!("TASK-{}", n + 1));
            }
            Value::String(text)
        };
        match out {
            Ok(text) => assert_same(&step.result.clone().into(), &label(text), &at),
            Err(err) => assert_eq!(label(err), Value::String(reworded(&step.error)), "{at}"),
        }
    }
    if let Some(opening) = &case.opening {
        let sent = model.take();
        compare(opening, sent[0].clone(), &mut Labels::default(), &case.name);
    }
}

#[tokio::test]
async fn background_task_tools_match_go() {
    let cases: Vec<AsyncCase> = cases("agent", "agent.async_tasks");
    assert!(cases.len() >= 4, "found {}", cases.len());
    for case in &cases {
        let replayed = tokio::time::timeout(Duration::from_secs(60), replay_async(case));
        replayed.await.expect("the replay hung");
    }
}

#[tokio::test]
async fn task_list_tools_match_go() {
    let steps: Vec<Step> = cases("tools", "tools.task_list");
    assert!(steps.len() >= 10, "found {}", steps.len());
    let mut tools = Registry::builder();
    register_task_list(&mut tools, Arc::new(InMemoryTaskLists::new())).unwrap();
    let tools = tools.build().unwrap();
    for (i, step) in steps.iter().enumerate() {
        let at = format!("step {i} ({})", step.tool);
        let (out, events) = call(&tools, step, &step.args).await;
        match out {
            Ok(text) => {
                let parse = |text: &str| serde_json::from_str::<Value>(text).unwrap();
                assert_eq!(parse(&text), parse(&step.result), "{at}");
            }
            Err(err) => assert_eq!(err, step.error, "{at}"),
        }
        let mut events = serde_json::to_value(&events).unwrap();
        let mut want = Value::Array(step.events.clone());
        normalize(&mut events);
        normalize(&mut want);
        assert_eq!(events, want, "{at}");
    }
}
