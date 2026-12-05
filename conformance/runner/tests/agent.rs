//! Phase 4a gate: the agent loop streams the same events, sends the same
//! requests and stores the same history as the Go reference's `AgentLoop`.
//!
//! Each fixture case is data (script, tools, seed, inputs), so this test
//! builds the Rust setup from it rather than restating it. Two documented
//! departures are mapped before comparing:
//! - Go reports an unknown tool with a non-terminal `error` event; Rust
//!   keeps `error` terminal and reports it as a `thought` with the same text.
//! - Error messages carry the whole chain in both, but the provider and
//!   store layers word their own errors, so a terminal error must match
//!   Go's agent layer at the start and Go's root cause at the end.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

use futures_executor::block_on;
use futures_util::StreamExt as _;
use serde::Deserialize;
use serde_json::Value;
use suada_agent::Agent;
use suada_conformance::{fixtures_root, load_dir, normalize};
use suada_core::{
    BoxFuture, BoxStream, Delta, GenerateRequest, LlmError, LlmProvider, Message, SessionError,
    SessionManager, TokenUsage, ToolCall,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, ToolError};

const SESSION: &str = "s-1";

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    max_iters: u32,
    seed: Option<Vec<Message>>,
    script: Option<Vec<TurnSpec>>,
    tools: Option<Vec<ToolSpec>>,
    save_error: Option<String>,
    inputs: Vec<String>,
    runs: Vec<Run>,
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

#[derive(Debug, Deserialize)]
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
}

#[derive(Debug, Deserialize)]
struct Run {
    events: Vec<Value>,
    requests: Vec<Vec<Value>>,
    history: Vec<Value>,
}

impl TurnSpec {
    fn to_turn(&self) -> Turn {
        if !self.error.is_empty() {
            let text = self.error.clone();
            return Turn::fail(move || LlmError::Transport {
                provider: "llmfake",
                source: text.clone().into(),
            });
        }
        let mut deltas = Vec::new();
        if !self.content.is_empty() {
            deltas.push(Delta::Text(self.content.clone()));
        }
        deltas.extend(
            self.tool_calls
                .iter()
                .map(|c| Delta::ToolCall(ToolCall::new(&c.id, &c.name, &c.args))),
        );
        deltas.extend(self.usage.map(Delta::Usage));
        Turn::deltas(deltas)
    }
}

impl ToolSpec {
    fn to_tool(&self) -> FakeTool {
        let tool = FakeTool::new(&self.name).with_descriptor(|d| {
            d.with_inline(self.inline)
                .with_confirmation(self.requires_confirmation)
        });
        if self.error.is_empty() {
            tool.with_result(&self.result)
        } else {
            let text = self.error.clone();
            tool.with_error(move || ToolError::other(text.clone()))
        }
    }
}

/// Keeps a copy of every message list it is sent.
struct Recording {
    inner: ScriptedProvider,
    sent: Mutex<Vec<Vec<Message>>>,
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
            backend: "failing",
            source: self.error.clone().into(),
        };
        Box::pin(std::future::ready(Err(err)))
    }
}

/// Maps random correlation IDs to `corr-1`, `corr-2`, … by first
/// appearance, as the harness does.
#[derive(Default)]
struct Correlation(HashMap<String, String>);

impl Correlation {
    fn stable(&mut self, id: &mut Value) {
        let Some(raw) = id.as_str() else { return };
        let next = self.0.len() + 1;
        let stable = self
            .0
            .entry(raw.to_owned())
            .or_insert_with(|| format!("corr-{next}"));
        *id = Value::String(stable.clone());
    }

    fn event(&mut self, ev: &mut Value) {
        let key = match ev["type"].as_str() {
            Some("tool_call") => "id",
            Some("tool_progress") => "tool_call_id",
            _ => return,
        };
        self.stable(&mut ev["payload"][key]);
    }

    fn history(&mut self, msgs: &mut [Value]) {
        for msg in msgs {
            if let Some(id) = msg.get_mut("correlation_id") {
                self.stable(id);
            }
        }
    }
}

fn values(msgs: &[Message]) -> Vec<Value> {
    msgs.iter()
        .map(|m| {
            let mut v = serde_json::to_value(m).unwrap();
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
        if w["type"] == "error" {
            let text = |v: &Value| v["payload"]["message"].as_str().unwrap().to_owned();
            assert_error_message(&text(w), &text(g), &format!("{label}: event {i}"));
        } else {
            assert_eq!(g, w, "{label}: event {i}");
        }
    }
}

fn replay(case: &Case) {
    let llm = Arc::new(Recording {
        inner: ScriptedProvider::new(case.script.iter().flatten().map(TurnSpec::to_turn)),
        sent: Mutex::new(Vec::new()),
    });
    let store = InMemorySessions::new();
    if let Some(seed) = &case.seed {
        block_on(store.save_history(SESSION, seed)).unwrap();
    }
    let sessions: Arc<dyn SessionManager> = match &case.save_error {
        Some(error) => Arc::new(FailingSaves {
            inner: store,
            error: error.clone(),
        }),
        None => Arc::new(store),
    };
    let mut tools = Registry::builder();
    for spec in case.tools.iter().flatten() {
        tools.register(spec.to_tool()).unwrap();
    }
    let agent = Agent::builder(llm.clone(), Arc::clone(&sessions))
        .tools(tools.build().unwrap())
        .max_iters(NonZeroU32::new(case.max_iters).unwrap())
        .build();

    assert_eq!(case.inputs.len(), case.runs.len(), "{}", case.name);
    let mut ids = Correlation::default();
    for (n, (input, want)) in case.inputs.iter().zip(&case.runs).enumerate() {
        let label = format!("{}[{n}]", case.name);
        let events = block_on(agent.run(SESSION, Message::user(input)).collect::<Vec<_>>());
        let mut got_events: Vec<Value> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .collect();
        for ev in &mut got_events {
            ids.event(ev);
        }
        assert_events(
            &normalized(want.events.clone()),
            &normalized(got_events),
            &label,
        );

        let sent = std::mem::take(&mut *llm.sent.lock().unwrap());
        assert_eq!(sent.len(), want.requests.len(), "{label}: request count");
        for (i, (req, want_req)) in sent.iter().zip(&want.requests).enumerate() {
            let mut got = values(req);
            ids.history(&mut got);
            assert_eq!(got, normalized(want_req.clone()), "{label}: request {i}");
        }

        let mut history = values(&block_on(sessions.history(SESSION)).unwrap());
        ids.history(&mut history);
        assert_eq!(
            history,
            normalized(want.history.clone()),
            "{label}: history"
        );
    }
}

#[test]
fn agent_loop_matches_go() {
    let fixture = load_dir(&fixtures_root().join("agent"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "agent.loop")
        .unwrap_or_else(|| panic!("no agent.loop fixture; run the Go harness"));
    let cases: Vec<Case> = serde_json::from_value(fixture.payload).unwrap();
    assert!(cases.len() >= 13, "fixture lost cases");
    for case in &cases {
        replay(case);
    }
}
