//! [`SubAgent`]: an agent another agent calls as a tool.

use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::value::RawValue;
use suada_core::event::{Event, EventKind};
use suada_core::{BoxFuture, Message};
use suada_tools::{
    Error as ToolsError, EventSink, Tool, ToolCx, ToolDescriptor, ToolDisplay, ToolError,
    ToolErrorKind, ToolOutput, ToolSchema,
};

use crate::agent::Agent;
use crate::error::AgentError;
use crate::lineage::Lineage;
use crate::sink::{AnswerSink, Sink};
use crate::text;

/// An [`Agent`] another agent calls as a tool: it works on a task in a
/// conversation of its own and returns a report, so the caller's context
/// holds the answer and not the work.
///
/// The worker is an ordinary agent with its own model, tools, limits and
/// hooks; its system prompt is the one its session store seeds. A call
/// starts it on an empty history, which is never saved: the worker's store
/// is only read, and a call cut off leaves nothing behind.
///
/// While it runs, its events reach the caller's stream (and event hooks)
/// tagged `subagent:<name>`, with the user's session as their parent.
/// Nested workers add up: `subagent:a>subagent:b`. Its `done` or `error`
/// is one of them: the caller's run ends at the untagged one. The worker's
/// `emit_thoughts` and the caller's both filter its thoughts.
///
/// What the worker does not set it takes from the run that calls it:
///
/// - the [dynamic context](crate::AgentBuilder::dynamic_context), the
///   [approver](crate::AgentBuilder::approver) with its timeout (the
///   request names the worker in
///   [`source`](crate::ApprovalRequest::source); workers running side by
///   side can each have a prompt open), and the
///   [pricing](crate::AgentBuilder::pricing);
/// - the [budget](crate::AgentBuilder::budget) counts in any case: a
///   worker spends its caller's budget, and its own if it has one.
///
/// Budgets, memory scopes, dynamic context and tools
/// ([`ToolCx::session_key`]) see the user's session; the worker's hooks see
/// a key made up for the run. The caller's
/// [`RunCostEvent`](suada_core::event::RunCostEvent) covers its own calls,
/// and the worker's arrives tagged. A worker never defers approvals
/// ([`defer_approvals`](crate::AgentBuilder::defer_approvals)), since
/// nothing could resume it, and does not consolidate memory or profile the
/// user after a call.
///
/// ```
/// # futures_executor::block_on(async {
/// use std::sync::Arc;
///
/// use suada_agent::{Agent, SubAgent};
/// use suada_core::{Message, ToolCall};
/// use suada_history::InMemorySessions;
/// use suada_llm::fake::{ScriptedProvider, Turn};
/// use suada_tools::Registry;
///
/// let model = Arc::new(ScriptedProvider::new([Turn::text("Rust 1.0 came out in 2015.")]));
/// let prompt = InMemorySessions::new().with_system_prompt("You research facts.");
/// let researcher = Agent::builder(model, Arc::new(prompt)).build();
///
/// let mut tools = Registry::builder();
/// tools.register(SubAgent::new("researcher", "Researches one question.", researcher)?)?;
///
/// let args = r#"{"task_description":"When did Rust 1.0 come out?"}"#;
/// let model = Arc::new(ScriptedProvider::new([
///     Turn::tool_calls([ToolCall::new("c1", "researcher", args)]),
///     Turn::text("In 2015."),
/// ]));
/// let agent = Agent::builder(model, Arc::new(InMemorySessions::new()))
///     .tools(tools.build()?)
///     .build();
/// assert_eq!(agent.answer("s", Message::user("How old is Rust?")).await?, "In 2015.");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// # }).unwrap();
/// ```
#[derive(Debug)]
pub struct SubAgent {
    descriptor: ToolDescriptor,
    name: String,
    /// `subagent:<name>`, shared by every event forwarded.
    source: Arc<str>,
    agent: Agent,
}

#[derive(Deserialize, JsonSchema)]
struct Args {
    /// Detailed instructions for the worker sub-agent. It sees nothing of
    /// this conversation, so include everything it needs.
    task_description: String,
}

impl SubAgent {
    /// A tool called `name` that hands a task to `agent`. `description`
    /// tells the calling model what the worker is for.
    ///
    /// # Errors
    ///
    /// [`suada_tools::Error`] when the parameter schema cannot be built;
    /// it is fixed, so not in practice.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        agent: Agent,
    ) -> Result<Self, ToolsError> {
        let name = name.into();
        let schema = ToolSchema::for_type::<Args>()?;
        Ok(Self {
            descriptor: ToolDescriptor::new(name.clone(), description, schema),
            source: format!("subagent:{name}").into(),
            name,
            agent,
        })
    }

    /// Calls the tool `tool` instead of the worker's name, which still
    /// tags its events and its report.
    #[must_use]
    pub fn with_tool_name(mut self, tool: impl Into<String>) -> Self {
        self.descriptor.name = tool.into();
        self
    }

    /// Requires human approval per call.
    #[must_use]
    pub const fn with_confirmation(mut self, yes: bool) -> Self {
        self.descriptor.requires_confirmation = yes;
        self
    }

    /// Replaces the UI labels.
    #[must_use]
    pub fn with_display(mut self, display: ToolDisplay) -> Self {
        self.descriptor.display = display;
        self
    }

    async fn delegate(&self, args: &RawValue, cx: &ToolCx) -> Result<ToolOutput, ToolError> {
        let name = &self.name;
        let args: Args = serde_json::from_str(args.get())
            .map_err(|err| ToolError::user(format!("tools: {name}: invalid arguments: {err}")))?;
        let key = format!("subagent-{:016x}", fastrand::u64(..));
        let settings = self.agent.settings();
        let lineage = match cx.host::<Lineage>() {
            Some(caller) => caller.child(&self.source, key, settings),
            // Called outside a loop: there is nothing to inherit.
            None => Lineage::worker(Arc::clone(&cx.session_key), &self.source, key, settings),
        };
        let relay = Relay {
            cx,
            source: &self.source,
            emit_thoughts: self.agent.emits_thoughts(),
            answer: AnswerSink::default(),
            blocked: None,
        };
        let task = Message::user(text::sub_agent_task(name, &args.task_description));
        let (relay, result) = self.agent.run_into(relay, lineage, None, task).await;
        if let Err(err) = result {
            return Err(failure(name, err));
        }
        let report = relay.answer.text;
        let report = match relay.blocked {
            None => report,
            Some(Blocked::Denied(tool)) => text::sub_agent_denied(&tool, &report),
            Some(Blocked::TimedOut(tool, limit)) => {
                text::sub_agent_timed_out(&tool, limit, &report)
            }
        };
        Ok(ToolOutput::text(text::sub_agent_report(name, &report)))
    }
}

/// The error the caller's model reads: the whole chain, as it sees only
/// the message.
fn failure(name: &str, err: AgentError) -> ToolError {
    let kind = match &err {
        AgentError::Llm(llm) if llm.is_transient() => ToolErrorKind::Transient,
        _ => ToolErrorKind::Other,
    };
    let cause = suada_core::event::ErrorEvent::message_for(&err);
    ToolError::new(kind, format!("tools: sub-agent {name} failed: {cause}")).with_source(err)
}

impl Tool for SubAgent {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(self.delegate(args, cx))
    }
}

/// A worker's call a human did not let run.
enum Blocked {
    Denied(String),
    TimedOut(String, Duration),
}

/// Takes a worker's events: passes them up to the caller's stream, tagged,
/// and keeps what the report needs.
struct Relay<'a> {
    cx: &'a ToolCx,
    source: &'a Arc<str>,
    emit_thoughts: bool,
    answer: AnswerSink,
    /// The last call a human stopped.
    blocked: Option<Blocked>,
}

impl Relay<'_> {
    fn note(&mut self, kind: &EventKind) {
        match kind {
            // A nested worker's text arrives tagged and never gets here.
            EventKind::Content(c) => self.answer.append(&c.text),
            EventKind::Reflected(_) => self.answer.absorb(kind.clone()),
            EventKind::HitlDenied(e) => self.blocked = Some(Blocked::Denied(e.tool.clone())),
            EventKind::HitlTimedOut(e) => {
                self.blocked = Some(Blocked::TimedOut(e.tool.clone(), e.timeout));
            }
            _ => {}
        }
    }
}

impl Sink for Relay<'_> {
    async fn deliver(&mut self, ev: Event) {
        if ev.source.is_none() {
            self.note(&ev.kind);
        }
        if wanted(self.emit_thoughts, &ev) {
            let ev = ev.forwarded(self.source, &self.cx.session_key);
            self.cx.emit(ev).await;
        }
    }

    fn events(&self) -> Option<Arc<dyn EventSink>> {
        let up = Arc::clone(self.cx.events()?);
        Some(Arc::new(Forwarder {
            up,
            source: Arc::clone(self.source),
            owner: Arc::clone(&self.cx.session_key),
            emit_thoughts: self.emit_thoughts,
        }))
    }

    fn reply_superseded(&mut self) {
        self.answer.reply_superseded();
    }

    fn reply_called_tools(&mut self) {
        self.answer.reply_called_tools();
    }
}

fn wanted(emit_thoughts: bool, ev: &Event) -> bool {
    emit_thoughts || !matches!(ev.kind, EventKind::Thought(_))
}

/// Passes up what a worker's own tools emit.
struct Forwarder {
    up: Arc<dyn EventSink>,
    source: Arc<str>,
    owner: Arc<str>,
    emit_thoughts: bool,
}

impl EventSink for Forwarder {
    fn offer(&self, ev: Event) {
        if wanted(self.emit_thoughts, &ev) {
            self.up.offer(ev.forwarded(&self.source, &self.owner));
        }
    }

    fn push(&self, ev: Event) -> Option<u64> {
        if !wanted(self.emit_thoughts, &ev) {
            return None;
        }
        self.up.push(ev.forwarded(&self.source, &self.owner))
    }

    fn poll_taken(&self, ticket: u64, cx: &mut Context<'_>) -> Poll<()> {
        self.up.poll_taken(ticket, cx)
    }
}
