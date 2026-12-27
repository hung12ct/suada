//! [`Transcript`]: the record of one turn.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt as _;
use serde::{Deserialize, Serialize};
use suada_core::event::{ErrorEvent, Event, EventKind, LimitKind};
use suada_core::{Message, Role, TokenUsage};
use tokio::time::{Instant, timeout, timeout_at};

use crate::Error;
use crate::target::Target;

/// What one turn of a trial did.
///
/// Serializes to JSON, so a run can be saved ([`write_transcripts`]) and
/// [graded again](crate::regrade) later. It holds what the user, the model
/// and the tools said.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Transcript {
    /// The task.
    pub task_id: String,
    /// The trial, from 1.
    pub trial: u32,
    /// The turn, from 0.
    pub turn_index: usize,
    /// The session the trial used.
    pub session_key: String,
    /// What the user said.
    pub input: Message,
    /// The text of the last model response, or the self-critique revision
    /// that replaced it. What the model said before calling tools is left
    /// out.
    pub final_answer: String,
    /// The tool calls that ran, in order, those of sub-agents included, and
    /// those a person answered in the tool's place.
    /// One that was refused is not here: see [`approvals`](Self::approvals)
    /// for those a person did not allow.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
    /// The calls that stopped for a person and were not approved, those of
    /// sub-agents included.
    #[serde(default, rename = "hitl", skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<ApprovalRecord>,
    /// What the turn's model calls used, those of sub-agents not included.
    pub usage: TokenUsage,
    /// What the run cost, if the agent has prices or its provider bills.
    #[serde(default)]
    pub cost_usd: f64,
    /// The model the run was priced as.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// How long the agent took.
    #[serde(with = "nanos")]
    pub latency: Duration,
    /// Why the run failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// How the run ended.
    #[serde(rename = "terminated_by")]
    pub end: End,
    /// Why the record is not whole, through no fault of the agent: its tool
    /// results could not be read. A turn with such a record is an
    /// [error](crate::Outcome::Error) whatever its grades.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete: Option<String>,
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum End {
    /// With an answer.
    Done,
    /// With an error.
    Error,
    /// At the iteration cap.
    MaxIters,
    /// At another limit, such as the tool-call cap or the model's output
    /// limit.
    LimitExhausted,
    /// Out of time: the trial's timeout passed.
    #[serde(alias = "ctx")]
    Timeout,
}

impl fmt::Display for End {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl End {
    /// The name used in JSON, such as `max_iters`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Error => "error",
            Self::MaxIters => "max_iters",
            Self::LimitExhausted => "limit_exhausted",
            Self::Timeout => "timeout",
        }
    }
}

/// One tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCallRecord {
    /// The call's correlation ID.
    pub id: String,
    /// The tool.
    pub name: String,
    /// The arguments, as JSON text.
    #[serde(default)]
    pub args: String,
    /// The call was started while the model was still writing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reused: bool,
    /// The sub-agent that made the call; `None` for the agent itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// What the model read back. `None` when it is not known: the call has
    /// no result, a sub-agent made it, or the target keeps no history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
}

impl ToolCallRecord {
    /// A call of `name` by the agent itself, without a result.
    pub fn new(id: impl Into<String>, name: impl Into<String>, args: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            args: args.into(),
            reused: false,
            source: None,
            result: None,
        }
    }
}

/// A call that stopped for a person's approval and did not get it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ApprovalRecord {
    /// The tool.
    pub tool: String,
    /// The arguments, as JSON text.
    #[serde(default)]
    pub args: String,
    /// What came of it.
    #[serde(rename = "kind")]
    pub outcome: ApprovalOutcome,
    /// The sub-agent that made the call; `None` for the agent itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

impl ApprovalRecord {
    /// A call of `tool` by the agent itself.
    pub fn new(tool: impl Into<String>, args: impl Into<String>, outcome: ApprovalOutcome) -> Self {
        Self {
            tool: tool.into(),
            args: args.into(),
            outcome,
            source: None,
        }
    }
}

/// Why a call was not approved. An approved call runs like any other and
/// leaves no record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ApprovalOutcome {
    /// Nobody could be asked, or the decision was deferred.
    Required,
    /// A person said no.
    Denied,
    /// Nobody answered in time.
    TimedOut,
}

impl fmt::Display for ApprovalOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl ApprovalOutcome {
    /// The name used in JSON, such as `timed_out`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Denied => "denied",
            Self::TimedOut => "timed_out",
        }
    }
}

/// How long reading the tool results may take after a run: a store that
/// hangs must not hang the suite.
const HISTORY_TIMEOUT: Duration = Duration::from_secs(30);

/// What a transcript is while its run goes on.
const UNFINISHED: &str = "the run did not come to an end";

impl Transcript {
    /// A transcript of a turn that answered `final_answer` and did nothing
    /// else, to test a grader with; set the other fields as needed.
    pub fn new(input: Message, final_answer: impl Into<String>) -> Self {
        Self {
            task_id: String::new(),
            trial: 1,
            turn_index: 0,
            session_key: String::new(),
            input,
            final_answer: final_answer.into(),
            tool_calls: Vec::new(),
            approvals: Vec::new(),
            usage: TokenUsage::default(),
            cost_usd: 0.0,
            model: None,
            latency: Duration::ZERO,
            error: None,
            end: End::Done,
            incomplete: None,
        }
    }

    /// Runs `target` on the input until it ends, or for as long as `limit`,
    /// and notes what it does. A run that fails leaves an
    /// [`error`](Self::error); one that panics leaves what came before, and
    /// is [unfinished](Self::is_unfinished).
    pub(crate) async fn capture(&mut self, target: &dyn Target, limit: Option<Duration>) {
        if limit == Some(Duration::ZERO) {
            return self.run_out_of_time();
        }
        self.incomplete = Some(UNFINISHED.to_owned());
        let start = Instant::now();
        // One too far away to express is none.
        let deadline = limit.and_then(|limit| start.checked_add(limit));
        let key = self.session_key.clone();
        let mut events = target.run(&key, self.input.clone());
        let mut answer = Answer::default();
        loop {
            // Checked first: a stream that always has an event ready would
            // never let the timer have its turn.
            let next = match deadline {
                Some(at) if Instant::now() >= at => Err(OutOfTime),
                Some(at) => timeout_at(at, events.next()).await.map_err(|_| OutOfTime),
                None => Ok(events.next().await),
            };
            match next {
                Ok(Some(event)) => {
                    self.absorb(event, &mut answer);
                    // Not waiting for the stream to close: over a network it
                    // may stay open.
                    if answer.ended {
                        break;
                    }
                }
                Ok(None) => {
                    self.fail("the run stopped without an end");
                    break;
                }
                Err(OutOfTime) => {
                    self.run_out_of_time();
                    break;
                }
            }
        }
        // Stops a run cut off by the deadline before its history is read.
        drop(events);
        self.latency = start.elapsed();
        // Said before calling a tool, and nothing after it.
        if !answer.stale {
            self.final_answer = answer.text;
        }
        self.incomplete = None;
        if !self.tool_calls.is_empty() {
            self.read_results(target).await;
        }
    }

    fn run_out_of_time(&mut self) {
        self.end = End::Timeout;
        self.error = Some("the trial ran out of time".to_owned());
    }

    /// Whether its run panicked.
    pub(crate) fn is_unfinished(&self) -> bool {
        self.incomplete.as_deref() == Some(UNFINISHED)
    }

    /// Takes in one event. Of a sub-agent's, only its tool calls and
    /// approvals.
    fn absorb(&mut self, event: Event, answer: &mut Answer) {
        let own = event.source.is_none();
        if own
            && answer.calling
            && matches!(
                event.kind,
                EventKind::Usage(_)
                    | EventKind::ActionRequired(_)
                    | EventKind::HitlDenied(_)
                    | EventKind::HitlTimedOut(_)
            )
        {
            // The response is over. Its call may never get a `ToolCall`
            // event: a refused one has none.
            answer.called_tools();
        }
        let source = event.source;
        let mut approval = |tool: String, args: String, outcome, source: Option<Arc<str>>| {
            self.approvals.push(ApprovalRecord {
                source: source.as_deref().map(str::to_owned),
                ..ApprovalRecord::new(tool, args, outcome)
            });
        };
        match event.kind {
            EventKind::ToolCall(call) => {
                if own {
                    answer.called_tools();
                }
                self.tool_calls.push(ToolCallRecord {
                    reused: call.reused,
                    source: source.as_deref().map(str::to_owned),
                    ..ToolCallRecord::new(call.id, call.name, call.args)
                });
            }
            EventKind::ActionRequired(e) => {
                approval(e.tool, e.args, ApprovalOutcome::Required, source);
            }
            EventKind::HitlDenied(e) => approval(e.tool, e.args, ApprovalOutcome::Denied, source),
            EventKind::HitlTimedOut(e) => {
                approval(e.tool, e.args, ApprovalOutcome::TimedOut, source);
            }
            _ if !own => {}
            EventKind::Content(c) => answer.append(&c.text),
            EventKind::ToolCallReady(_) => {
                answer.stale = true;
                answer.calling = true;
            }
            EventKind::Reflected(r) => answer.text = r.text,
            EventKind::Usage(u) => self.usage += u.usage,
            EventKind::RunCost(cost) => {
                self.cost_usd += cost.usd;
                self.model = cost.model.or(self.model.take());
            }
            EventKind::MaxItersReached(_) => self.end = End::MaxIters,
            EventKind::LimitExhausted(limit) => {
                self.end = match limit.kind {
                    LimitKind::MaxIters => End::MaxIters,
                    _ => End::LimitExhausted,
                };
            }
            EventKind::Error(e) => {
                answer.ended = true;
                self.fail(&e.message);
            }
            EventKind::Done(_) => answer.ended = true,
            _ => {}
        }
    }

    /// Fills in the tool results from the session's history, by
    /// correlation ID. A sub-agent's are not in it.
    async fn read_results(&mut self, target: &dyn Target) {
        let history = match timeout(HISTORY_TIMEOUT, target.history(&self.session_key)).await {
            Ok(Ok(Some(history))) => history,
            Ok(Ok(None)) => return,
            // Without the results a grader would judge what it cannot see.
            Ok(Err(err)) => {
                let why = ErrorEvent::message_for(&*err);
                self.incomplete = Some(format!("reading the tool results: {why}"));
                return;
            }
            Err(_) => {
                self.incomplete = Some("reading the tool results: no answer".to_owned());
                return;
            }
        };
        let mut results: HashMap<String, String> = history
            .into_iter()
            .filter(|m| m.role == Role::Tool)
            .filter_map(|m| Some((m.correlation_id?, m.content)))
            .collect();
        for call in &mut self.tool_calls {
            call.result = results.remove(&call.id);
        }
    }

    /// Notes a failure; the first one is the cause of the others.
    fn fail(&mut self, why: &str) {
        self.error.get_or_insert_with(|| why.to_owned());
        if self.end == End::Done {
            self.end = End::Error;
        }
    }
}

struct OutOfTime;

/// The answer as [`Agent::answer`](suada_agent::Agent::answer) defines it.
#[derive(Default)]
struct Answer {
    text: String,
    /// The text so far belongs to a response that called tools.
    stale: bool,
    /// The response under way calls tools; more text of it may follow.
    calling: bool,
    /// The run said that it was over.
    ended: bool,
}

impl Answer {
    /// A response that called tools is over: its text was no answer.
    fn called_tools(&mut self) {
        self.stale = true;
        self.calling = false;
    }

    fn append(&mut self, text: &str) {
        if std::mem::take(&mut self.stale) {
            self.text.clear();
        }
        self.text.push_str(text);
    }
}

/// Writes transcripts as JSON, one a line. Reads each as it is written, so
/// they need not be in memory together.
///
/// # Errors
///
/// When `out` fails.
pub fn write_transcripts<'a>(
    out: impl Write,
    transcripts: impl IntoIterator<Item = &'a Transcript>,
) -> io::Result<()> {
    let mut out = io::BufWriter::new(out);
    for transcript in transcripts {
        serde_json::to_writer(&mut out, transcript)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}

/// Reads what [`write_transcripts`] wrote; empty lines are ignored.
///
/// # Errors
///
/// [`Error::Read`] when `input` fails, [`Error::Transcript`] when a line
/// does not decode.
pub fn read_transcripts(input: impl BufRead) -> Result<Vec<Transcript>, Error> {
    let mut transcripts = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.map_err(Error::Read)?;
        if line.trim().is_empty() {
            continue;
        }
        let transcript = serde_json::from_str(&line).map_err(|source| Error::Transcript {
            line: n + 1,
            source,
        })?;
        transcripts.push(transcript);
    }
    Ok(transcripts)
}

/// Durations as whole nanoseconds, as events have them.
pub(crate) mod nanos {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(d: &Duration, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_u64(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Duration, D::Error> {
        u64::deserialize(de).map(Duration::from_nanos)
    }
}
