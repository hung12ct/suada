//! The model the demo talks to: one of the providers when the environment
//! names it, else a scripted stand-in that needs no key and no network.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures_util::stream;
use serde::Deserialize;
use serde_json::json;
use suada::event::{TaskListItem, TaskListStatus};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;
use suada::{BoxStream, Delta};

use crate::agent::CHECKER_PROMPT;
use crate::{Error, setting};

const OFFLINE: &str = "scripted";

/// A provider and what to call it.
pub struct Model {
    /// Answers the requests.
    pub llm: Arc<dyn LlmProvider>,
    /// The name shown to the user.
    pub name: String,
    /// Whether it is the scripted one, so its tools must be made up too.
    pub offline: bool,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the provider is a trait object.
        f.debug_struct("Model")
            .field("name", &self.name)
            .field("offline", &self.offline)
            .finish_non_exhaustive()
    }
}

impl Model {
    /// The provider `SUADA_DEMO_PROVIDER` names (`anthropic`, `openai` or
    /// `gemini`; its key comes from its usual variable), running
    /// `SUADA_DEMO_MODEL` or its default model. Unset: the scripted model,
    /// pausing `pace` between words.
    ///
    /// # Errors
    ///
    /// An unknown provider, or one without its key.
    pub fn from_env(pace: Duration) -> Result<Self, Error> {
        let model = setting("SUADA_DEMO_MODEL");
        let provider = setting("SUADA_DEMO_PROVIDER").unwrap_or_default();
        let llm: Arc<dyn LlmProvider> = match provider.as_str() {
            "" | OFFLINE => return Ok(Self::offline(pace)),
            "anthropic" => {
                let builder = Anthropic::builder();
                Arc::new(match &model {
                    Some(model) => builder.model(model).build()?,
                    None => builder.build()?,
                })
            }
            "openai" => {
                let builder = OpenAi::builder();
                Arc::new(match &model {
                    Some(model) => builder.model(model).build()?,
                    None => builder.build()?,
                })
            }
            "gemini" => {
                let builder = Gemini::builder();
                Arc::new(match &model {
                    Some(model) => builder.model(model).build()?,
                    None => builder.build()?,
                })
            }
            other => {
                return Err(format!(
                    "SUADA_DEMO_PROVIDER is {other:?}; use anthropic, openai, gemini or {OFFLINE}"
                )
                .into());
            }
        };
        let name = llm
            .target(&GenerateRequest::new(&[]))
            .map_or(provider, |target| target.model.to_owned());
        Ok(Self {
            llm,
            name,
            offline: false,
        })
    }

    /// The scripted model. It reads the conversation, so any number of
    /// sessions can talk to it.
    pub fn offline(pace: Duration) -> Self {
        let turn = Turn::func(move |request| paced(reply(request), pace));
        let llm = ScriptedProvider::new([])
            .with_default(turn)
            .with_target("suada", OFFLINE);
        Self {
            llm: Arc::new(llm),
            name: OFFLINE.to_owned(),
            offline: true,
        }
    }
}

/// `deltas`, text cut into words, each after a pause.
fn paced(deltas: Vec<Delta>, pace: Duration) -> BoxStream<'static, Result<Delta, LlmError>> {
    let mut words = VecDeque::new();
    for delta in deltas {
        match delta {
            Delta::Text(text) => {
                words.extend(
                    text.split_inclusive(' ')
                        .map(|word| Delta::Text(word.to_owned())),
                );
            }
            other => words.push_back(other),
        }
    }
    Box::pin(stream::unfold(words, move |mut words| async move {
        let delta = words.pop_front()?;
        if !pace.is_zero() {
            tokio::time::sleep(pace).await;
        }
        Some((Ok(delta), words))
    }))
}

/// What the scripted model says next: decided by the user's last message
/// and the tools called since.
fn reply(request: &GenerateRequest<'_>) -> Vec<Delta> {
    let turn = LastTurn::of(request.messages);
    let mut deltas = if turn.for_checker {
        check(&turn)
    } else {
        research(request, &turn)
    };
    let written: usize = deltas
        .iter()
        .map(|delta| match delta {
            Delta::Text(text) | Delta::Thought(text) => text.len(),
            Delta::ToolCall(call) => call.arguments.len() + call.name.len(),
            _ => 0,
        })
        .sum();
    let read: usize = request.messages.iter().map(|m| m.content.len()).sum();
    // About four characters to a token.
    let usage = TokenUsage::new((read / 4) as u64, (written / 4) as u64);
    deltas.push(Delta::Usage(usage));
    deltas
}

/// The conversation since the user last spoke.
struct LastTurn<'a> {
    question: &'a str,
    since: &'a [Message],
    /// Asked of the fact checker, not of the agent the user talks to.
    for_checker: bool,
}

impl<'a> LastTurn<'a> {
    fn of(messages: &'a [Message]) -> Self {
        let at = messages.iter().rposition(|m| m.role == Role::User);
        let (question, since) = match at.and_then(|at| messages.get(at..)) {
            Some([user, since @ ..]) => (user.content.as_str(), since),
            _ => ("", messages),
        };
        Self {
            question,
            since,
            for_checker: messages
                .iter()
                .any(|m| m.role == Role::System && m.content.starts_with(CHECKER_PROMPT)),
        }
    }

    fn calls(&self) -> impl Iterator<Item = &'a ToolCall> {
        self.since.iter().flat_map(|m| &m.tool_calls)
    }

    fn called(&self, tool: &str) -> bool {
        self.calls().any(|call| call.name == tool)
    }

    /// The results of `tool`'s calls.
    fn results(&self, tool: &str) -> impl Iterator<Item = &'a Message> {
        let since = self.since;
        self.calls()
            .filter(move |call| call.name == tool)
            .filter_map(move |call| {
                since
                    .iter()
                    .find(|m| m.tool_call_id.as_deref() == Some(&call.id))
            })
    }

    fn asks_for(&self, words: &[&str]) -> bool {
        let question = self.question.to_lowercase();
        words.iter().any(|word| question.contains(word))
    }
}

/// A call of `tool`; `n` tells apart the calls of one reply.
fn call(turn: &LastTurn<'_>, n: usize, tool: &str, arguments: &serde_json::Value) -> Delta {
    let id = format!("call_{}_{n}", turn.since.len());
    Delta::ToolCall(ToolCall::new(id, tool, arguments.to_string()))
}

fn say(text: impl Into<String>) -> Vec<Delta> {
    vec![Delta::Text(text.into())]
}

fn think(thought: &str) -> Delta {
    Delta::Thought(thought.to_owned())
}

/// The fact checker: one search, one verdict.
fn check(turn: &LastTurn<'_>) -> Vec<Delta> {
    if turn.called("web_search") {
        return say("Confirmed: two independent sources agree with the claim.");
    }
    let query = json!({ "query": "async Rust server memory use, measured" });
    vec![
        think("Looking for a second source."),
        call(turn, 0, "web_search", &query),
    ]
}

fn research(request: &GenerateRequest<'_>, turn: &LastTurn<'_>) -> Vec<Delta> {
    if request.tools.iter().any(|t| t.name == "exit_plan_mode") {
        return plan(turn);
    }
    if turn.asks_for(&["remember"]) {
        return remember(turn);
    }
    if turn.asks_for(&["hello", "who are you", "what can you do"]) {
        return say(HELLO);
    }
    let planned = turn.called("exit_plan_mode");
    if planned && !turn.called("list_tasks") {
        return vec![
            think("The plan stands: its steps are my tasks."),
            call(turn, 0, "list_tasks", &json!({})),
        ];
    }
    if !turn.called("web_search") {
        let deeper = json!({ "query": format!("{} benchmarks", turn.question) });
        return vec![
            think("Two searches at once: the topic, and numbers on it."),
            call(turn, 0, "web_search", &json!({ "query": turn.question })),
            call(turn, 1, "web_search", &deeper),
        ];
    }
    if !turn.called("fact_checker") {
        let task = json!({
            "task_description": "Check: async Rust servers use less memory than most alternatives."
        });
        return vec![
            think("The headline number needs a second opinion."),
            call(turn, 0, "fact_checker", &task),
        ];
    }
    if turn.asks_for(&["report", "save"]) && !turn.called("save_report") {
        let report = json!({ "title": "Async Rust in production", "body": REPORT });
        return vec![
            think("Saving needs your approval."),
            call(turn, 0, "save_report", &report),
        ];
    }
    if planned && !turn.called("update_task") {
        return finish_tasks(turn);
    }
    if turn.results("save_report").any(|m| m.is_error) {
        return say(format!(
            "Not saved, as you wish. Here it is instead.\n\n{REPORT}"
        ));
    }
    say(REPORT)
}

fn plan(turn: &LastTurn<'_>) -> Vec<Delta> {
    if turn.called("exit_plan_mode") {
        return say("Tell me what to change and I will plan again.");
    }
    let plan = STEPS.map(|step| format!("- {step}")).join("\n");
    vec![
        think("Plan first, tools later."),
        call(turn, 0, "exit_plan_mode", &json!({ "plan": plan })),
    ]
}

fn remember(turn: &LastTurn<'_>) -> Vec<Delta> {
    if turn.called("remember") {
        return say(
            "Noted. It is in this session's memory, and I will read it before each answer.",
        );
    }
    // Lowercasing ASCII alone moves no byte, so the index holds.
    let word = "remember";
    let fact = turn
        .question
        .to_ascii_lowercase()
        .find(word)
        .and_then(|at| turn.question.get(at + word.len()..))
        .unwrap_or(turn.question)
        .trim();
    let fact = fact.strip_prefix("that ").unwrap_or(fact);
    let note = json!({ "key": "user.fact", "content": fact });
    vec![call(turn, 0, "remember", &note)]
}

fn finish_tasks(turn: &LastTurn<'_>) -> Vec<Delta> {
    #[derive(Deserialize)]
    struct Tasks {
        tasks: Vec<TaskListItem>,
    }
    turn.results("list_tasks")
        .filter_map(|m| serde_json::from_str::<Tasks>(&m.content).ok())
        .flat_map(|list| list.tasks)
        .filter(|task| task.status != TaskListStatus::Completed)
        .enumerate()
        .map(|(n, task)| {
            let done = json!({ "id": task.id, "status": "completed" });
            call(turn, n, "update_task", &done)
        })
        .collect()
}

const STEPS: [&str; 3] = [
    "Search for recent sources",
    "Have the headline claim checked",
    "Write the comparison",
];

const HELLO: &str = "I am a **scripted model**: no key, no network, the same answers every time. \
The loop around me is the real one, though. Try:\n\n\
- *Compare async runtimes and save a report* for an approval\n\
- *Remember that I prefer metric units* for memory\n\
- plan mode, for a plan you approve first";

const REPORT: &str = "## Async Rust in production\n\n\
Servers on **tokio** hold more connections in less memory than the usual alternatives \
([Async in production](https://example.com/async-in-production)).\n\n\
| Runtime | Memory per connection | p99 latency |\n\
|---|---|---|\n\
| tokio | 2 KB | 1.1 ms |\n\
| goroutines | 4 KB | 1.6 ms |\n\
| threads | 64 KB | 3.9 ms |\n\n\
> The gap widens with idle connections, not busy ones.\n\n\
The fact checker confirmed the claim. These figures are made up: \
the scripted model has no other kind.";

#[cfg(test)]
mod tests {
    use super::*;

    fn tools(deltas: &[Delta]) -> Vec<&str> {
        deltas
            .iter()
            .filter_map(|delta| match delta {
                Delta::ToolCall(call) => Some(call.name.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_new_question_starts_the_script_over() {
        let mut messages = vec![Message::user("compare")];
        let first = reply(&GenerateRequest::new(&messages));
        assert_eq!(tools(&first), ["web_search", "web_search"]);
        messages.push(Message::assistant("done"));
        messages.push(Message::user("compare again"));
        let next = reply(&GenerateRequest::new(&messages));
        assert_eq!(tools(&next), ["web_search", "web_search"]);
    }

    #[test]
    fn a_fact_is_kept_as_it_was_said() {
        for (said, fact) in [
            ("Remember that I like tea", "I like tea"),
            ("REMEMBER thatcher was PM", "thatcher was PM"),
            ("nhớ giúp: remember tôi thích trà", "tôi thích trà"),
        ] {
            let messages = [Message::user(said)];
            let next = reply(&GenerateRequest::new(&messages));
            let Delta::ToolCall(call) = &next[0] else {
                panic!("{next:?}");
            };
            let args: serde_json::Value = serde_json::from_str(&call.arguments).unwrap();
            assert_eq!(args["content"], fact, "{said}");
        }
    }
}
