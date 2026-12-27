//! The agent the page talks to, and what the page shows of it.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use suada::agent::{ApprovalRequest, Decision, HookError, MemoryConfig, PlanProposal, RunStart};
use suada::builtin::{Egress, ReadUrl, Tavily, WebSearch};
use suada::memory::NoteStore;
use suada::notes::InMemoryNotes;
use suada::prelude::*;
use suada::tools::{InMemoryTaskLists, TaskListStore, register_task_list};

use crate::model::Model;
use crate::prompts::Prompts;
use crate::tools::{MadeUpSearch, register_notes, save_report};
use crate::traces::Traces;
use crate::{Error, setting};

const PROMPT: &str = "You are a research assistant. Open with the finding, compare in a markdown \
table, and cite each source inline as [title](url). Say so when the evidence is thin; never invent \
a fact or a source. Have the claim your answer rests on checked by fact_checker. Use remember when \
the user tells you something about themselves. For work of more than two steps, \
make a task per step with create_task and keep it current with update_task. The steps of a plan the \
user approved are tasks already: list_tasks gives their IDs. \
Call save_report only when asked for a report.";

/// Opens the fact checker's system prompt; the scripted model knows it by
/// this.
pub(crate) const CHECKER_PROMPT: &str = "You are a fact checker.";

/// How long an approval, or a plan, waits for an answer.
const APPROVAL_TIMEOUT: Duration = Duration::from_secs(300);
/// The longest message taken, in bytes.
const MAX_MESSAGE: usize = 32 * 1024;

/// The agent with the stores it writes to. Cloning shares them.
#[derive(Clone)]
pub struct Cockpit {
    /// Answers the chats.
    pub(crate) agent: Agent,
    /// What it may call, as the page lists it.
    pub(crate) tools: Registry,
    /// The model's name.
    pub model: String,
    /// What it remembers, a scope per session.
    pub(crate) notes: Arc<dyn NoteStore>,
    /// Its task list, one per session.
    pub(crate) tasks: Arc<dyn TaskListStore>,
    /// The questions waiting on the user.
    pub(crate) prompts: Prompts,
    /// What its runs did. Empty unless [`Traces::layer`] is installed.
    pub(crate) traces: Traces,
}

impl fmt::Debug for Cockpit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the stores are trait objects.
        f.debug_struct("Cockpit")
            .field("model", &self.model)
            .field("tools", &self.tools.len())
            .finish_non_exhaustive()
    }
}

impl Cockpit {
    /// An agent on `model`, keeping everything in memory.
    ///
    /// # Errors
    ///
    /// When a tool cannot be set up: a malformed Tavily key.
    pub fn new(model: Model, traces: Traces) -> Result<Self, Error> {
        let notes: Arc<dyn NoteStore> = Arc::new(InMemoryNotes::new());
        let tasks: Arc<dyn TaskListStore> = Arc::new(InMemoryTaskLists::new());
        let prompts = Prompts::default();

        let lookups = lookups(model.offline)?;
        let checker = InMemorySessions::new().with_system_prompt(format!(
            "{CHECKER_PROMPT} Look for sources independent of each other, and answer in two \
             sentences: whether the claim holds, and on what evidence."
        ));
        let checker = Agent::builder(Arc::clone(&model.llm), Arc::new(checker))
            .tools(lookups.clone())
            .build();

        let mut tools = lookups.to_builder();
        tools.register(SubAgent::new(
            "fact_checker",
            "Checks one claim against independent sources. Give it the claim in full.",
            checker,
        )?)?;
        tools.register(save_report()?)?;
        register_notes(&mut tools, &notes)?;
        register_task_list(&mut tools, Arc::clone(&tasks))?;
        let tools = tools.build()?;

        let sessions = Arc::new(InMemorySessions::new().with_system_prompt(PROMPT));
        let calls = prompts.clone();
        let plans = (prompts.clone(), Arc::clone(&tasks));
        let agent = Agent::builder(model.llm, sessions)
            .name("research_assistant")
            .tools(tools.clone())
            .memory(Arc::clone(&notes), MemoryConfig::new())
            .before_run(|run: RunStart<'_>| std::future::ready(screen(&run)))
            .approver(move |request: ApprovalRequest| {
                let prompts = calls.clone();
                async move { prompts.ask_call(request).await }
            })
            .plan_approver(move |plan: PlanProposal| {
                let (prompts, tasks) = plans.clone();
                async move { review(&prompts, &*tasks, plan).await }
            })
            .approval_timeout(APPROVAL_TIMEOUT)
            .build();
        Ok(Self {
            agent,
            tools,
            model: model.name,
            notes,
            tasks,
            prompts,
            traces,
        })
    }
}

/// The tools that only read: made up for the scripted model, else the web,
/// searched when there is a key for it.
fn lookups(offline: bool) -> Result<Registry, Error> {
    let mut tools = Registry::builder();
    if offline {
        tools.register(WebSearch::new(MadeUpSearch)?)?;
        return Ok(tools.build()?);
    }
    if let Some(key) = setting("TAVILY_API_KEY") {
        let tavily = Tavily::new(key).map_err(|err| format!("TAVILY_API_KEY: {err}"))?;
        tools.register(WebSearch::new(tavily)?)?;
    }
    tools.register(ReadUrl::new(Egress::public())?)?;
    Ok(tools.build()?)
}

/// Has the user review a plan, and makes its steps tasks once they agree.
async fn review(prompts: &Prompts, tasks: &dyn TaskListStore, plan: PlanProposal) -> Decision {
    let session = Arc::clone(&plan.session_key);
    let steps = steps(&plan.plan);
    // The agent's approval timeout is for tool calls alone.
    let asked = tokio::time::timeout(APPROVAL_TIMEOUT, prompts.ask_plan(plan));
    let decision = asked.await.unwrap_or(Decision::Deny);
    if decision == Decision::Approve {
        for step in steps {
            if let Err(err) = tasks.create(&session, &step, "").await {
                // The plan stands without them.
                tracing::warn!(error = %err, "demo: a plan's step did not become a task");
            }
        }
    }
    decision
}

/// The top-level bullets of a plan, or its numbered lines.
fn steps(plan: &str) -> Vec<String> {
    plan.lines()
        .filter_map(|line| {
            let digits = line.trim_start_matches(|c: char| c.is_ascii_digit());
            let numbered = digits.len() < line.len();
            let step = if numbered {
                digits.strip_prefix(". ").or(digits.strip_prefix(") "))
            } else {
                line.strip_prefix("- ").or(line.strip_prefix("* "))
            };
            Some(step?.trim().to_owned()).filter(|step| !step.is_empty())
        })
        .collect()
}

/// Refuses a message before the model sees it.
fn screen(run: &RunStart<'_>) -> Result<(), HookError> {
    let Some(input) = run.input else {
        return Ok(());
    };
    if input.content.trim().is_empty() {
        return Err(HookError::msg("the message is empty"));
    }
    if input.content.len() > MAX_MESSAGE {
        return Err(HookError::msg("the message is longer than 32 KB"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plans_steps_are_its_top_level_items() {
        let plan =
            "Plan:\n- Tìm nguồn\n  - detail\n* Read them \n- \n1. Compare\n12) Write\n2024 was";
        assert_eq!(steps(plan), ["Tìm nguồn", "Read them", "Compare", "Write"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_plan_nobody_reviews_is_denied_in_the_end() {
        let tasks = InMemoryTaskLists::new();
        let plan = PlanProposal::new("- a", "{}").with_session("s");
        let decision = review(&Prompts::default(), &tasks, plan).await;
        assert_eq!(decision, Decision::Deny);
        assert_eq!(tasks.list("s").await.unwrap(), []);
    }
}
