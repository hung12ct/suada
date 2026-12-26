//! [`Suite`], [`Task`], [`Turn`]: what to run.

use std::collections::HashSet;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;
use std::time::Duration;

use suada_core::{Message, Role};

use crate::Error;
use crate::grader::{Grader, contains};
use crate::trajectory::{Args, CallMatch, ExpectedCall, Trajectory};

/// A named collection of tasks and their defaults.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Suite {
    /// Names the report.
    pub name: String,
    /// The test cases; their IDs must differ.
    pub tasks: Vec<Task>,
    /// How often each task runs, unless it says otherwise. Default 1.
    pub trials: NonZeroU32,
    /// How long the agent may take over one trial, unless the task says
    /// otherwise; see [`Task::timeout`].
    pub timeout: Option<Duration>,
    /// How many trials run at once. Default 1.
    pub concurrency: NonZeroUsize,
    /// The share of decided tasks that must pass, above 0 and at most 1,
    /// for the suite to pass. Without one, every decided task must.
    pub pass_rate: Option<f64>,
}

impl Suite {
    /// A suite that runs each task once, one at a time.
    pub fn new(name: impl Into<String>, tasks: impl IntoIterator<Item = Task>) -> Self {
        Self {
            name: name.into(),
            tasks: tasks.into_iter().collect(),
            trials: NonZeroU32::MIN,
            timeout: None,
            concurrency: NonZeroUsize::MIN,
            pass_rate: None,
        }
    }

    /// Sets how often each task runs.
    #[must_use]
    pub const fn with_trials(mut self, trials: NonZeroU32) -> Self {
        self.trials = trials;
        self
    }

    /// Sets how long the agent may take over one trial.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Sets how many trials run at once.
    #[must_use]
    pub const fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// Sets the share of decided tasks that must pass, above 0 and
    /// at most 1.
    #[must_use]
    pub const fn with_pass_rate(mut self, rate: f64) -> Self {
        self.pass_rate = Some(rate);
        self
    }

    /// Every problem that would make the suite's result meaningless.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let mut issues = Vec::new();
        if self.tasks.is_empty() {
            issues.push("it has no tasks".to_owned());
        }
        let share = |share: Option<f64>| share.is_none_or(|s| s > 0.0 && s <= 1.0);
        if !share(self.pass_rate) {
            issues.push("the pass rate is not above 0 and at most 1".to_owned());
        }
        let mut seen = HashSet::with_capacity(self.tasks.len());
        for task in &self.tasks {
            let id = &task.id;
            if id.is_empty() {
                issues.push("a task has no ID".to_owned());
            } else if !seen.insert(id) {
                issues.push(format!("two tasks have the ID {id:?}"));
            }
            if !share(task.policy.min_score) {
                issues.push(format!(
                    "task {id:?}: the minimum score is not above 0 and at most 1"
                ));
            }
            if task.turns.iter().all(|turn| turn.graders.is_empty()) {
                issues.push(format!("task {id:?} has no graders, so it checks nothing"));
            }
        }
        if issues.is_empty() {
            Ok(())
        } else {
            Err(Error::InvalidSuite(issues))
        }
    }
}

/// One test case: a conversation, and what to check in it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Task {
    /// Names the task in reports; unique in its suite.
    pub id: String,
    /// The conversation. The turns of a trial share a session, so a later
    /// one can check what the agent remembers.
    pub turns: Vec<Turn>,
    /// How often to run it, if not as often as the suite says.
    pub trials: Option<NonZeroU32>,
    /// How long the agent may take over one trial, all turns together, if
    /// not as long as the suite says. A trial that takes longer fails.
    /// Grading is not counted.
    pub timeout: Option<Duration>,
    /// What makes the task pass.
    pub policy: PassPolicy,
}

impl Task {
    /// A task of several turns.
    pub fn new(id: impl Into<String>, turns: impl IntoIterator<Item = Turn>) -> Self {
        Self {
            id: id.into(),
            turns: turns.into_iter().collect(),
            trials: None,
            timeout: None,
            policy: PassPolicy::default(),
        }
    }

    /// A task of one turn: the user says `input`.
    pub fn single(
        id: impl Into<String>,
        input: impl Into<String>,
        graders: impl IntoIterator<Item = Arc<dyn Grader>>,
    ) -> Self {
        Self::new(id, [Turn::new(Message::user(input), graders)])
    }

    /// Sets how often to run it.
    #[must_use]
    pub const fn with_trials(mut self, trials: NonZeroU32) -> Self {
        self.trials = Some(trials);
        self
    }

    /// Sets how long the agent may take over one trial.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Sets what makes the task pass.
    #[must_use]
    pub const fn with_policy(mut self, policy: PassPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// A first draft of a task from a recorded session: each user message
    /// is a turn, which expects the tool calls that followed, in order and
    /// with their exact arguments, and an answer containing the one given.
    /// Loosen it by hand: a model seldom words an answer the same twice.
    /// Take out calls that were refused, too: a transcript has only those
    /// that ran.
    pub fn from_history(id: impl Into<String>, history: &[Message]) -> Self {
        let mut turns = Vec::new();
        // What comes before the first user message is in no turn.
        let starts: Vec<usize> = (0..history.len())
            .filter(|&i| history.get(i).is_some_and(|m| m.role == Role::User))
            .collect();
        for (n, &start) in starts.iter().enumerate() {
            let end = starts.get(n + 1).copied().unwrap_or(history.len());
            let Some([input, rest @ ..]) = history.get(start..end) else {
                continue;
            };
            let replies = || rest.iter().filter(|m| m.role == Role::Assistant);
            let calls: Vec<_> = replies()
                .flat_map(|m| &m.tool_calls)
                .map(|c| ExpectedCall::new(&c.name).with_args(Args::exact(&c.arguments)))
                .collect();
            let answer = replies()
                .rev()
                .map(|m| m.content.trim())
                .find(|text| !text.is_empty());
            let mut graders: Vec<Arc<dyn Grader>> = Vec::new();
            if !calls.is_empty() {
                graders.push(Arc::new(Trajectory::new(CallMatch::InOrder, calls)));
            }
            if let Some(answer) = answer {
                graders.push(contains([answer]));
            }
            turns.push(Turn::new(input.clone(), graders));
        }
        Self::new(id, turns)
    }
}

/// One exchange of a [`Task`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Turn {
    /// What the user says.
    pub input: Message,
    /// What is checked once the agent has answered; may be empty, for a
    /// turn that only sets the scene.
    pub graders: Vec<Arc<dyn Grader>>,
}

impl Turn {
    /// The user sends `input`, and `graders` judge the answer.
    pub fn new(input: Message, graders: impl IntoIterator<Item = Arc<dyn Grader>>) -> Self {
        Self {
            input,
            graders: graders.into_iter().collect(),
        }
    }
}

/// How grades make a trial pass, and trials a task.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PassPolicy {
    /// A turn passes when the mean score of its graders is at least this,
    /// above 0 and at most 1.
    /// Without it, every grader must pass.
    pub min_score: Option<f64>,
    /// How many trials must pass.
    pub trials: TrialRule,
}

/// How many trials of a task must pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TrialRule {
    /// One is enough (pass@k): the agent can do it.
    #[default]
    Any,
    /// Each one (pass^k): the agent does it reliably.
    All,
}
