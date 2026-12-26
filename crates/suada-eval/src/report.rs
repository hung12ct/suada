//! [`SuiteReport`]: what came of a suite, and its written forms.

mod junit;
mod markdown;

use std::fmt::Write as _;
use std::io;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use suada_core::TokenUsage;

use crate::Error;
use crate::grader::{Grade, Verdict};
use crate::transcript::{End, ToolCallRecord, nanos};

/// What came of a turn, a trial or a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Outcome {
    /// The agent did what was asked.
    Passed,
    /// It did not.
    Failed,
    /// Not known, because something went wrong: the agent could not be
    /// built, its run failed and no grader minded, its tool results could not
    /// be read, or a grader failed.
    Error,
    /// The graders could not decide.
    Inconclusive,
}

/// The result of a suite: [`Runner::run`](crate::Runner::run) or
/// [`regrade`](crate::regrade).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SuiteReport {
    /// The suite's name.
    pub suite: String,
    /// When it started.
    #[serde(with = "suada_core::rfc3339")]
    pub started_at: Option<SystemTime>,
    /// The tasks, in the suite's order.
    pub tasks: Vec<TaskReport>,
    /// The totals.
    pub summary: Summary,
}

/// The totals of a [`SuiteReport`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Summary {
    /// Tasks run.
    pub tasks: usize,
    /// Tasks that passed.
    pub passed: usize,
    /// Tasks that failed.
    pub failed: usize,
    /// Tasks that ended in an [error](Outcome::Error).
    pub errors: usize,
    /// Tasks the graders could not decide.
    pub inconclusive: usize,
    /// The share of tasks that passed, the inconclusive ones left out; 0
    /// when none was decided.
    pub pass_rate: f64,
    /// The rate the suite asks for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_pass_rate: Option<f64>,
    /// What the agents' model calls used.
    pub total_usage: TokenUsage,
    /// What the agents' runs cost, if known.
    #[serde(default)]
    pub total_cost_usd: f64,
    /// What the graders' model calls used.
    #[serde(default)]
    pub grading_usage: TokenUsage,
    /// How long it all took.
    #[serde(with = "nanos")]
    pub duration: Duration,
}

/// The result of one task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TaskReport {
    /// The task.
    pub task_id: String,
    /// What came of it, by its [policy](crate::PassPolicy).
    pub outcome: Outcome,
    /// Its trials.
    pub trials: Vec<TrialReport>,
}

impl TaskReport {
    /// Whether at least one trial passed (pass@k).
    pub fn any_passed(&self) -> bool {
        self.trials.iter().any(|t| t.outcome == Outcome::Passed)
    }

    /// Whether every trial passed (pass^k).
    pub fn all_passed(&self) -> bool {
        !self.trials.is_empty() && self.trials.iter().all(|t| t.outcome == Outcome::Passed)
    }
}

/// The result of one trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrialReport {
    /// The task.
    pub task_id: String,
    /// The trial, from 1.
    pub trial: u32,
    /// What came of it.
    pub outcome: Outcome,
    /// Its turns.
    pub turns: Vec<TurnReport>,
    /// What the agent's model calls used.
    pub usage: TokenUsage,
    /// What the agent's runs cost, if known.
    #[serde(default)]
    pub cost_usd: f64,
    /// How long the agent took.
    #[serde(with = "nanos")]
    pub latency: Duration,
    /// How the last run ended; `None` when there was none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminated_by: Option<End>,
    /// What went wrong with the trial itself: no agent, no time left, or a
    /// panic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The result of one turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TurnReport {
    /// The turn, from 0.
    pub turn_index: usize,
    /// What the user said.
    pub input: String,
    /// What the agent answered.
    pub final_answer: String,
    /// The tools it called.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
    /// The grades.
    pub grades: Vec<Grade>,
    /// What came of it. A turn without graders passes if it ran, and does
    /// not make its trial pass.
    pub outcome: Outcome,
    /// Why the run failed, or its record is not whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SuiteReport {
    /// Whether the suite passed: the required pass rate is met, or, when
    /// none is set, some task passed and none failed or ended in an error.
    pub fn passed(&self) -> bool {
        let summary = &self.summary;
        match summary.required_pass_rate {
            Some(rate) => summary.pass_rate >= rate,
            None => summary.passed > 0 && summary.failed + summary.errors == 0,
        }
    }

    /// The report if the suite [passed](Self::passed), for a test or a
    /// CI step to end on.
    ///
    /// # Errors
    ///
    /// [`Error::NotPassed`], which holds the report and says what failed.
    pub fn check(self) -> Result<Self, Error> {
        if self.passed() {
            Ok(self)
        } else {
            Err(Error::NotPassed(Box::new(self)))
        }
    }

    /// The tasks that did not pass and why, in lines of text.
    pub fn failures(&self) -> String {
        let summary = &self.summary;
        let mut out = format!(
            "{}: {} of {} tasks passed",
            self.suite, summary.passed, summary.tasks
        );
        for task in &self.tasks {
            if task.outcome != Outcome::Passed {
                let label = label(task.outcome);
                // Writing to a `String` cannot fail.
                let _ = write!(out, "\n{label} {}", task.task_id);
                for line in task.problems() {
                    let _ = write!(out, "\n  {line}");
                }
            }
        }
        out
    }

    /// Writes the report as JSON, for other programs. It holds what the
    /// user, the model and the tools said.
    ///
    /// # Errors
    ///
    /// When `out` fails.
    pub fn write_json(&self, out: impl io::Write) -> io::Result<()> {
        let mut out = io::BufWriter::new(out);
        serde_json::to_writer_pretty(&mut out, self)?;
        io::Write::write_all(&mut out, b"\n")?;
        io::Write::flush(&mut out)
    }

    /// Writes the report as `JUnit` XML, which CI systems show next to
    /// their tests: a test case per task, inconclusive ones as skipped.
    ///
    /// # Errors
    ///
    /// When `out` fails.
    pub fn write_junit(&self, mut out: impl io::Write) -> io::Result<()> {
        out.write_all(junit::render(self).as_bytes())
    }

    /// Writes a summary in Markdown, for a pull-request comment.
    ///
    /// # Errors
    ///
    /// When `out` fails.
    pub fn write_markdown(&self, mut out: impl io::Write) -> io::Result<()> {
        out.write_all(markdown::render(self).as_bytes())
    }
}

const fn label(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Passed => "PASS",
        Outcome::Failed => "FAIL",
        Outcome::Error => "ERROR",
        Outcome::Inconclusive => "SKIP",
    }
}

impl TaskReport {
    /// What went wrong in the trials that did not pass, a line each.
    fn problems(&self) -> Vec<String> {
        if self.trials.is_empty() {
            return vec!["no trials".to_owned()];
        }
        let mut lines = Vec::new();
        for trial in &self.trials {
            if trial.outcome == Outcome::Passed {
                continue;
            }
            let n = trial.trial;
            if let Some(error) = &trial.error {
                lines.push(format!("trial {n}: {error}"));
            }
            for turn in &trial.turns {
                let at = format!("trial {n} turn {}", turn.turn_index);
                // Whatever the graders say, unless it is that already.
                if let Some(error) = &turn.error
                    && turn.outcome != Outcome::Passed
                    && !turn.grades.iter().any(|g| g.reason == *error)
                {
                    lines.push(format!("{at}: {error}"));
                }
                for grade in &turn.grades {
                    let says = match grade.verdict {
                        Verdict::Pass => continue,
                        Verdict::Fail => "",
                        Verdict::Unknown => " undecided",
                        Verdict::Error => " errored",
                    };
                    lines.push(format!("{at}: {}{says}: {}", grade.grader, grade.reason));
                }
            }
        }
        lines
    }

    /// The sum of its trials' latencies.
    fn latency(&self) -> Duration {
        self.trials.iter().map(|t| t.latency).sum()
    }
}
