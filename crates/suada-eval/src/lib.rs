//! Evaluation of suada agents: run a [`Suite`] of [`Task`]s against an
//! agent, grade what it answered and which tools it called, and report the
//! result to a test or to CI.
//!
//! - [`Task`]: one test case, a conversation of one or more [`Turn`]s. A
//!   model's answers vary, so a task can run as several trials, passing
//!   when any or when every one does ([`PassPolicy`]).
//! - [`Transcript`]: what one turn did: the answer, tool calls, approvals,
//!   usage, cost, and how it [ended](End). Saved transcripts can be
//!   [graded again](regrade) without running the agent.
//! - [`Grader`]: judges a transcript. Text and tool calls are checked by
//!   code ([`contains`], [`matches_regex`], [`Trajectory`], …), and what
//!   code cannot check by a model ([`Judge`]).
//! - [`SuiteReport`]: the outcome, written as JSON, `JUnit` XML or Markdown.
//!
//! Prefer grading the outcome (the answer, the results of tools) to
//! prescribing each step: [`CallMatch::InOrder`] and
//! [`CallMatch::Subset`] accept an agent that took a good path of its own.
//!
//! ```
//! # tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(async {
//! use std::convert::Infallible;
//! use std::sync::Arc;
//!
//! use suada_agent::Agent;
//! use suada_eval::{Runner, Suite, Task, completed, contains};
//! use suada_history::InMemorySessions;
//! use suada_llm::fake::{ScriptedProvider, Turn};
//!
//! let suite = Suite::new(
//!     "capitals",
//!     [Task::single("france", "Capital of France?", [contains(["Paris"]), completed()])],
//! );
//! // Called once per trial: a fresh agent shares nothing with the others.
//! let runner = Runner::new(|_| async {
//!     let llm = Arc::new(ScriptedProvider::new([Turn::text("Paris.")]));
//!     Ok::<_, Infallible>(Agent::builder(llm, Arc::new(InMemorySessions::new())).build())
//! });
//! let report = runner.run(&suite).await?.check()?; // an error names what failed
//! assert_eq!(report.summary.passed, 1);
//! # Ok::<(), suada_eval::Error>(())
//! # }).unwrap();
//! ```
//!
//! # What counts as passing
//!
//! Only a grader that says so passes a turn. A grader that could not do its
//! work (a judge whose provider is down), or that was given nothing to look
//! for, is an [error](Outcome::Error), never a pass. So is a run that
//! failed though no grader minded: a check that no approval was asked for
//! is content with an agent whose key is wrong. A judge that could not
//! decide leaves the task [inconclusive](Outcome::Inconclusive).
//!
//! With the feature `yaml`, `Suite::from_yaml` reads suites from files.

mod error;
mod grader;
mod judge;
mod report;
mod runner;
mod target;
mod task;
mod trajectory;
mod transcript;
#[cfg(feature = "yaml")]
mod yaml;

pub use error::Error;
pub use grader::{
    Grade, Grader, Verdict, all_of, any_of, approval_requested, completed, contains,
    contains_ignore_case, equals, fails_with, grader, matches_regex, no_approval_requested,
};
pub use judge::Judge;
pub use report::{Outcome, SuiteReport, Summary, TaskReport, TrialReport, TurnReport};
pub use runner::{Runner, TrialId, regrade};
pub use target::Target;
pub use task::{PassPolicy, Suite, Task, TrialRule, Turn};
pub use trajectory::{Args, CallMatch, ExpectedCall, Trajectory};
pub use transcript::{
    ApprovalOutcome, ApprovalRecord, End, ToolCallRecord, Transcript, read_transcripts,
    write_transcripts,
};

/// An error of a target, of any type.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[cfg(test)]
mod tests {
    #[test]
    fn shared_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Suite>();
        check::<crate::SuiteReport>();
        check::<crate::Transcript>();
        check::<crate::Error>();
        check::<crate::Judge>();
    }
}
