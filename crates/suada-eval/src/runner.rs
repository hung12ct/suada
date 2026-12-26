//! [`Runner`]: runs a suite, and [`regrade`], which grades a saved run.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, SystemTime};

use futures_util::future::join_all;
use futures_util::{FutureExt as _, StreamExt as _, stream};
use suada_core::TokenUsage;
use suada_core::event::ErrorEvent;
use tokio::time::Instant;

use crate::grader::{Grade, Grader, Verdict};
use crate::report::{Outcome, SuiteReport, Summary, TaskReport, TrialReport, TurnReport};
use crate::target::Target;
use crate::task::{PassPolicy, Suite, Task, TrialRule};
use crate::transcript::{End, Transcript};
use crate::{BoxError, Error};

/// Which trial a target is built for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct TrialId {
    /// The task.
    pub task: String,
    /// The trial, from 1.
    pub trial: u32,
}

impl TrialId {
    /// The trial `trial`, from 1, of the task `task`.
    pub fn new(task: impl Into<String>, trial: u32) -> Self {
        Self {
            task: task.into(),
            trial,
        }
    }
}

type OnTrial = Box<dyn Fn(&TrialReport) + Send + Sync>;
type OnTranscript = Box<dyn Fn(&Transcript) + Send + Sync>;

/// Runs suites, building a target for each trial.
pub struct Runner<F> {
    new_target: F,
    run_id: String,
    concurrency: Option<NonZeroUsize>,
    on_trial: Option<OnTrial>,
    on_transcript: Option<OnTranscript>,
}

impl<F> fmt::Debug for Runner<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the rest are closures.
        f.debug_struct("Runner")
            .field("run_id", &self.run_id)
            .field("concurrency", &self.concurrency)
            .finish_non_exhaustive()
    }
}

impl<F, Fut, T, E> Runner<F>
where
    F: Fn(TrialId) -> Fut + Send + Sync,
    Fut: Future<Output = Result<T, E>> + Send,
    T: Target,
    E: Into<BoxError> + Send,
{
    /// A runner that calls `new_target` before each trial. Each target
    /// should have state of its own (a session store, a scripted model), or
    /// one trial sees what another did.
    pub fn new(new_target: F) -> Self {
        Self {
            new_target,
            // With the process ID: processes started together can draw the
            // same number.
            run_id: format!("{:x}-{:016x}", std::process::id(), fastrand::u64(..)),
            concurrency: None,
            on_trial: None,
            on_transcript: None,
        }
    }

    /// Names the run in session keys, `eval-<run>-<task>-<trial>`. Random
    /// otherwise, so that in a store that outlives the run a trial does not
    /// go on with the conversation of the last one.
    #[must_use]
    pub fn with_run_id(mut self, id: impl Into<String>) -> Self {
        self.run_id = id.into();
        self
    }

    /// How many trials run at once, instead of what the suite says.
    #[must_use]
    pub const fn with_concurrency(mut self, concurrency: NonZeroUsize) -> Self {
        self.concurrency = Some(concurrency);
        self
    }

    /// Calls `hook` with each trial as it ends, to show progress. If it
    /// panics, the trial is an [error](Outcome::Error).
    #[must_use]
    pub fn on_trial(mut self, hook: impl Fn(&TrialReport) + Send + Sync + 'static) -> Self {
        self.on_trial = Some(Box::new(hook));
        self
    }

    /// Calls `hook` with each turn before it is graded, to save it for
    /// [`regrade`]. If it panics, the trial is an
    /// [error](Outcome::Error).
    #[must_use]
    pub fn on_transcript(mut self, hook: impl Fn(&Transcript) + Send + Sync + 'static) -> Self {
        self.on_transcript = Some(Box::new(hook));
        self
    }

    /// Runs every trial of `suite` and grades it. Tasks that fail, agents
    /// that cannot be built and graders that panic are in the report.
    ///
    /// The trials run on the caller's task and stop when the future is
    /// dropped. Needs a tokio runtime with time enabled.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSuite`]; nothing has run then.
    pub async fn run(&self, suite: &Suite) -> Result<SuiteReport, Error> {
        suite.validate()?;
        let started = (SystemTime::now(), Instant::now());
        let trials = trials(suite).map(|(at, task, trial)| {
            async move { (at, self.trial(suite, task, trial).await) }.boxed()
        });
        let concurrency = self.concurrency.unwrap_or(suite.concurrency).get();
        let mut done: Vec<(usize, TrialReport)> = stream::iter(trials)
            .buffer_unordered(concurrency)
            .collect()
            .await;
        done.sort_unstable_by_key(|(index, trial)| (*index, trial.trial));
        Ok(suite_report(suite, group(suite, done), started))
    }

    async fn trial(&self, suite: &Suite, task: &Task, trial: u32) -> TrialReport {
        let timeout = task.timeout.or(suite.timeout);
        let mut transcripts = Vec::with_capacity(task.turns.len());
        // Outside the caught future: what ran before a panic was paid for.
        let run = AssertUnwindSafe(self.record(task, trial, timeout, &mut transcripts))
            .catch_unwind()
            .await;
        let failure = match run {
            Ok(result) => result.err(),
            Err(panic) => {
                let mut why = panicked(&*panic);
                // The turn it cut off was paid for: it is saved too.
                if let (Some(hook), Some(last)) = (&self.on_transcript, transcripts.last())
                    && last.is_unfinished()
                    && let Err(panic) = catch_unwind(AssertUnwindSafe(|| hook(last)))
                {
                    why = format!("{why}; the hook {}", panicked(&*panic));
                }
                Some(why)
            }
        };
        let mut report = grade_trial(task, trial, transcripts, failure).await;
        if let Some(hook) = &self.on_trial
            && let Err(panic) = catch_unwind(AssertUnwindSafe(|| hook(&report)))
        {
            report.outcome = Outcome::Error;
            let hook = format!("the hook {}", panicked(&*panic));
            report.error = joined(report.error.take(), Some(hook));
        }
        report
    }

    /// Runs the turns of one trial, up to one that runs out of time. The
    /// error says why the trial could not go on.
    async fn record(
        &self,
        task: &Task,
        trial: u32,
        timeout: Option<Duration>,
        transcripts: &mut Vec<Transcript>,
    ) -> Result<(), String> {
        let building = (self.new_target)(TrialId::new(&task.id, trial));
        let built = match timeout {
            Some(limit) => tokio::time::timeout(limit, building)
                .await
                .map_err(|_| format!("no agent within {limit:?}"))?,
            None => building.await,
        };
        let target =
            built.map_err(|err| format!("no agent: {}", ErrorEvent::message_for(&*err.into())))?;
        // From here on, only the agent's own time counts.
        let mut left = timeout;
        let key = format!("eval-{}-{}-{trial}", self.run_id, task.id);
        for (turn, input) in task.turns.iter().map(|t| &t.input).enumerate() {
            // Filled in where a panic leaves it.
            transcripts.push(Transcript {
                task_id: task.id.clone(),
                trial,
                turn_index: turn,
                session_key: key.clone(),
                ..Transcript::new(input.clone(), "")
            });
            let Some(transcript) = transcripts.last_mut() else {
                break; // Not reached: it was just put there.
            };
            transcript.capture(&target, left).await;
            left = left.map(|left| left.saturating_sub(transcript.latency));
            if let Some(hook) = &self.on_transcript {
                hook(transcript);
            }
            if transcript.end == End::Timeout {
                break;
            }
        }
        Ok(())
    }
}

/// The trials `suite` asks for, each with its task and the task's place.
fn trials(suite: &Suite) -> impl Iterator<Item = (usize, &Task, u32)> + Send {
    suite.tasks.iter().enumerate().flat_map(|(at, task)| {
        let trials = task.trials.unwrap_or(suite.trials).get();
        (1..=trials).map(move |trial| (at, task, trial))
    })
}

/// Grades saved transcripts as if `suite` had just run: a new rubric or a
/// stricter trajectory is tried without running the agent. A trial the
/// suite asks for and the transcripts lack, whole or in part, or that
/// answered another input than the suite now has, is an
/// [error](Outcome::Error); one it does not ask for is ignored.
///
/// Needs a tokio runtime with time enabled if a grader does, as a
/// [`Judge`](crate::Judge) does.
///
/// # Errors
///
/// [`Error::InvalidSuite`].
pub async fn regrade(
    suite: &Suite,
    transcripts: impl IntoIterator<Item = Transcript>,
) -> Result<SuiteReport, Error> {
    suite.validate()?;
    let started = (SystemTime::now(), Instant::now());
    let mut recorded: HashMap<TrialId, Vec<Transcript>> = HashMap::new();
    for transcript in transcripts {
        let id = TrialId::new(&transcript.task_id, transcript.trial);
        recorded.entry(id).or_default().push(transcript);
    }
    let trials = trials(suite).map(|(at, task, trial)| {
        let id = TrialId::new(&task.id, trial);
        let mut turns = recorded.remove(&id).unwrap_or_default();
        turns.sort_by_key(|t| t.turn_index);
        async move { (at, grade_trial(task, trial, turns, None).await) }.boxed()
    });
    let mut done: Vec<(usize, TrialReport)> = stream::iter(trials)
        .buffer_unordered(suite.concurrency.get())
        .collect()
        .await;
    done.sort_unstable_by_key(|(index, trial)| (*index, trial.trial));
    Ok(suite_report(suite, group(suite, done), started))
}

/// The reports of the suite's tasks, from its sorted trials.
fn group(suite: &Suite, done: Vec<(usize, TrialReport)>) -> Vec<TaskReport> {
    let mut done = done.into_iter().peekable();
    let mut tasks = Vec::with_capacity(suite.tasks.len());
    for (index, task) in suite.tasks.iter().enumerate() {
        let mut trials = Vec::new();
        while let Some((_, trial)) = done.next_if(|(i, _)| *i == index) {
            trials.push(trial);
        }
        tasks.push(task_report(task, trials));
    }
    tasks
}

/// Why `transcripts` are not a trial of `task`, if they are not.
fn misfit(task: &Task, transcripts: &[Transcript]) -> Option<String> {
    let (got, want) = (transcripts.len(), task.turns.len());
    let in_order = transcripts.iter().map(|t| t.turn_index).eq(0..got);
    // Only a trial cut off has a reason to lack turns.
    let cut_off = transcripts.last().is_some_and(|t| t.end == End::Timeout);
    if !in_order || got == 0 || got > want || (got < want && !cut_off) {
        return Some(format!(
            "its {got} transcripts are not of the task's {want} turns, once each"
        ));
    }
    let mut pairs = task.turns.iter().zip(transcripts);
    let other = pairs.position(|(turn, t)| turn.input != t.input)?;
    Some(format!("turn {other} was recorded with another input"))
}

/// Grades the turns of one trial, in order. `failure` is why there may be
/// fewer than the task has.
async fn grade_trial(
    task: &Task,
    trial: u32,
    transcripts: Vec<Transcript>,
    failure: Option<String>,
) -> TrialReport {
    let mut report = TrialReport {
        task_id: task.id.clone(),
        trial,
        outcome: Outcome::Error,
        turns: Vec::new(),
        usage: TokenUsage::default(),
        cost_usd: 0.0,
        latency: Duration::ZERO,
        terminated_by: None,
        error: failure,
    };
    if report.error.is_none() {
        report.error = misfit(task, &transcripts);
        if report.error.is_some() {
            return report;
        }
    }
    for (turn, transcript) in task.turns.iter().zip(transcripts) {
        // When the trial or the record is broken nobody, least a paid
        // judge, is asked: the outcome is known.
        let grades = if report.error.is_none() && transcript.incomplete.is_none() {
            join_all(turn.graders.iter().map(|g| grade(&**g, &transcript))).await
        } else {
            Vec::new()
        };
        report.usage += transcript.usage;
        report.cost_usd += transcript.cost_usd;
        report.latency += transcript.latency;
        report.terminated_by = Some(transcript.end);
        report.turns.push(TurnReport {
            outcome: turn_outcome(&transcript, &grades, task.policy),
            turn_index: transcript.turn_index,
            input: transcript.input.content,
            final_answer: transcript.final_answer,
            tool_calls: transcript.tool_calls,
            grades,
            error: joined(transcript.error, transcript.incomplete),
        });
    }
    if report.error.is_some() {
        // Not whole, whatever its turns say.
    } else if report.terminated_by == Some(End::Timeout) {
        report.error = Some("the agent ran out of time".to_owned());
        report.outcome = Outcome::Failed;
    } else {
        report.outcome = every(&report.turns.iter().map(|t| t.outcome));
    }
    report
}

/// Both reasons, if there are two.
fn joined(first: Option<String>, second: Option<String>) -> Option<String> {
    match (first, second) {
        (Some(first), Some(second)) => Some(format!("{first}; {second}")),
        (first, second) => first.or(second),
    }
}

async fn grade(grader: &dyn Grader, transcript: &Transcript) -> Grade {
    // Inside the caught future, so a panic before the first await is
    // caught too.
    let judged = AssertUnwindSafe(async {
        let mut grade = grader.grade(transcript).await;
        grader.name().clone_into(&mut grade.grader);
        grade
    });
    judged.catch_unwind().await.unwrap_or_else(|panic| {
        let mut grade = Grade::error(panicked(&*panic));
        grade.grader =
            catch_unwind(AssertUnwindSafe(|| grader.name().to_owned())).unwrap_or_default();
        grade
    })
}

/// What a turn's grades amount to. One that decides nothing is left out; a
/// grader that failed never is.
fn turn_outcome(transcript: &Transcript, grades: &[Grade], policy: PassPolicy) -> Outcome {
    if transcript.incomplete.is_some() {
        return Outcome::Error;
    }
    let outcome = if grades.is_empty() {
        Outcome::Passed
    } else {
        graded(grades, policy)
    };
    // Graders that only look for what must not be there are content with a
    // run that did nothing, as one with a wrong key does.
    if outcome == Outcome::Passed
        && transcript.error.is_some()
        && !grades.iter().any(Grade::excuses_failure)
    {
        return Outcome::Error;
    }
    outcome
}

fn graded(grades: &[Grade], policy: PassPolicy) -> Outcome {
    let has = |verdict| grades.iter().any(|g| g.verdict == verdict);
    if has(Verdict::Fail) && policy.min_score.is_none() {
        return Outcome::Failed;
    }
    if has(Verdict::Error) {
        return Outcome::Error;
    }
    let decided = || grades.iter().filter(|g| g.verdict != Verdict::Unknown);
    let Ok(count @ 1..) = u32::try_from(decided().count()) else {
        return Outcome::Inconclusive;
    };
    let mean = decided().map(|g| g.score).sum::<f64>() / f64::from(count);
    // The mean of three scores of 0.7 is a little less than 0.7.
    if policy.min_score.is_none_or(|min| mean + 1e-9 >= min) {
        Outcome::Passed
    } else {
        Outcome::Failed
    }
}

/// What parts that must all pass amount to. A doubt outweighs a pass: the
/// other part may be a turn that only set the scene.
fn every(outcomes: &(impl Iterator<Item = Outcome> + Clone)) -> Outcome {
    use Outcome::{Error, Failed, Inconclusive, Passed};
    first_of(outcomes, [Failed, Error, Inconclusive, Passed])
}

/// The first of `ranked` that is among `outcomes`.
fn first_of(outcomes: &(impl Iterator<Item = Outcome> + Clone), ranked: [Outcome; 4]) -> Outcome {
    ranked
        .into_iter()
        .find(|&wanted| outcomes.clone().any(|o| o == wanted))
        .unwrap_or(Outcome::Inconclusive)
}

fn task_report(task: &Task, trials: Vec<TrialReport>) -> TaskReport {
    let outcomes = trials.iter().map(|t| t.outcome);
    let outcome = match task.policy.trials {
        _ if trials.is_empty() => Outcome::Error,
        TrialRule::All => every(&outcomes),
        TrialRule::Any => first_of(
            &outcomes,
            [
                Outcome::Passed,
                Outcome::Failed,
                Outcome::Error,
                Outcome::Inconclusive,
            ],
        ),
    };
    TaskReport {
        task_id: task.id.clone(),
        outcome,
        trials,
    }
}

fn suite_report(
    suite: &Suite,
    tasks: Vec<TaskReport>,
    (started_at, start): (SystemTime, Instant),
) -> SuiteReport {
    let count = |outcome| tasks.iter().filter(|t| t.outcome == outcome).count();
    let mut summary = Summary {
        tasks: tasks.len(),
        passed: count(Outcome::Passed),
        failed: count(Outcome::Failed),
        errors: count(Outcome::Error),
        inconclusive: count(Outcome::Inconclusive),
        required_pass_rate: suite.pass_rate,
        duration: start.elapsed(),
        ..Summary::default()
    };
    let decided = summary.tasks - summary.inconclusive;
    if decided > 0 {
        let n = |n| f64::from(u32::try_from(n).unwrap_or(u32::MAX));
        summary.pass_rate = n(summary.passed) / n(decided);
    }
    for trial in tasks.iter().flat_map(|t| &t.trials) {
        summary.total_usage += trial.usage;
        summary.total_cost_usd += trial.cost_usd;
        for grade in trial.turns.iter().flat_map(|t| &t.grades) {
            summary.grading_usage += grade.usage;
        }
    }
    SuiteReport {
        suite: suite.name.clone(),
        started_at: Some(started_at),
        tasks,
        summary,
    }
}

fn panicked(payload: &(dyn Any + Send)) -> String {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    match message {
        Some(message) => format!("panicked: {message}"),
        None => "panicked".to_owned(),
    }
}
