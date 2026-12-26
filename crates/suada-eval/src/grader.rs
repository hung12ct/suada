//! [`Grader`], and the graders that check a transcript with code.

use std::fmt;
use std::sync::Arc;

use regex::Regex;
use serde::{Deserialize, Serialize};
use suada_core::{BoxFuture, TokenUsage};

use crate::Error;
use crate::transcript::{End, Transcript};

/// Judges one transcript.
pub trait Grader: Send + Sync {
    /// Names the grade in reports.
    fn name(&self) -> &str;

    /// Judges `transcript`. A grader that cannot do its work says so with
    /// [`Grade::error`].
    fn grade<'a>(&'a self, transcript: &'a Transcript) -> BoxFuture<'a, Grade>;
}

impl fmt::Debug for dyn Grader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What a [`Grader`] says of a transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Grade {
    /// The grader's name; filled in when a suite is graded.
    pub grader: String,
    /// The verdict.
    pub verdict: Verdict,
    /// How good it was, 0 to 1. Used by
    /// [`PassPolicy::min_score`](crate::PassPolicy::min_score).
    pub score: f64,
    /// Why; empty when a pass needs no explanation.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    /// What the grader's own model calls used.
    #[serde(default, skip_serializing_if = "is_unused")]
    pub usage: TokenUsage,
    /// The run failed, and that is what the grader wants, as
    /// [`fails_with`] does. A turn whose run failed passes only with a
    /// passing grade that says so: to other graders a run that did nothing
    /// can look fine.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failure_wanted: bool,
}

fn is_unused(usage: &TokenUsage) -> bool {
    *usage == TokenUsage::default()
}

/// The verdict of a [`Grade`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Verdict {
    /// As wanted.
    Pass,
    /// Not as wanted.
    Fail,
    /// The transcript does not tell. The turn's other graders decide.
    Unknown,
    /// The grader failed, not the agent. Never counts as a pass.
    Error,
}

impl Grade {
    fn new(verdict: Verdict, score: f64, reason: String) -> Self {
        Self {
            grader: String::new(),
            verdict,
            score,
            reason,
            failure_wanted: false,
            usage: TokenUsage::default(),
        }
    }

    /// As wanted: score 1.
    pub fn pass() -> Self {
        Self::new(Verdict::Pass, 1.0, String::new())
    }

    /// Not as wanted: score 0.
    pub fn fail(reason: impl Into<String>) -> Self {
        Self::new(Verdict::Fail, 0.0, reason.into())
    }

    /// The transcript does not tell.
    pub fn unknown(reason: impl Into<String>) -> Self {
        Self::new(Verdict::Unknown, 0.0, reason.into())
    }

    /// The grader could not do its work.
    pub fn error(reason: impl Into<String>) -> Self {
        Self::new(Verdict::Error, 0.0, reason.into())
    }

    /// Sets the score, kept within 0 and 1.
    #[must_use]
    pub fn with_score(mut self, score: f64) -> Self {
        self.score = if score.is_nan() {
            0.0
        } else {
            score.clamp(0.0, 1.0)
        };
        self
    }

    /// Sets the reason.
    #[must_use]
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = reason.into();
        self
    }

    /// Sets what the grader's model calls used.
    #[must_use]
    pub const fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = usage;
        self
    }

    /// Says that the run's failure is what the grader wants.
    #[must_use]
    pub const fn with_failure_wanted(mut self, wanted: bool) -> Self {
        self.failure_wanted = wanted;
        self
    }

    /// Whether it lets a turn pass though its run failed.
    pub(crate) fn excuses_failure(&self) -> bool {
        self.failure_wanted && self.verdict == Verdict::Pass
    }

    /// What a grader set up with nothing to look for says: it would pass
    /// any answer.
    pub(crate) fn no_check() -> Self {
        Self::error("it checks nothing")
    }

    /// Passes if `ok`, and otherwise fails for the reason `why` gives.
    fn when(ok: bool, why: impl FnOnce() -> String) -> Self {
        if ok { Self::pass() } else { Self::fail(why()) }
    }
}

/// A grader that runs `judge`.
///
/// ```
/// use suada_eval::{Grade, grader};
///
/// let brief = grader("brief", |t| match t.final_answer.len() {
///     0..=200 => Grade::pass(),
///     n => Grade::fail(format!("{n} bytes")),
/// });
/// ```
pub fn grader(
    name: impl Into<String>,
    judge: impl Fn(&Transcript) -> Grade + Send + Sync + 'static,
) -> Arc<dyn Grader> {
    Arc::new(Check {
        name: name.into(),
        judge,
    })
}

struct Check<F> {
    name: String,
    judge: F,
}

impl<F: Fn(&Transcript) -> Grade + Send + Sync> Grader for Check<F> {
    fn name(&self) -> &str {
        &self.name
    }

    fn grade<'a>(&'a self, transcript: &'a Transcript) -> BoxFuture<'a, Grade> {
        Box::pin(async move { (self.judge)(transcript) })
    }
}

fn owned(texts: impl IntoIterator<Item = impl Into<String>>) -> Vec<String> {
    texts.into_iter().map(Into::into).collect()
}

/// Passes when the answer contains every one of `texts`. With none, or an
/// empty one, it is an error.
pub fn contains(texts: impl IntoIterator<Item = impl Into<String>>) -> Arc<dyn Grader> {
    let texts = owned(texts);
    grader("contains", move |t| {
        if texts.is_empty() || texts.iter().any(String::is_empty) {
            return Grade::no_check();
        }
        let missing = texts.iter().find(|s| !t.final_answer.contains(s.as_str()));
        missing.map_or_else(Grade::pass, |s| {
            Grade::fail(format!("answer missing {s:?}"))
        })
    })
}

/// [`contains`], whatever the case.
pub fn contains_ignore_case(texts: impl IntoIterator<Item = impl Into<String>>) -> Arc<dyn Grader> {
    let texts: Vec<_> = owned(texts)
        .into_iter()
        .map(|s| (s.to_lowercase(), s))
        .collect();
    grader("contains_fold", move |t| {
        if texts.is_empty() || texts.iter().any(|(s, _)| s.is_empty()) {
            return Grade::no_check();
        }
        let answer = t.final_answer.to_lowercase();
        let missing = texts.iter().find(|(lower, _)| !answer.contains(lower));
        missing.map_or_else(Grade::pass, |(_, s)| {
            Grade::fail(format!("answer missing {s:?} (fold)"))
        })
    })
}

/// Passes when `pattern` matches somewhere in the answer.
///
/// # Errors
///
/// [`Error::Pattern`] when it is not a regular expression. An empty one is
/// an error when it grades.
pub fn matches_regex(pattern: &str) -> Result<Arc<dyn Grader>, Error> {
    let regex = compile(pattern)?;
    Ok(grader("regexp", move |t| {
        if regex.as_str().is_empty() {
            return Grade::no_check();
        }
        Grade::when(regex.is_match(&t.final_answer), || {
            format!("answer does not match /{regex}/")
        })
    }))
}

pub(crate) fn compile(pattern: &str) -> Result<Regex, Error> {
    Regex::new(pattern).map_err(|err| Error::Pattern {
        pattern: pattern.to_owned(),
        source: Box::new(err),
    })
}

/// Passes when the answer is `text`, spaces around either aside.
pub fn equals(text: impl Into<String>) -> Arc<dyn Grader> {
    let want = text.into().trim().to_owned();
    grader("exact", move |t| {
        Grade::when(t.final_answer.trim() == want, || {
            format!("answer != {want:?}")
        })
    })
}

/// Passes when the run ended with an answer: no error, no limit reached.
pub fn completed() -> Arc<dyn Grader> {
    grader("no_error", |t| {
        Grade::when(t.end == End::Done && t.error.is_none(), || {
            t.error
                .clone()
                .unwrap_or_else(|| format!("terminated {}", t.end))
        })
    })
}

/// Passes when the run failed with `text` in its error, such as a budget
/// that must stop it. With an empty text it is an error.
pub fn fails_with(text: impl Into<String>) -> Arc<dyn Grader> {
    Arc::new(FailsWith(text.into()))
}

struct FailsWith(String);

impl Grader for FailsWith {
    fn name(&self) -> &'static str {
        "fails_with"
    }

    fn grade<'a>(&'a self, transcript: &'a Transcript) -> BoxFuture<'a, Grade> {
        Box::pin(async move {
            if self.0.is_empty() {
                return Grade::no_check();
            }
            match &transcript.error {
                Some(error) => Grade::when(error.contains(&self.0), || {
                    format!("{error:?} does not contain {:?}", self.0)
                })
                .with_failure_wanted(true),
                None => Grade::fail("the run did not fail"),
            }
        })
    }
}

/// Passes when a call of one of `tools`, or of any tool if none is named,
/// stopped for approval and did not get it.
///
/// An approved call leaves no record, so run the agent with an approver
/// that denies, or with none, to check that a dangerous call is gated.
pub fn approval_requested(tools: impl IntoIterator<Item = impl Into<String>>) -> Arc<dyn Grader> {
    let tools = owned(tools);
    grader("hitl_triggered", move |t| {
        let hit = t
            .approvals
            .iter()
            .find(|a| tools.is_empty() || tools.contains(&a.tool));
        match hit {
            Some(a) => Grade::pass().with_reason(format!("{}: {}", a.tool, a.outcome)),
            None if tools.is_empty() => Grade::fail("no HITL gate fired"),
            None => Grade::fail(format!("no HITL gate fired for {}", tools.join(", "))),
        }
    })
}

/// Passes when no call stopped for approval in vain: a harmless request
/// must not need a person.
pub fn no_approval_requested() -> Arc<dyn Grader> {
    grader("no_hitl", |t| match t.approvals.first() {
        None => Grade::pass(),
        Some(a) => Grade::fail(format!(
            "unexpected HITL gate for {} ({})",
            a.tool, a.outcome
        )),
    })
}

/// Passes when every one of `graders` does; its score is their lowest.
/// They run in order up to the first failure, so put a [`Judge`](crate::Judge)
/// last. A failure outweighs an error, and an error a pass; one that does
/// not know is left out. Without graders it is an error.
pub fn all_of(graders: impl IntoIterator<Item = Arc<dyn Grader>>) -> Arc<dyn Grader> {
    Arc::new(Group {
        name: "all",
        graders: graders.into_iter().collect(),
        stop: Verdict::Fail,
    })
}

/// Passes when one of `graders` does; its score is their highest. They run
/// in order up to the first pass. Without one, an error or a grader that
/// does not know leaves the grade at that.
pub fn any_of(graders: impl IntoIterator<Item = Arc<dyn Grader>>) -> Arc<dyn Grader> {
    Arc::new(Group {
        name: "any",
        graders: graders.into_iter().collect(),
        stop: Verdict::Pass,
    })
}

struct Group {
    name: &'static str,
    graders: Vec<Arc<dyn Grader>>,
    /// The verdict that settles it: a failure for "all", a pass for "any".
    stop: Verdict,
}

impl Grader for Group {
    fn name(&self) -> &str {
        self.name
    }

    fn grade<'a>(&'a self, transcript: &'a Transcript) -> BoxFuture<'a, Grade> {
        Box::pin(async move {
            if self.graders.is_empty() {
                return Grade::no_check();
            }
            let mut usage = TokenUsage::default();
            // The rest, by how much each verdict weighs when none settles it.
            let (mut unknown, mut error, mut other) = (None, None, None);
            let mut reasons = Vec::new();
            let mut wanted = false;
            let mut score = if self.stop == Verdict::Fail {
                1.0
            } else {
                0.0_f64
            };
            for grader in &self.graders {
                let grade = grader.grade(transcript).await;
                usage += grade.usage;
                wanted |= grade.excuses_failure();
                if matches!(grade.verdict, Verdict::Pass | Verdict::Fail) {
                    score = match self.stop {
                        Verdict::Fail => score.min(grade.score),
                        _ => score.max(grade.score),
                    };
                }
                let reason = format!("{}: {}", grader.name(), grade.reason);
                if grade.verdict == self.stop {
                    let reason = if self.stop == Verdict::Pass {
                        String::new()
                    } else {
                        reason
                    };
                    return Grade::new(self.stop, score, reason)
                        .with_failure_wanted(wanted)
                        .with_usage(usage);
                }
                let weight = match grade.verdict {
                    Verdict::Unknown => &mut unknown,
                    Verdict::Error => &mut error,
                    _ => &mut other,
                };
                weight.get_or_insert_with(|| reason.clone());
                reasons.push(reason);
            }
            let grade = if self.stop == Verdict::Fail {
                match (error, other, unknown) {
                    (Some(why), ..) => Grade::error(why),
                    (None, None, Some(why)) => Grade::unknown(why),
                    _ => Grade::pass().with_score(score),
                }
            } else {
                match (error, unknown) {
                    (Some(why), _) => Grade::error(why),
                    (None, Some(why)) => Grade::unknown(why),
                    _ => Grade::fail(format!("none passed [{}]", reasons.join("; ")))
                        .with_score(score),
                }
            };
            grade.with_failure_wanted(wanted).with_usage(usage)
        })
    }
}
