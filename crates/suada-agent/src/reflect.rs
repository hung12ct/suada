//! Self-critique: after the final answer, ask the model to review it, and
//! keep the revision if it is better. Configured with [`Reflection`].

use std::borrow::Cow;
use std::error::Error as StdError;
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use suada_core::{BoxFuture, Message};

/// Self-critique rounds after the model's final answer.
///
/// Each round sends the conversation, the answer, and a critique prompt,
/// and asks for the revised answer or the same one verbatim. Without a
/// [`Scorer`], any non-empty revision that differs from the answer so far
/// replaces it (last wins). With one, the original is scored as round 0,
/// and a revision must score strictly higher than the best so far to be
/// kept; the next round reviews whichever answer is kept.
///
/// A round costs a model call over the whole conversation, so the turn's
/// latency and token spend grow by up to `rounds + 1` times. The prompt
/// is never stored. A failed round ends the critique and keeps the answer
/// so far.
///
/// ```
/// # use std::{num::NonZeroU32, sync::Arc};
/// # use suada_agent::{Agent, Candidate, Reflection, ScoreError};
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
/// let reflection = Reflection::new(NonZeroU32::MIN)
///     .with_prompt("Check that every JOIN binds a foreign key.")
///     .with_scorer(|c: Candidate<'_>| -> Result<f64, ScoreError> {
///         // A cheap heuristic: prefer answers that name a table.
///         Ok(f64::from(u8::from(c.answer.contains("FROM"))))
///     });
/// let agent = Agent::builder(llm, sessions).reflect(reflection).build();
/// ```
#[derive(Clone)]
#[must_use]
pub struct Reflection {
    pub(crate) rounds: NonZeroU32,
    pub(crate) prompt: Cow<'static, str>,
    pub(crate) scorer: Option<Arc<dyn Scorer>>,
}

impl Reflection {
    /// `rounds` critique rounds with the default prompt and no scorer.
    pub const fn new(rounds: NonZeroU32) -> Self {
        Self {
            rounds,
            prompt: Cow::Borrowed(crate::text::REFLECT_PROMPT),
            scorer: None,
        }
    }

    /// Replaces the critique prompt. The default asks for a revision only
    /// when the answer is incomplete, wrong or materially improvable, and
    /// for the same answer verbatim otherwise; name domain pitfalls here.
    pub fn with_prompt(mut self, prompt: impl Into<Cow<'static, str>>) -> Self {
        self.prompt = prompt.into();
        self
    }

    /// Ranks every candidate, so the best round is kept rather than the
    /// last; see [`Scorer`].
    pub fn with_scorer(mut self, scorer: impl Scorer + 'static) -> Self {
        self.scorer = Some(Arc::new(scorer));
        self
    }
}

impl fmt::Debug for Reflection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the scorer is a trait object.
        f.debug_struct("Reflection")
            .field("rounds", &self.rounds)
            .field("prompt", &self.prompt)
            .field("scorer", &self.scorer.is_some())
            .finish()
    }
}

/// One candidate answer, as a [`Scorer`] sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Candidate<'a> {
    /// The answer text.
    pub answer: &'a str,
    /// The conversation it ends, the candidate being the last message.
    pub messages: &'a [Message],
    /// The self-critique round that produced it, from 1; 0 for the model's
    /// original answer.
    pub round: u32,
}

impl<'a> Candidate<'a> {
    /// A candidate, for testing a scorer.
    pub const fn new(answer: &'a str, messages: &'a [Message], round: u32) -> Self {
        Self {
            answer,
            messages,
            round,
        }
    }
}

/// Ranks candidate answers; higher wins. The unit is the scorer's own (a
/// 0–100 rubric, tests passed, negated latency), but it must be finite: a
/// NaN or infinite score counts as unranked.
///
/// A scorer runs once per candidate, in line with the run, so its latency
/// adds to the turn's; dropping the run drops its future. An error does not
/// fail the run: the candidate is unranked, and an unranked revision never
/// replaces a kept answer. A scorer that asks a model to judge spends
/// tokens the agent does not see.
///
/// Any `Fn(Candidate) -> Result<f64, ScoreError>` is a scorer; implement
/// the trait for one that awaits. An `Arc` of a scorer is one too, so a
/// judge can be shared across agents.
pub trait Scorer: Send + Sync {
    /// The candidate's score.
    fn score<'a>(&'a self, candidate: Candidate<'a>) -> BoxFuture<'a, Result<f64, ScoreError>>;
}

impl<F> Scorer for F
where
    F: Fn(Candidate<'_>) -> Result<f64, ScoreError> + Send + Sync,
{
    fn score<'a>(&'a self, candidate: Candidate<'a>) -> BoxFuture<'a, Result<f64, ScoreError>> {
        Box::pin(std::future::ready(self(candidate)))
    }
}

impl<T: Scorer + ?Sized> Scorer for Arc<T> {
    fn score<'a>(&'a self, candidate: Candidate<'a>) -> BoxFuture<'a, Result<f64, ScoreError>> {
        (**self).score(candidate)
    }
}

/// Why a [`Scorer`] could not rank a candidate. Carries the scorer's own
/// error and shows it as its own: it adds no layer to the message.
#[derive(Debug)]
pub struct ScoreError(Box<dyn StdError + Send + Sync>);

// Hand-written: `Box<dyn Error>` is not itself an `Error`, so
// `#[error(transparent)]` cannot forward to it.
impl fmt::Display for ScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl StdError for ScoreError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.0.source()
    }
}

impl ScoreError {
    /// Wraps the scorer's error, or a message: `ScoreError::new("no rubric")`.
    pub fn new(error: impl Into<Box<dyn StdError + Send + Sync>>) -> Self {
        Self(error.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_closure_is_a_scorer() {
        let scorer = |c: Candidate<'_>| -> Result<f64, ScoreError> {
            match c.round {
                0 => Ok(1.5),
                _ => Err(ScoreError::new("unscored")),
            }
        };
        let score =
            |round| futures_executor::block_on(scorer.score(Candidate::new("a", &[], round)));
        assert_eq!(score(0).unwrap(), 1.5);
        assert_eq!(score(1).unwrap_err().to_string(), "unscored");
    }

    #[test]
    fn a_shared_scorer_is_a_scorer() {
        let shared: Arc<dyn Scorer> = Arc::new(|_: Candidate<'_>| Ok(2.0));
        let reflection = Reflection::new(NonZeroU32::MIN).with_scorer(Arc::clone(&shared));
        assert!(reflection.scorer.is_some());
        let score = futures_executor::block_on(shared.score(Candidate::new("a", &[], 0)));
        assert_eq!(score.unwrap(), 2.0);
    }

    #[test]
    fn a_score_error_shows_its_cause() {
        let io = std::io::Error::other("judge unreachable");
        assert_eq!(ScoreError::new(io).to_string(), "judge unreachable");
    }
}
