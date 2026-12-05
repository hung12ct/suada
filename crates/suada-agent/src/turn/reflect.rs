//! Self-critique rounds over the final answer (see
//! [`Reflection`](crate::Reflection)).
//!
//! The answer under review is always the last message of the history: a
//! round puts its revision there, so the next round reviews it, and puts
//! the kept answer back when the revision loses. The critique prompt rides
//! on the history only for its call.

use std::mem;
use std::sync::Arc;

use futures_util::StreamExt as _;
use suada_core::event::{ContentEvent, ErrorEvent, ReflectedEvent, ThoughtEvent};
use suada_core::{Delta, GenerateRequest, LlmError, LlmResult, Message, ToolChoice};

use super::{Hinted, Turn};
use crate::reflect::{Candidate, Reflection, Scorer};
use crate::sink::Sink;
use crate::text;

impl<S: Sink> Turn<'_, S> {
    /// Runs the configured rounds over the answer ending `history`. Returns
    /// whether a revision replaced it; the kept answer is the last message
    /// either way. Without a scorer, every non-empty revision that differs
    /// is kept; with one, only a revision that scores strictly higher than
    /// the best so far. A failed round ends the critique.
    pub(super) async fn reflect(
        &mut self,
        reflection: &Reflection,
        history: &mut Vec<Message>,
    ) -> bool {
        if history.last().is_none_or(|m| m.content.is_empty()) {
            return false;
        }
        let scorer = reflection.scorer.as_deref();
        let mut best_score = match scorer {
            Some(scorer) => self.score(scorer, history, 0).await,
            None => None,
        };
        let rounds = reflection.rounds.get();
        let mut revised_any = false;
        for round in 1..=rounds {
            let message = text::reflect_pass(round, rounds);
            self.sink.emit(ThoughtEvent { message }.into()).await;
            let revision = match self.critique(history, &reflection.prompt, round).await {
                Ok(revision) => revision,
                Err(err) => {
                    let message = text::reflect_aborted(round, &ErrorEvent::message_for(&err));
                    self.sink.emit(ThoughtEvent { message }.into()).await;
                    break;
                }
            };
            let Some(answer) = history.last_mut() else {
                break;
            };
            if revision.is_empty() || revision == answer.content {
                continue;
            }
            let kept = mem::replace(&mut answer.content, revision);
            let adopted = match self.rank(scorer, history, round, best_score).await {
                Ranking::Unranked => None,
                Ranking::Wins(score) => {
                    best_score = Some(score);
                    Some(score)
                }
                Ranking::Loses(lost_to) => {
                    if let Some(answer) = history.last_mut() {
                        answer.content = kept;
                    }
                    let message = text::reflect_discarded(round, lost_to);
                    self.sink.emit(ThoughtEvent { message }.into()).await;
                    continue;
                }
            };
            revised_any = true;
            let text = history
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default();
            let reflected = ReflectedEvent {
                text,
                round,
                score: adopted,
            };
            self.sink.emit(reflected.into()).await;
        }
        revised_any
    }

    /// Whether the revision ending `history` beats the best score so far.
    /// Without a scorer there is nothing to rank against: it is kept.
    async fn rank(
        &mut self,
        scorer: Option<&dyn Scorer>,
        history: &[Message],
        round: u32,
        best: Option<f64>,
    ) -> Ranking {
        let Some(scorer) = scorer else {
            return Ranking::Unranked;
        };
        match (self.score(scorer, history, round).await, best) {
            (Some(score), Some(best)) if score <= best => Ranking::Loses(Some((score, best))),
            (Some(score), _) => Ranking::Wins(score),
            // An unranked revision cannot be shown to be better.
            (None, _) => Ranking::Loses(None),
        }
    }

    /// The scorer's rank for the answer ending `history`, or `None` (with
    /// a thought saying why) when it fails or returns a non-finite score.
    async fn score(&mut self, scorer: &dyn Scorer, history: &[Message], round: u32) -> Option<f64> {
        let answer = history.last().map_or("", |m| m.content.as_str());
        let error = match scorer.score(Candidate::new(answer, history, round)).await {
            Ok(score) if score.is_finite() => return Some(score),
            Ok(score) => text::non_finite_score(score),
            Err(err) => ErrorEvent::message_for(&err),
        };
        let message = text::scorer_failed(round, error);
        self.sink.emit(ThoughtEvent { message }.into()).await;
        None
    }

    /// One critique call: the conversation plus `prompt`, with tools
    /// forbidden. The request is the agent's usual one, the tool list and
    /// the chaining hint included, so the provider's prompt cache still
    /// covers the conversation. Text and thoughts stream tagged with the
    /// round; usage is the run's own spend and is reported untagged.
    /// Returns the revision, trimmed.
    async fn critique(
        &mut self,
        history: &mut Vec<Message>,
        prompt: &str,
        round: u32,
    ) -> Result<String, LlmError> {
        let inner = self.inner;
        let source: Arc<str> = text::reflect_source(round).into();
        let mut request = Hinted::new(history);
        if inner.chaining_hint {
            request.merge_system(text::TOOL_CHAINING_HINT, text::CHAINING_MARKER);
        }
        request.append(Message::user(prompt));
        let req = GenerateRequest::new(&request)
            .with_tools(inner.tools.specs())
            .with_tool_choice(ToolChoice::None);
        let mut stream = inner.llm.stream(&req);
        let mut reply = LlmResult::default();
        let mut failure = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(Delta::Text(text)) => {
                    reply.content.push_str(&text);
                    let ev = ContentEvent { text }.into();
                    self.sink.emit_from(&source, ev).await;
                }
                Ok(Delta::Thought(message)) => {
                    let ev = ThoughtEvent { message }.into();
                    self.sink.emit_from(&source, ev).await;
                }
                // A call the request forbade has nothing to run.
                Ok(Delta::ToolCall(_)) => {}
                Ok(delta) => reply.extend([delta]),
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            }
        }
        drop(stream);
        self.report_usage(reply.usage).await;
        match failure {
            Some(err) => Err(err),
            None => Ok(trimmed(reply.content)),
        }
    }
}

/// How a revision fared against the answer kept so far.
enum Ranking {
    /// No scorer: a revision that differs is kept.
    Unranked,
    /// Strictly better than the best so far (or the first ranked one).
    Wins(f64),
    /// Not better: its score and the kept one's, or `None` if unranked.
    Loses(Option<(f64, f64)>),
}

/// `text` without surrounding whitespace, reusing its buffer.
fn trimmed(mut text: String) -> String {
    let end = text.trim_end().len();
    text.truncate(end);
    let start = text.len() - text.trim_start().len();
    text.drain(..start);
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trimming_keeps_inner_whitespace() {
        assert_eq!(
            trimmed("  Paris is in France.\n".into()),
            "Paris is in France."
        );
        assert_eq!(trimmed(" \t\n".into()), "");
        assert_eq!(trimmed("a b".into()), "a b");
    }
}
