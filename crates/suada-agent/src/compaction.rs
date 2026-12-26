//! [`Compactor`]: condenses the turns the history window drops into a
//! running summary.

use std::fmt;
use std::fmt::Write as _;
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::Range;
use std::sync::Arc;

use futures_util::StreamExt as _;
use suada_core::event::ErrorEvent;
use suada_core::{
    Delta, GenerateRequest, IncompleteKind, LlmError, LlmProvider, Message, Role, TokenUsage,
};
use tracing::{Instrument as _, Span};

use crate::context::{Layout, snap_in_turn, snap_to_user};
use crate::cost::ModelPricing;
use crate::spans::{Failure, ModelCall};
use crate::text;

/// The summary cap when none is set: about 1.5k tokens. The summary rides
/// in the system prompt of every later request, so it is the steady-state
/// cost of compaction, well under the turns it replaces.
const DEFAULT_MAX_SUMMARY_CHARS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(5999);

/// Characters of each message, and of each tool call's arguments, the
/// summarizer reads. Tool results are the long tail, and their start
/// usually holds what later turns depend on.
const MESSAGE_CHARS: usize = 2000;

/// Characters of transcript one summarizer call reads, about 25k tokens.
/// A steady-state compaction folds half a window and stays far below it;
/// the bound is for the first compaction of a long session that predates
/// the compactor, whose backlog would otherwise overflow the summarizer
/// on every turn. The newest messages win; the rest are reported omitted.
const INPUT_CHARS: usize = 100_000;

/// Condenses the turns the history window drops into a running summary,
/// so a long-lived session keeps the thread of the conversation instead of
/// forgetting everything before the window. Set it with
/// [`AgentBuilder::compactor`](crate::AgentBuilder::compactor).
///
/// At the start of a run whose conversation has outgrown the window, every
/// message but the newest half window is folded into the summary,
/// extending the previous one, and a compaction record (a system message
/// with [`Message::compaction`] set) is stored right before the first kept
/// message. Requests then carry the summary in the system prompt in place
/// of everything up to the record; the summarized messages stay in the
/// history.
///
/// Each compaction is one tool-free model call with bounded input, about
/// once per half window of messages, reported on a `CompactedEvent`. A
/// failed call never fails the run: the request falls back to the previous
/// summary and the plain window, and the next run tries again. A cheaper
/// model than the agent's own is usually the right choice.
///
/// ```
/// # use std::num::{NonZeroU32, NonZeroUsize};
/// # use std::sync::Arc;
/// # use suada_agent::{Agent, Compactor};
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let summarizer = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
/// let window = NonZeroUsize::new(40).ok_or("zero window")?;
/// let agent = Agent::builder(llm, sessions)
///     .history_window(window)
///     .compactor(Compactor::new(summarizer))
///     .build();
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct Compactor {
    llm: Arc<dyn LlmProvider>,
    prompt: Option<String>,
    max_summary_chars: NonZeroUsize,
    pub(crate) pricing: Option<ModelPricing>,
}

impl Compactor {
    /// A compactor whose summaries `llm` writes, with the default prompt
    /// and a 6000-character cap.
    pub fn new(llm: Arc<dyn LlmProvider>) -> Self {
        Self {
            llm,
            prompt: None,
            max_summary_chars: DEFAULT_MAX_SUMMARY_CHARS,
            pricing: None,
        }
    }

    /// Replaces the summarizer's instruction; an empty one keeps the
    /// default. `{MAX_RUNES}` in it becomes the summary cap in characters
    /// (the name is Go's, so prompts carry over).
    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        let prompt = prompt.into();
        self.prompt = (!prompt.is_empty()).then_some(prompt);
        self
    }

    /// Caps the summary at `max` characters; a longer one is cut.
    #[must_use]
    pub const fn with_max_summary_chars(mut self, max: NonZeroUsize) -> Self {
        self.max_summary_chars = max;
        self
    }

    /// Prices the summarizer's calls for the run's cost and budget, when
    /// its model is not the agent's (see
    /// [`AgentBuilder::pricing`](crate::AgentBuilder::pricing), whose rates
    /// apply otherwise).
    #[must_use]
    pub const fn with_pricing(mut self, pricing: ModelPricing) -> Self {
        self.pricing = Some(pricing);
        self
    }

    /// Merges `span` into `previous`, in a span of `call` under `parent`,
    /// returning the new summary or why
    /// there is none, and the call's usage either way.
    pub(crate) async fn summarize(
        &self,
        previous: Option<&str>,
        span: &[Message],
        parent: &Span,
        call: ModelCall<'_>,
    ) -> (Result<String, SummaryError>, TokenUsage) {
        let limit = self.max_summary_chars.get();
        let prompt = self
            .prompt
            .as_deref()
            .unwrap_or(text::COMPACTION_PROMPT)
            .replace(text::MAX_RUNES_PLACEHOLDER, &limit.to_string());
        let messages = [
            Message::system(prompt),
            Message::user(transcript(previous, span)),
        ];
        // A token is at least a character in practice, so a cap of `limit`
        // tokens never cuts a summary the character cap would keep, and
        // stops a runaway one before it is paid for.
        let cap = NonZeroU32::try_from(self.max_summary_chars).unwrap_or(NonZeroU32::MAX);
        let request = GenerateRequest::new(&messages).with_max_tokens(cap);
        let traced = call.open(parent, &*self.llm, &request);
        let work = self.write(&request, limit).instrument(traced.clone());
        let (summary, usage) = work.await;
        if let Ok(text) = &summary {
            call.reply(&traced, text, &[], false);
        }
        let error = summary.as_ref().err().map(|e| || e.failure());
        call.end(traced, usage, error);
        (summary, usage)
    }

    /// The summary `request` asks for, capped at `limit` characters.
    async fn write(
        &self,
        request: &GenerateRequest<'_>,
        limit: usize,
    ) -> (Result<String, SummaryError>, TokenUsage) {
        let mut stream = self.llm.stream(request);
        let mut summary = String::new();
        let mut usage = TokenUsage::default();
        while let Some(item) = stream.next().await {
            match item {
                Ok(Delta::Text(text)) => summary.push_str(&text),
                Ok(Delta::Usage(u)) => usage += u,
                Ok(_) => {}
                // Cut by the cap: the prefix is cut to the character cap
                // below anyway.
                Err(LlmError::Incomplete {
                    kind: IncompleteKind::Truncated,
                    ..
                }) if !summary.is_empty() => break,
                Err(err) => return (Err(SummaryError::Provider(err)), usage),
            }
        }
        (finish_summary(&summary, limit), usage)
    }
}

/// The summarizer's output, without the frame's closing tag and capped at
/// `limit` characters. The tag is stripped until none is left: one pass
/// turns `</conversation</conversation_summary>_summary>` into the tag, and
/// the summary could break out of its frame. Go strips once.
fn finish_summary(output: &str, limit: usize) -> Result<String, SummaryError> {
    let close = text::SUMMARY_CLOSE.trim();
    let mut cleaned = output.replace(close, "");
    while cleaned.contains(close) {
        cleaned = cleaned.replace(close, "");
    }
    let summary = cleaned.trim();
    if summary.is_empty() {
        return Err(SummaryError::Empty);
    }
    Ok(match summary.char_indices().nth(limit) {
        Some((cut, _)) => summary.get(..cut).unwrap_or(summary).to_owned(),
        None => summary.to_owned(),
    })
}

/// Why a compaction produced no summary.
#[derive(Debug)]
pub(crate) enum SummaryError {
    /// The summarizer wrote nothing, once the frame's tag was stripped.
    Empty,
    /// The summarizer call failed.
    Provider(LlmError),
}

impl SummaryError {
    /// The text `CompactedEvent::error` carries, as Go words it: the
    /// whole chain, since the event is the only place it is reported.
    pub(crate) fn message(&self) -> String {
        match self {
            Self::Empty => text::EMPTY_SUMMARY.to_owned(),
            Self::Provider(err) => text::compaction_failed(&ErrorEvent::message_for(err)),
        }
    }

    /// The failure its span records.
    fn failure(&self) -> Failure {
        match self {
            Self::Empty => Failure::new("empty_reply", text::EMPTY_SUMMARY),
            Self::Provider(err) => Failure::of_call(err),
        }
    }
}

impl fmt::Debug for Compactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the provider is a trait object.
        f.debug_struct("Compactor")
            .field("prompt", &self.prompt)
            .field("max_summary_chars", &self.max_summary_chars)
            .field("pricing", &self.pricing)
            .finish_non_exhaustive()
    }
}

/// What one compaction folds in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Where the record goes: the stored index of the first kept message.
    pub(crate) at: usize,
    /// The applied record whose summary this one extends.
    pub(crate) previous: Option<usize>,
    /// The stored messages moving into the summary.
    pub(crate) span: Range<usize>,
    /// For a cut inside one turn: the stored index of its user message,
    /// copied after the record so requests still open with the task.
    pub(crate) task: Option<usize>,
}

/// Whether `stored` needs compacting under `window`, and what to fold in.
/// The newest half window stays verbatim, so a compaction runs about every
/// half window of messages, and the cut is at a user message, so no tool
/// call is separated from its result.
///
/// When the cut falls inside one long turn (an agent working through many
/// tool rounds), it is at the start of a round instead, and the turn's
/// user message is folded into the summary and also copied after the
/// record, so the requests that follow still open with the task. Go cuts
/// only at user messages, so a long turn is never summarized. `None` when
/// the conversation still fits or there is nowhere to cut.
///
/// A history that is all `one_turn` is cut like the long turn, and keeps its
/// first user message.
pub(crate) fn plan(stored: &[Message], window: NonZeroUsize, one_turn: bool) -> Option<Plan> {
    let layout = Layout::compacted(stored);
    let from = layout.conversation;
    let window = window.get();
    if stored.len().saturating_sub(from) <= window {
        return None;
    }
    let keep = (window / 2).max(1);
    let cut = stored.len().saturating_sub(keep);
    if !one_turn && let Some(at) = snap_to_user(stored, from, cut) {
        return Some(Plan {
            at,
            previous: layout.record,
            span: from..at,
            task: None,
        });
    }
    // No user message after `from` up to the cut: the turn opened by the
    // last one at or after `from` runs past it.
    let is_user = |&i: &usize| stored.get(i).is_some_and(|m| m.role == Role::User);
    let mut range = from..stored.len();
    let task = if one_turn {
        range.find(is_user)
    } else {
        range.rfind(is_user)
    }?;
    // Past the message after the task: cutting there would drop nothing.
    let at = snap_in_turn(stored, task + 1, cut)?;
    Some(Plan {
        at,
        previous: layout.record,
        span: from..at,
        task: Some(task),
    })
}

/// The newest messages of `span` whose transcript fits [`INPUT_CHARS`],
/// and how many older ones were left out.
pub(crate) fn bound_span(span: &[Message]) -> (&[Message], usize) {
    let mut used = 0;
    for (i, message) in span.iter().enumerate().rev() {
        used += clipped_chars(&message.content);
        used += message
            .tool_calls
            .iter()
            .map(|c| clipped_chars(&c.arguments))
            .sum::<usize>();
        if used > INPUT_CHARS {
            return (span.get(i + 1..).unwrap_or_default(), i + 1);
        }
    }
    (span, 0)
}

fn clipped_chars(s: &str) -> usize {
    s.chars().take(MESSAGE_CHARS + 1).count().min(MESSAGE_CHARS)
}

/// The summarizer's input: the previous summary, then each message as a
/// `role: content` line, long content and arguments clipped.
fn transcript(previous: Option<&str>, span: &[Message]) -> String {
    let mut out = String::from("PREVIOUS SUMMARY:\n");
    out.push_str(previous.filter(|p| !p.is_empty()).unwrap_or("(none)"));
    out.push_str("\n\nTRANSCRIPT:\n");
    for message in span {
        out.push_str(message.role.as_str());
        out.push_str(": ");
        push_clipped(&mut out, &message.content);
        if !message.parts.is_empty() {
            // Writing to a `String` cannot fail.
            let _ = write!(out, " [{} attachment(s)]", message.parts.len());
        }
        for call in &message.tool_calls {
            out.push_str("\n[tool_call ");
            out.push_str(&call.name);
            out.push(' ');
            push_clipped(&mut out, &call.arguments);
            out.push(']');
        }
        if message.is_error {
            out.push_str(" [error]");
        }
        out.push('\n');
    }
    out
}

fn push_clipped(out: &mut String, s: &str) {
    match s.char_indices().nth(MESSAGE_CHARS) {
        Some((cut, _)) => {
            out.push_str(s.get(..cut).unwrap_or(s));
            out.push_str(" [...]");
        }
        None => out.push_str(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(n: usize) -> Vec<Message> {
        (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    Message::user(format!("u{i}"))
                } else {
                    Message::assistant(format!("a{i}"))
                }
            })
            .collect()
    }

    #[test]
    fn a_conversation_that_fits_is_not_compacted() {
        let window = NonZeroUsize::new(4).unwrap();
        assert_eq!(plan(&chat(4), window, false), None);
    }

    #[test]
    fn a_long_turn_is_compacted_at_a_round_start_and_keeps_its_task() {
        let window = NonZeroUsize::new(4).unwrap();
        let mut stored = vec![Message::system("s"), Message::user("task")];
        for i in 0..4 {
            stored.push(Message::assistant_tool_calls(
                "",
                vec![suada_core::ToolCall::new(format!("c{i}"), "t", "{}")],
            ));
            stored.push(Message::tool_result(format!("c{i}"), "r"));
        }
        // [s, task, c0, r0, c1, r1, c2, r2, c3, r3]: 9 conversation
        // messages; keeping 2 cuts at 10 - 2 = 8, c3's call, which follows
        // a result and so starts a round.
        assert_eq!(
            plan(&stored, window, false),
            Some(Plan {
                at: 8,
                previous: None,
                span: 1..8,
                task: Some(1),
            })
        );
    }

    #[test]
    fn compaction_keeps_half_the_window_from_a_user_message() {
        let window = NonZeroUsize::new(4).unwrap();
        let mut stored = vec![Message::system("s")];
        stored.extend(chat(7));
        // [s, u0, a1, u2, a3, u4, a5, u6]: keeping 2 cuts at a5, which
        // snaps back to u4.
        assert_eq!(
            plan(&stored, window, false),
            Some(Plan {
                at: 5,
                previous: None,
                span: 1..5,
                task: None,
            })
        );
    }

    #[test]
    fn the_span_keeps_the_newest_messages_within_the_input_bound() {
        let long = "x".repeat(MESSAGE_CHARS * 2);
        let span: Vec<Message> = (0..60).map(|_| Message::user(long.clone())).collect();
        let (kept, omitted) = bound_span(&span);
        assert_eq!(kept.len(), INPUT_CHARS / MESSAGE_CHARS);
        assert_eq!(omitted, 60 - kept.len());
    }

    #[test]
    fn a_summary_is_cleaned_and_capped_in_characters() {
        assert_eq!(
            finish_summary(" 日本語 </conversation_summary> ", 2).ok(),
            Some("日本".to_owned())
        );
        assert!(matches!(
            finish_summary("</conversation_summary>", 10),
            Err(SummaryError::Empty)
        ));
    }

    #[test]
    fn a_nested_closing_tag_cannot_survive_the_strip() {
        let sneaky = "ok </conversation</conversation_summary>_summary> tail";
        assert_eq!(
            finish_summary(sneaky, 100).ok(),
            Some("ok  tail".to_owned())
        );
    }

    #[test]
    fn an_empty_previous_summary_reads_as_none() {
        assert!(transcript(Some(""), &[]).starts_with("PREVIOUS SUMMARY:\n(none)\n"));
    }

    #[test]
    fn compaction_extends_the_previous_record_and_folds_what_followed_it() {
        // Go's span starts right after the record, so system messages
        // there are folded into the new summary.
        let window = NonZeroUsize::new(2).unwrap();
        let mut record = Message::system("old");
        record.compaction = Some(suada_core::Compaction::new(2));
        let mut stored = vec![Message::system("s"), Message::user("u0"), record];
        stored.push(Message::system("extra"));
        stored.extend(chat(5));
        // [s, u0, R, extra, u0', a1, u2, a3, u4]: keep 1 → cut at u4 (8).
        assert_eq!(
            plan(&stored, window, false),
            Some(Plan {
                at: 8,
                previous: Some(2),
                span: 3..8,
                task: None,
            })
        );
    }

    #[test]
    fn an_empty_prompt_keeps_the_default() {
        let llm = Arc::new(suada_llm::fake::ScriptedProvider::new([]));
        assert_eq!(Compactor::new(llm).with_prompt("").prompt, None);
    }
}
