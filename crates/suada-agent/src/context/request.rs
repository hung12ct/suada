//! [`Request`]: a derivation laid out in place over the history for one
//! model call.

use std::ops::Deref;

use suada_core::event::ContextTraceEvent;
use suada_core::{Message, Role};

use super::{Derivation, Layout, Policy, Rewrite, Settled, derive};
use crate::text;

/// The history as one request sends it. Building it derives the request
/// from the history and applies the [`Derivation`] in place, without
/// copying a message: rewritten contents are swapped in, the summary goes
/// into the first message, and the head is moved next to the kept
/// conversation, so the request is one slice of the history. The hints the
/// loop declares then go in: merged into the first message or appended at
/// the end. Dropping it undoes every step in reverse, so the history comes
/// back exactly as it was, whichever way the call ends.
pub(crate) struct Request<'h> {
    history: &'h mut Vec<Message>,
    /// Where the request starts in `history`.
    offset: usize,
    /// The derivation's rewrites. While the request lives, each holds the
    /// stored content it replaced, swapped back on drop.
    rewrites: Vec<Rewrite>,
    summary: Option<Summary>,
    /// The pinned user message's move, then up to two head moves, in the
    /// order made.
    moves: [Option<Move>; 3],
    /// The history's length before any hint.
    len: usize,
    /// A hint went in as a new first message.
    prepended: bool,
    /// Hints were merged into this stored message, whose text had this
    /// length.
    merged: Option<(usize, usize)>,
    /// The cache breakpoints were set on these messages.
    stamped: Option<usize>,
    stamped_tail: Option<usize>,
}

/// What deriving a request reported: budget notices, and the trace when
/// something was trimmed or left out.
#[derive(Debug, Default)]
pub(crate) struct Report {
    pub(crate) notices: Vec<String>,
    pub(crate) trace: Option<ContextTraceEvent>,
    /// For the policy of the run's next request.
    pub(crate) settled: Option<Settled>,
}

/// How the compaction summary went into the request.
enum Summary {
    /// Appended to the request's first message, the system prompt, whose
    /// text had length `len`.
    Folded { len: usize },
    /// A system message carrying the summary put in place of the record at
    /// `at`, which is kept here (boxed: the request lives across the model
    /// call, inside its future).
    Replaced { at: usize, record: Box<Message> },
}

/// A block of `len` messages from `from` moved to end at `to`, by swapping
/// it with the block there when they do not overlap, by rotating otherwise.
/// Either is undone by doing it again in reverse.
#[derive(Clone, Copy)]
struct Move {
    from: usize,
    len: usize,
    to: usize,
}

impl Move {
    /// Moves the block, unless it already ends at `to`.
    fn apply(history: &mut [Message], from: usize, len: usize, to: usize) -> Option<Self> {
        if len == 0 || from.saturating_add(len) >= to {
            return None;
        }
        let this = Self { from, len, to };
        this.shift(history, false);
        Some(this)
    }

    fn shift(self, history: &mut [Message], undo: bool) {
        let Some(span) = history.get_mut(self.from..self.to) else {
            return;
        };
        if span.len() >= 2 * self.len {
            let (front, back) = span.split_at_mut(span.len() - self.len);
            if let Some(block) = front.get_mut(..self.len) {
                block.swap_with_slice(back);
            }
        } else if undo {
            span.rotate_right(self.len);
        } else {
            span.rotate_left(self.len);
        }
    }
}

impl<'h> Request<'h> {
    /// The request `history` sends under `policy` at `iteration`, and what
    /// the derivation has to report. Deriving and laying out are one step,
    /// so a request is always the derivation of the history it covers.
    pub(crate) fn derive(
        history: &'h mut Vec<Message>,
        policy: Policy,
        iteration: u32,
    ) -> (Self, Report) {
        let mut derivation = derive(history, policy);
        let report = Report {
            notices: std::mem::take(&mut derivation.notices),
            trace: derivation.take_trace(history, iteration),
            settled: Some(derivation.settled),
        };
        (Self::lay_out(history, derivation), report)
    }

    /// Lays `derivation` out over `history`, which it was derived from.
    fn lay_out(history: &'h mut Vec<Message>, derivation: Derivation) -> Self {
        let Derivation {
            layout,
            mut rewrites,
            ..
        } = derivation;
        for rewrite in &mut rewrites {
            if let Some(message) = history.get_mut(rewrite.at) {
                std::mem::swap(&mut message.content, &mut rewrite.content);
            }
        }
        let summary = fold_summary(history, &layout);
        // The pinned message goes right before the kept conversation. It
        // sits after the head and its system messages, so this touches
        // only the messages the window dropped, and the head moves below
        // see their stored positions unchanged.
        let pin = layout
            .pinned
            .and_then(|at| Move::apply(history, at, 1, layout.start));
        let before = layout.start - layout.pin_len();
        let first = Move::apply(
            history,
            layout.head_start,
            layout.head_len,
            layout.conversation,
        );
        let head = layout.kept_head();
        let second = Move::apply(
            history,
            layout.conversation.saturating_sub(layout.head_len),
            head,
            before,
        );
        let len = history.len();
        Self {
            history,
            offset: before.saturating_sub(head).min(len),
            rewrites,
            summary,
            moves: [pin, first, second],
            len,
            prepended: false,
            merged: None,
            stamped: None,
            stamped_tail: None,
        }
    }

    /// Whether a system message the request sends holds `marker`, the
    /// compaction summary aside: a summary quoting a marker (from a tool
    /// call it condensed, say) is a record of what was said and must not
    /// switch a hint off.
    pub(crate) fn system_mentions(&self, marker: &str) -> bool {
        let head = usize::from(self.prepended);
        self.iter().enumerate().any(|(i, m)| {
            if m.role != Role::System {
                return false;
            }
            let text = match (&self.summary, i == head) {
                (Some(Summary::Replaced { .. }), true) => return false,
                (Some(Summary::Folded { len }), true) => m.content.get(..*len).unwrap_or_default(),
                _ => m.content.as_str(),
            };
            text.contains(marker)
        })
    }

    /// Adds `hint` to the request's first message when it is a system
    /// message, or as a new first message otherwise, unless a system
    /// message already holds `marker`. Later hints join the same message,
    /// a prepended one included, as Go chains its head hints.
    #[cfg(test)]
    pub(crate) fn merge_system(&mut self, hint: &str, marker: &str) {
        if self.system_mentions(marker) {
            return;
        }
        self.join_hint(hint);
    }

    /// Adds `hint` to the request's first message when it is a system
    /// message, or as a new first message otherwise, for a caller that
    /// looked for its marker first. Later hints join the same message.
    pub(crate) fn join_hint(&mut self, hint: &str) {
        self.join_head("\n\n", hint);
    }

    /// Adds `block`, which brings its own leading blank line, to the
    /// request's first message when it is a system message, or as a new
    /// first message otherwise, without the leading newlines (Go's
    /// memory-notes merge). Unconditional: a request takes it once.
    pub(crate) fn join_system(&mut self, block: &str) {
        self.join_head("", block);
    }

    /// Appends `separator` and `text` to the request's opening system
    /// message, or prepends a system message holding `text` (leading
    /// newlines trimmed).
    fn join_head(&mut self, separator: &str, text: &str) {
        let at = self.offset;
        match self.history.get_mut(at) {
            Some(first) if first.role == Role::System => {
                // A prepended message goes whole on drop; a stored one is
                // cut back to its length before the first hint.
                if !self.prepended && self.merged.is_none() {
                    self.merged = Some((at, first.content.len()));
                }
                first.content.reserve(separator.len() + text.len());
                first.content.push_str(separator);
                first.content.push_str(text);
            }
            _ => {
                // A breakpoint is only set on a system message opening the
                // request, so none is set yet: no index to shift.
                debug_assert!(self.stamped.is_none(), "stamp before prepend");
                let text = text.trim_start_matches('\n');
                self.history.insert(at, Message::system(text));
                self.prepended = true;
            }
        }
    }

    /// Adds `hint` after the last message.
    pub(crate) fn append(&mut self, hint: Message) {
        self.history.push(hint);
    }

    /// Asks for a prompt-cache breakpoint after the request's first
    /// message, when it is a system message without one.
    pub(crate) fn stamp_cache(&mut self) {
        let at = self.offset;
        if let Some(first) = self.history.get_mut(at)
            && first.role == Role::System
            && !first.cache_hint
        {
            first.cache_hint = true;
            self.stamped = Some(at);
        }
    }

    /// Asks for a prompt-cache breakpoint on the request's last stored
    /// message, before anything [`append`](Self::append)ed: the next call
    /// reads everything up to here from the cache.
    pub(crate) fn stamp_tail(&mut self) {
        let Some(at) = (self.len + usize::from(self.prepended)).checked_sub(1) else {
            return;
        };
        if at < self.offset {
            return;
        }
        if let Some(last) = self.history.get_mut(at)
            && !last.cache_hint
        {
            last.cache_hint = true;
            self.stamped_tail = Some(at);
        }
    }
}

/// Puts the compaction summary of `layout` into the request's first
/// message: appended to the system prompt, or, when there is no prompt, as
/// a system message in place of the record.
fn fold_summary(history: &mut [Message], layout: &Layout) -> Option<Summary> {
    let record = layout.record?;
    if layout.synthetic() {
        let slot = history.get_mut(record)?;
        let framed = Message::system(text::framed_summary(&slot.content));
        let record_message = std::mem::replace(slot, framed);
        return Some(Summary::Replaced {
            at: record,
            record: Box::new(record_message),
        });
    }
    let (front, back) = history.split_at_mut_checked(record)?;
    let summary = &back.first()?.content;
    let head = front.get_mut(layout.head_start)?;
    let len = head.content.len();
    head.content.reserve(
        text::SUMMARY_SEPARATOR.len()
            + text::SUMMARY_OPEN.len()
            + summary.len()
            + text::SUMMARY_CLOSE.len(),
    );
    head.content.push_str(text::SUMMARY_SEPARATOR);
    head.content.push_str(text::SUMMARY_OPEN);
    head.content.push_str(summary);
    head.content.push_str(text::SUMMARY_CLOSE);
    Some(Summary::Folded { len })
}

impl Deref for Request<'_> {
    type Target = [Message];

    fn deref(&self) -> &[Message] {
        self.history.get(self.offset..).unwrap_or_default()
    }
}

impl Drop for Request<'_> {
    fn drop(&mut self) {
        let history = &mut *self.history;
        for at in [self.stamped, self.stamped_tail].into_iter().flatten() {
            if let Some(message) = history.get_mut(at) {
                message.cache_hint = false;
            }
        }
        history.truncate(self.len + usize::from(self.prepended));
        if self.prepended && self.offset < history.len() {
            history.remove(self.offset);
        }
        if let Some((at, len)) = self.merged
            && let Some(message) = history.get_mut(at)
        {
            message.content.truncate(len);
        }
        // The folded summary sits in the request's first message until the
        // head moves back.
        if let Some(Summary::Folded { len }) = &self.summary
            && let Some(message) = history.get_mut(self.offset)
        {
            message.content.truncate(*len);
        }
        for step in self.moves.iter().rev().flatten() {
            step.shift(history, true);
        }
        if let Some(Summary::Replaced { at, record }) = self.summary.take()
            && let Some(slot) = history.get_mut(at)
        {
            *slot = *record;
        }
        for rewrite in &mut self.rewrites {
            if let Some(message) = history.get_mut(rewrite.at) {
                std::mem::swap(&mut message.content, &mut rewrite.content);
            }
        }
    }
}
