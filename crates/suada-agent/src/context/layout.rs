//! [`Layout`]: where a request's messages sit in stored history.

use std::num::NonZeroUsize;

use suada_core::{Message, Role};

use super::{Rewrite, message_tokens, to_u64};
use crate::text;

/// Where one request's messages come from in stored history, before any
/// content is rewritten.
///
/// A request is its head (`head_len` stored messages from `head_start`:
/// the leading system prompt, or the compaction record standing in for
/// one when there is no prompt), then `extra` system messages from
/// `conversation`, then the `pinned` user message when the window cut a
/// turn, then everything from `start` on. With a compaction
/// record, its summary is folded into the first head message, and
/// everything up to the record is left out. The history window moves
/// `start` forward.
///
/// Request order is ascending stored order, so both can be walked
/// together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) head_start: usize,
    pub(crate) head_len: usize,
    /// The applied compaction record, the newest one.
    pub(crate) record: Option<usize>,
    /// The first stored message after the head: the one after the record,
    /// or after the system prompt when there is no record.
    pub(crate) conversation: usize,
    /// System messages at `conversation` kept with the head.
    pub(crate) extra: usize,
    /// The first stored message of the kept conversation.
    pub(crate) start: usize,
    /// The user message of a turn the window cut between two rounds: the
    /// task, kept so the request still opens with it.
    pub(crate) pinned: Option<usize>,
}

impl Layout {
    /// The layout for `stored` under `window`. `one_turn` is
    /// [`Policy::one_turn`](super::Policy::one_turn).
    pub(crate) fn new(stored: &[Message], window: Option<NonZeroUsize>, one_turn: bool) -> Self {
        let mut layout = Self::compacted(stored);
        (layout.start, layout.pinned) = layout.window_start(stored, window, one_turn);
        layout
    }

    /// The layout with the newest compaction record applied and no window.
    pub(crate) fn compacted(stored: &[Message]) -> Self {
        let sys = leading_system(stored);
        let Some(record) = latest_compaction(stored, sys) else {
            return Self {
                head_start: 0,
                head_len: sys,
                record: None,
                conversation: sys,
                extra: 0,
                start: sys,
                pinned: None,
            };
        };
        let conversation = record + 1;
        let extra = stored.get(conversation..).map_or(0, leading_system);
        // Without a system prompt the record itself opens the request.
        let (head_start, head_len) = if sys == 0 { (record, 1) } else { (0, sys) };
        Self {
            head_start,
            head_len,
            record: Some(record),
            conversation,
            extra,
            start: conversation + extra,
            pinned: None,
        }
    }

    /// Whether the record itself opens the request, carrying the summary.
    pub(crate) const fn synthetic(&self) -> bool {
        matches!(self.record, Some(r) if r == self.head_start)
    }

    /// Messages before the kept conversation that the request keeps: the
    /// head and the system messages after it.
    pub(crate) const fn kept_head(&self) -> usize {
        self.head_len + self.extra
    }

    /// 1 when a user message is pinned, else 0.
    pub(crate) const fn pin_len(&self) -> usize {
        if self.pinned.is_some() { 1 } else { 0 }
    }

    /// Conversation messages the history window left out.
    pub(crate) const fn window_dropped(&self) -> usize {
        self.start
            .saturating_sub(self.conversation + self.extra)
            .saturating_sub(self.pin_len())
    }

    /// Where the kept conversation starts under `window`.
    ///
    /// The cut moves in steps of half the window rather than one message
    /// per turn, so the request prefix stays byte-identical for many turns
    /// and provider prompt caches keep hitting; between cuts the request
    /// holds half the window to the whole of it. The cut then snaps back to
    /// the nearest user message, so no tool result is separated from its
    /// call. When the cut falls inside one long turn (an agent working
    /// through many tool rounds on one task), it snaps back to the start
    /// of a round instead, and the turn's user message is pinned after the
    /// head, so the request still opens with the task. With neither in
    /// range nothing is dropped. (Go keeps a turn longer than the window
    /// whole, so a long tool loop grows until the budget passes clip it.)
    fn window_start(
        &self,
        stored: &[Message],
        window: Option<NonZeroUsize>,
        one_turn: bool,
    ) -> (usize, Option<usize>) {
        let from = self.conversation + self.extra;
        let Some(window) = window.map(NonZeroUsize::get) else {
            return (from, None);
        };
        let kept = stored.len().saturating_sub(from);
        if kept <= window {
            return (from, None);
        }
        let step = (window / 2).max(1);
        let cut = from + (kept - window).div_ceil(step) * step;
        if !one_turn && let Some(at) = snap_to_user(stored, from, cut) {
            return (at, None);
        }
        // No user message after `from` up to the cut: the turn opened by
        // the one at `from`, if any, runs past it.
        if stored.get(from).is_none_or(|m| m.role != Role::User) {
            return (from, None);
        }
        match snap_in_turn(stored, from + 1, cut) {
            Some(at) => (at, Some(from)),
            None => (from, None),
        }
    }

    /// Bytes the folded summary adds to the request's first message.
    fn summary_bytes(&self, stored: &[Message]) -> usize {
        let Some(record) = self.record.and_then(|r| stored.get(r)) else {
            return 0;
        };
        let frame = text::SUMMARY_OPEN.len() + record.content.len() + text::SUMMARY_CLOSE.len();
        if self.synthetic() {
            // The summary replaces the record's own content.
            frame - record.content.len()
        } else {
            text::SUMMARY_SEPARATOR.len() + frame
        }
    }

    /// The request as the budget passes read it.
    pub(crate) fn view<'a>(&self, stored: &'a [Message]) -> View<'a> {
        View {
            stored,
            layout: *self,
            summary_bytes: self.summary_bytes(stored),
        }
    }

    /// The stored index of the request's `i`-th message.
    pub(crate) const fn stored_index(&self, i: usize) -> usize {
        if i < self.head_len {
            self.head_start + i
        } else if i < self.kept_head() {
            self.conversation + (i - self.head_len)
        } else if let (Some(pinned), true) = (self.pinned, i == self.kept_head()) {
            pinned
        } else {
            self.start + (i - self.kept_head() - self.pin_len())
        }
    }
}

/// A request read through its [`Layout`], before it is laid out.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View<'a> {
    pub(crate) stored: &'a [Message],
    pub(crate) layout: Layout,
    /// Bytes the folded summary adds to message 0.
    summary_bytes: usize,
}

impl<'a> View<'a> {
    /// How many messages the request carries.
    pub(crate) fn len(&self) -> usize {
        self.layout.kept_head()
            + self.layout.pin_len()
            + self.stored.len().saturating_sub(self.layout.start)
    }

    /// The request's messages in order, with their stored indexes.
    pub(crate) fn messages(&self) -> impl Iterator<Item = (usize, &'a Message)> + 'a {
        let stored = self.stored;
        let layout = self.layout;
        (0..self.len()).filter_map(move |i| {
            let at = layout.stored_index(i);
            stored.get(at).map(|m| (at, m))
        })
    }

    /// The token estimate of the request with `rewrites` applied.
    pub(crate) fn estimate(&self, rewrites: &[Rewrite]) -> u64 {
        let mut pending = rewrites.iter().peekable();
        let mut total = 0;
        for (i, (at, message)) in self.messages().enumerate() {
            let mut len = message.content.len();
            while let Some(rewrite) = pending.next_if(|r| r.at <= at) {
                if rewrite.at == at {
                    len = rewrite.content.len();
                }
            }
            if i == 0 {
                len += self.summary_bytes;
                if self.layout.synthetic() {
                    // Sent as a system message with the summary alone.
                    total += to_u64(len / 4);
                    continue;
                }
            }
            total += message_tokens(message, len);
        }
        total
    }
}

/// The nearest user message at or before `cut` and after `from`, where a
/// cut can fall without separating a tool call from its result or opening
/// a request mid-turn.
pub(crate) fn snap_to_user(stored: &[Message], from: usize, cut: usize) -> Option<usize> {
    (from + 1..=cut)
        .rev()
        .find(|&i| stored.get(i).is_some_and(|m| m.role == Role::User))
}

/// The latest start of a tool round in `after+1..=cut`: an assistant
/// message right after a tool result, where a cut separates no call from
/// its result. More than one message after `after` is needed for the cut
/// to drop anything.
pub(crate) fn snap_to_round(stored: &[Message], after: usize, cut: usize) -> Option<usize> {
    (after + 1..=cut).rev().find(|&i| {
        stored.get(i).is_some_and(|m| m.role == Role::Assistant)
            && stored.get(i - 1).is_some_and(|m| m.role == Role::Tool)
    })
}

/// The latest place in `after+1..=cut` to cut inside one turn: the start of
/// a tool round, or an instruction sent while the turn ran.
pub(crate) fn snap_in_turn(stored: &[Message], after: usize, cut: usize) -> Option<usize> {
    snap_to_round(stored, after, cut).max(snap_to_user(stored, after, cut))
}

/// How many system messages open `messages`. A compaction record ends the
/// run even right after the system prompt, as it is once history has been
/// trimmed from the front.
fn leading_system(messages: &[Message]) -> usize {
    messages
        .iter()
        .take_while(|m| m.role == Role::System && m.compaction.is_none())
        .count()
}

/// The newest compaction record at or after `from`. Older records are
/// covered by its summary, so only the newest one matters.
fn latest_compaction(stored: &[Message], from: usize) -> Option<usize> {
    let tail = stored.get(from..)?;
    tail.iter()
        .rposition(|m| m.compaction.is_some())
        .map(|i| from + i)
}
