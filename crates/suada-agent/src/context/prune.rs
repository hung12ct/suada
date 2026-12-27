//! The budget passes: depth pruning of long tool and assistant messages,
//! and tool-result truncation under token-budget pressure.

use std::num::NonZeroU64;

use suada_core::event::{ContextChangeReason, ContextPolicy, ContextRef};
use suada_core::{Message, Role};

use super::layout::View;
use super::{Derivation, Rewrite, to_u64};
use crate::text;

/// Longest tool or assistant message, in characters, that depth pruning
/// leaves whole.
const SOFT_TRIM_CHARS: usize = 4000;

/// Characters a soft trim keeps from the start of a message.
const RETAIN_HEAD_CHARS: usize = 1500;

/// Characters a soft trim keeps from the end of a message.
const RETAIN_TAIL_CHARS: usize = 1500;

/// Longest message, in characters, that is trimmed rather than discarded:
/// around 12k tokens, usually a raw dump nobody meant to send.
const OUTLIER_CHARS: usize = 50_000;

/// Bytes a depth-pruning step inside a run must save: around 16k tokens.
const STEP_BYTES: usize = 64_000;

/// Characters of a tool result kept under budget pressure.
const TRUNCATE_CHARS: usize = 500;

/// Trailing messages depth pruning never touches.
const PROTECTED_ENDS: usize = 3;

/// Trailing messages left untouched once the estimate is over budget.
const EMERGENCY_PROTECTED_ENDS: usize = 1;

/// The share of the budget past which tool results are truncated.
const BUDGET_WARN_RATIO: f64 = 0.85;

/// Runs the passes for `budget` over `view` into `out`.
///
/// Without a budget, only depth pruning runs. With one, an estimate past
/// [`BUDGET_WARN_RATIO`] of it truncates every tool result first, and an
/// estimate still over it prunes all but the last message.
///
/// Go truncates only while the estimate is between the warn ratio and the
/// budget, so a request that is over budget outright keeps its tool
/// results longer than one that is merely close to it. The passes are
/// meant to compound; here they do. One notice is emitted either way, as
/// in Go: the emergency, or else the truncation.
pub(super) fn apply_budget(view: &View<'_>, budget: Option<NonZeroU64>, out: &mut Derivation) {
    let Some(budget) = budget.map(NonZeroU64::get) else {
        prune(view, stepped(view, out.settled.len), out);
        return;
    };
    let estimate = view.estimate(&[]);
    let warn_at = warn_threshold(budget);
    let truncating = estimate > warn_at;
    if truncating {
        truncate_tool_results(view, out);
        out.policy = ContextPolicy::BudgetWarn;
    }
    let after = view.estimate(&out.rewrites);
    // One notice: the emergency, or the truncation that sufficed.
    if after > budget {
        out.notices.push(text::budget_exceeded(after));
        out.policy = ContextPolicy::BudgetEmergency;
        prune(
            view,
            view.len().saturating_sub(EMERGENCY_PROTECTED_ENDS),
            out,
        );
        return;
    }
    if truncating {
        out.notices.push(text::budget_warning(estimate, warn_at));
        prune(view, depth_boundary(view), out);
        return;
    }
    prune(view, stepped(view, out.settled.len), out);
}

/// [`BUDGET_WARN_RATIO`] of `budget`, rounded down as Go's float
/// arithmetic rounds it.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a token budget is far below 2^53, and Go computes the threshold in float64"
)]
fn warn_threshold(budget: u64) -> u64 {
    (budget as f64 * BUDGET_WARN_RATIO) as u64
}

/// Where the current round starts in `view`: the tool results that end
/// the request, which the model is about to read. `view.len()` when the
/// request does not end in results.
fn current_round(view: &View<'_>) -> usize {
    view.messages()
        .enumerate()
        .filter(|(_, (_, m))| m.role != Role::Tool)
        .map(|(i, _)| i + 1)
        .last()
        .unwrap_or(0)
}

/// Where depth pruning stops without an emergency: the last
/// [`PROTECTED_ENDS`] messages and the current round are left whole.
fn depth_boundary(view: &View<'_>) -> usize {
    boundary_at(view, view.len())
}

/// [`depth_boundary`] when `view` held only its first `len` messages.
fn boundary_at(view: &View<'_>, len: usize) -> usize {
    let round = view
        .messages()
        .take(len)
        .enumerate()
        .filter(|(_, (_, m))| m.role != Role::Tool)
        .last()
        .map_or(0, |(i, _)| i + 1);
    len.saturating_sub(PROTECTED_ENDS).min(round)
}

/// [`depth_boundary`], held still inside a run: the first `settled` stored
/// messages are pruned as the request that settled them pruned them, and
/// later ones only once pruning them saves [`STEP_BYTES`], a step at a
/// time.
///
/// Rewriting a message already sent makes the provider read everything
/// after it again instead of from its prompt cache, and voids the signed
/// thinking that followed it, so moving the boundary at every iteration,
/// as Go does, costs a tool loop more than it saves. The steps depend only
/// on the messages before the boundary, so it stays put as the run grows.
fn stepped(view: &View<'_>, settled: usize) -> usize {
    let limit = depth_boundary(view);
    let began = view.messages().take_while(|&(at, _)| at < settled).count();
    let mut boundary = boundary_at(view, began);
    let mut saving = 0;
    let own = view.messages().enumerate().take(limit);
    for (i, (_, message)) in own.skip(boundary.max(view.layout.kept_head())) {
        if matches!(message.role, Role::Tool | Role::Assistant) {
            saving += trim_saving(&message.content);
        }
        if saving >= STEP_BYTES {
            boundary = i + 1;
            saving = 0;
        }
    }
    boundary
}

/// The bytes [`prune`] takes out of `content`, its short notes aside.
fn trim_saving(content: &str) -> usize {
    // A string of at most N bytes has at most N characters.
    if content.len() <= SOFT_TRIM_CHARS {
        return 0;
    }
    let chars = content.chars().count();
    if chars > OUTLIER_CHARS {
        content.len()
    } else if chars > SOFT_TRIM_CHARS {
        let (head_end, tail_start) = ends(content);
        tail_start - head_end
    } else {
        0
    }
}

/// Cuts the middle out of long tool and assistant messages, and discards
/// outliers, in the request's first `protect_from` messages.
fn prune(view: &View<'_>, protect_from: usize, out: &mut Derivation) {
    // The head is the system prompt, or the summary standing in for one.
    let head = view.layout.kept_head();
    let kept = view
        .messages()
        .enumerate()
        .take_while(|&(i, _)| i < protect_from);
    for (_, (at, message)) in kept.skip(head) {
        if !matches!(message.role, Role::Tool | Role::Assistant) {
            continue;
        }
        let content = current(&out.rewrites, at).unwrap_or(&message.content);
        // A string of at most N bytes has at most N characters.
        if content.len() <= SOFT_TRIM_CHARS {
            continue;
        }
        let chars = content.chars().count();
        let (replacement, reason) = if chars > OUTLIER_CHARS {
            (
                text::outlier_discarded(chars, OUTLIER_CHARS),
                ContextChangeReason::OutlierDiscarded,
            )
        } else if chars > SOFT_TRIM_CHARS {
            (soft_trim(content, chars), ContextChangeReason::SoftTrim)
        } else {
            continue;
        };
        let before = content.len();
        record(out, at, message, replacement, reason, before);
    }
}

/// Clips every tool result to its first [`TRUNCATE_CHARS`] characters,
/// except those of the current round (the results that end the request):
/// the model is about to read them, and a clipped one only makes it call
/// the tool again. Go clips those too. The head is left alone: a
/// compaction record standing in for the system prompt is sent as a
/// system message carrying its summary, whatever role it was stored with.
fn truncate_tool_results(view: &View<'_>, out: &mut Derivation) {
    let current_round = current_round(view);
    let kept = view
        .messages()
        .enumerate()
        .take_while(|&(i, _)| i < current_round);
    for (_, (at, message)) in kept.skip(view.layout.kept_head()) {
        if message.role != Role::Tool || message.content.len() <= TRUNCATE_CHARS {
            continue;
        }
        let Some((cut, _)) = message.content.char_indices().nth(TRUNCATE_CHARS) else {
            continue;
        };
        // Clipping a result of a few hundred multi-byte characters adds
        // more suffix than it removes. Go clips it anyway, reporting a
        // truncation that grew the request; here it is left whole.
        if cut + text::TRUNCATED_SUFFIX.len() >= message.content.len() {
            continue;
        }
        let mut clipped = String::with_capacity(cut + text::TRUNCATED_SUFFIX.len());
        clipped.push_str(message.content.get(..cut).unwrap_or_default());
        clipped.push_str(text::TRUNCATED_SUFFIX);
        let before = message.content.len();
        record(
            out,
            at,
            message,
            clipped,
            ContextChangeReason::ArgsTruncated,
            before,
        );
    }
}

/// `content` (`chars` characters, more than both ends) with its middle
/// cut out: the first and last 1500 characters around a note of how many
/// were left out. The tail is found from the end, so the middle is never
/// walked.
fn soft_trim(content: &str, chars: usize) -> String {
    let (head_end, tail_start) = ends(content);
    let omitted = chars.saturating_sub(RETAIN_HEAD_CHARS + RETAIN_TAIL_CHARS);
    let head = content.get(..head_end).unwrap_or_default();
    let tail = content.get(tail_start..).unwrap_or_default();
    text::soft_trimmed(head, omitted, tail)
}

/// Where the head a soft trim keeps ends, and where the tail starts, in
/// content of more than [`SOFT_TRIM_CHARS`] characters.
fn ends(content: &str) -> (usize, usize) {
    let head_end = content
        .char_indices()
        .nth(RETAIN_HEAD_CHARS)
        .map_or(content.len(), |(i, _)| i);
    let tail_start = content
        .char_indices()
        .nth_back(RETAIN_TAIL_CHARS - 1)
        .map_or(0, |(i, _)| i);
    (head_end, tail_start)
}

/// The rewritten content of stored message `at`, if a pass rewrote it.
fn current(rewrites: &[Rewrite], at: usize) -> Option<&str> {
    rewrites
        .binary_search_by_key(&at, |r| r.at)
        .ok()
        .and_then(|i| rewrites.get(i))
        .map(|r| r.content.as_str())
}

/// Records that stored message `at` is sent as `content`, keeping the
/// rewrites in stored order.
fn record(
    out: &mut Derivation,
    at: usize,
    message: &Message,
    content: String,
    reason: ContextChangeReason,
    before: usize,
) {
    let mut change = ContextRef::new(
        at,
        message.role.as_str(),
        reason,
        to_u64(before / 4),
        to_u64(content.len() / 4),
    );
    change.tool_call_id.clone_from(&message.tool_call_id);
    change.correlation_id.clone_from(&message.correlation_id);
    out.changes.push(change);
    match out.rewrites.binary_search_by_key(&at, |r| r.at) {
        Ok(i) => {
            if let Some(rewrite) = out.rewrites.get_mut(i) {
                rewrite.content = content;
            }
        }
        Err(i) => out.rewrites.insert(i, Rewrite { at, content }),
    }
}
