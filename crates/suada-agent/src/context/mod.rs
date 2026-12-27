//! What one request sends: stored history derived into the request's
//! messages.
//!
//! [`derive`] is pure: the newest compaction record folds its summary into
//! the system prompt and stands in for everything before it, the history
//! window drops old turns, and the budget passes rewrite long payloads. It
//! returns a [`Derivation`] (where the request's messages sit in stored
//! history, plus the rewritten contents) without copying a message.
//! [`Request`] then lays that out in place over the history for the length
//! of one model call and undoes it on drop, so the stored history is never
//! changed by a request and a request is always the derivation of the
//! history it was built from, plus the hints the loop declares.

mod layout;
mod prune;
mod request;

use std::num::{NonZeroU64, NonZeroUsize};

use suada_core::event::{ContextPolicy, ContextRef, ContextTraceEvent};
use suada_core::{ContentPart, Message, ToolSpec};

pub(crate) use layout::Layout;
pub(crate) use layout::{snap_in_turn, snap_to_user};
pub(crate) use request::{Report, Request};

/// Where each request asks the provider for prompt-cache breakpoints
/// ([`Message::cache_hint`]), set with
/// [`AgentBuilder::prompt_cache`](crate::AgentBuilder::prompt_cache).
/// Breakpoints go on the request only; the stored history is not marked.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PromptCache {
    /// No breakpoints from the agent; those the stored messages carry
    /// still go out.
    Off,
    /// After the system prompt: repeat requests read the prompt (and, on
    /// Anthropic, the tools ahead of it) from the cache.
    SystemPrompt,
    /// After the system prompt and after the last stored message of each
    /// request: every model call of a tool loop, and every turn, reads
    /// the conversation so far from the cache and writes only what is new.
    /// The dynamic context and hints come after the breakpoint, so they
    /// never break the cached prefix. The Go reference marks the system
    /// prompt only.
    #[default]
    Conversation,
}

/// The window a compactor applies when none is configured, so configuring
/// a compactor alone is never a silent no-op.
pub(crate) const DEFAULT_COMPACTION_WINDOW: NonZeroUsize = NonZeroUsize::MIN.saturating_add(99);

/// What the derivation reads from the agent's configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Policy {
    /// The history window: about how many conversation messages a request
    /// carries.
    pub(crate) window: Option<NonZeroUsize>,
    /// The estimated token ceiling of a request.
    pub(crate) token_budget: Option<NonZeroU64>,
    /// The whole history is one turn: a worker's, whose later user messages
    /// are instructions for the task the first one sets.
    pub(crate) one_turn: bool,
    /// What the run's requests settled on, once it has sent one.
    pub(crate) settled: Option<Settled>,
}

/// The history when a run's requests last had to change anyway: at its
/// first request, and whenever the window or a compaction moved the start.
/// Up to here depth pruning holds still; past it, it moves in steps (see
/// [`prune`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Settled {
    /// Where the kept conversation started in stored history.
    pub(crate) start: usize,
    /// How many messages were stored.
    pub(crate) len: usize,
}

/// A message whose content the request replaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Rewrite {
    /// Its index in stored history.
    pub(crate) at: usize,
    /// The content the request sends in its place.
    pub(crate) content: String,
}

/// One derivation of stored history into a request.
#[derive(Debug)]
pub(crate) struct Derivation {
    /// Where the request's messages sit in stored history.
    pub(crate) layout: Layout,
    /// Rewritten contents, by ascending stored index.
    pub(crate) rewrites: Vec<Rewrite>,
    /// Which budget path ran.
    pub(crate) policy: ContextPolicy,
    /// Every rewrite, grouped by the pass that made it.
    pub(crate) changes: Vec<ContextRef>,
    /// Thoughts announcing budget pressure.
    pub(crate) notices: Vec<String>,
    /// For the next derivation of the run's.
    pub(crate) settled: Settled,
}

/// Derives the request for `stored` under `policy`.
pub(crate) fn derive(stored: &[Message], policy: Policy) -> Derivation {
    let layout = Layout::new(stored, policy.window, policy.one_turn);
    let settled = policy
        .settled
        .filter(|s| s.start == layout.start)
        .unwrap_or(Settled {
            start: layout.start,
            len: stored.len(),
        });
    let mut derivation = Derivation {
        layout,
        rewrites: Vec::new(),
        policy: ContextPolicy::Default,
        changes: Vec::new(),
        notices: Vec::new(),
        settled,
    };
    prune::apply_budget(&layout.view(stored), policy.token_budget, &mut derivation);
    derivation
}

impl Derivation {
    /// The trace for this derivation of `stored`, fed to `iteration`, when
    /// it rewrote a message or the window dropped any. A summary alone
    /// reports nothing: every request of a compacted session carries one,
    /// and the compaction was reported when it happened. Takes the changes,
    /// so it reports once.
    pub(crate) fn take_trace(
        &mut self,
        stored: &[Message],
        iteration: u32,
    ) -> Option<ContextTraceEvent> {
        let dropped = self.layout.window_dropped();
        if self.changes.is_empty() && dropped == 0 {
            return None;
        }
        let view = self.layout.view(stored);
        Some(ContextTraceEvent {
            policy: self.policy,
            iteration,
            changes: std::mem::take(&mut self.changes),
            est_tokens_before: estimate_tokens(stored),
            est_tokens_after: view.estimate(&self.rewrites),
            window_start: if dropped == 0 { 0 } else { self.layout.start },
            window_dropped: dropped,
            summary_index: self.layout.record.unwrap_or(0),
        })
    }
}

/// The request-size estimate the budget works from: four bytes of content,
/// text parts or tool-call arguments per token, rounded down per message
/// and call, as in Go, plus [`IMAGE_TOKENS`] per image (Go counts images as
/// nothing, so a screenshot-heavy session never trips its budget).
pub(crate) fn estimate_tokens(messages: &[Message]) -> u64 {
    messages
        .iter()
        .map(|m| message_tokens(m, m.content.len()))
        .sum()
}

/// What one image is counted as: about what Anthropic bills for a
/// full-size image (1092 x 1092 pixels at 750 pixels a token), and above
/// `OpenAI`'s high-detail tile cost. Sizes are not read: a source may be a
/// URL, and the estimate must stay cheap.
pub(crate) const IMAGE_TOKENS: u64 = 1600;

/// The estimate for `message` with content `content_len` bytes long.
fn message_tokens(message: &Message, content_len: usize) -> u64 {
    let calls: usize = message
        .tool_calls
        .iter()
        .map(|c| c.arguments.len() / 4)
        .sum();
    let mut parts = 0;
    let mut images = 0;
    for part in &message.parts {
        match part {
            ContentPart::Text { text } => parts += text.len() / 4,
            ContentPart::Image(_) => images += 1,
            // Unknown parts are kept but rarely sent; not worth sizing.
            _ => {}
        }
    }
    to_u64(content_len / 4 + calls + parts)
        .saturating_add(to_u64(images).saturating_mul(IMAGE_TOKENS))
}

/// The tokens a request's tool definitions take, four bytes a token: the
/// same for every request of an agent, so it is taken off the budget once.
pub(crate) fn tool_tokens(specs: &[ToolSpec]) -> u64 {
    specs
        .iter()
        .map(|s| to_u64((s.name.len() + s.description.len() + s.parameters.get().len()) / 4))
        .sum()
}

fn to_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
