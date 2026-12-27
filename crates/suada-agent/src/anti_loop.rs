//! The loop detector: notices a model calling the same tool over and over
//! and first warns it, then stops the run.
//!
//! It watches the run's most recent tool calls, newest last, and counts the
//! trailing streak of calls to the same tool as the newest one: calls with
//! the same arguments (whatever they returned, since a tool wrapping a
//! model words its result differently each time), and calls with other
//! arguments that returned the same result (flailing against one wall).
//! Three of either earn a warning appended to the newest result; five of
//! the same arguments, or five same results besides the newest call's own,
//! end the run (Go's thresholds and wording, adjustable with
//! [`LoopPolicy`]). A person's answers ([`Message::answered`]) say nothing
//! about a model flailing: "yes" to several questions is no streak, nor is
//! one question answered anew each time.
//!
//! A streak counts model decisions, not calls: the calls of one assistant
//! message (a parallel fan-out over six items that each answer "ok") are
//! one decision and never match each other. And a user message starts
//! over: a user asking for the build status on every turn is not a model
//! stuck in a loop. Go counts every call and seeds across user turns, so a
//! fan-out ends the run and a polled tool stays killed for the rest of the
//! session.
//!
//! Calls are compared by 64-bit hashes, kept in a fixed ring: recording a
//! call never allocates. Only equality within one run matters, so the
//! hasher's stability across Rust releases does not.

use std::hash::{DefaultHasher, Hasher as _};
use std::num::NonZeroU32;

use suada_core::{Message, Role};

use crate::error::LoopKind;
use crate::text;

/// When the loop detector warns the model and when it ends the run. Set it
/// with [`AgentBuilder::loop_detection`](crate::AgentBuilder::loop_detection).
///
/// The default warns at a streak of three model decisions and stops at
/// five; [`LoopPolicy::off`] disables the detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopPolicy {
    /// `None`: off.
    thresholds: Option<(NonZeroU32, NonZeroU32)>,
}

impl LoopPolicy {
    const WARN_AT: NonZeroU32 = NonZeroU32::MIN.saturating_add(2);
    const STOP_AT: NonZeroU32 = NonZeroU32::MIN.saturating_add(4);

    /// Warns at a streak of three, stops at five.
    pub const fn new() -> Self {
        Self {
            thresholds: Some((Self::WARN_AT, Self::STOP_AT)),
        }
    }

    /// No warnings and no stops.
    pub const fn off() -> Self {
        Self { thresholds: None }
    }

    /// Warns from a streak of `warn` on. Has no effect on a policy that is
    /// off.
    #[must_use]
    pub const fn warn_at(mut self, warn: NonZeroU32) -> Self {
        if let Some((_, stop)) = self.thresholds {
            self.thresholds = Some((warn, stop));
        }
        self
    }

    /// Ends the run at a streak of `stop`. Has no effect on a policy that
    /// is off.
    #[must_use]
    pub const fn stop_at(mut self, stop: NonZeroU32) -> Self {
        if let Some((warn, _)) = self.thresholds {
            self.thresholds = Some((warn, stop));
        }
        self
    }
}

impl Default for LoopPolicy {
    fn default() -> Self {
        Self::new()
    }
}

/// The most recent calls the detector remembers; a streak longer than this
/// has long since been warned about and stopped.
const RING: usize = 30;

/// One tool call, by hashes of its tool, arguments and result, and the
/// decision it came from: the stored index of the assistant message.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Entry {
    tool: u64,
    args: u64,
    result: u64,
    step: usize,
    /// A person gave the result.
    answered: bool,
}

impl Entry {
    const EMPTY: Self = Self {
        tool: 0,
        args: 0,
        result: 0,
        step: usize::MAX,
        answered: false,
    };

    fn new(step: usize, tool: &str, args: &str, result: &str, answered: bool) -> Self {
        Self {
            tool: hash(tool),
            args: hash(args),
            result: hash(result),
            step,
            answered,
        }
    }
}

fn hash(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(text.as_bytes());
    hasher.finish()
}

/// What the detector makes of the calls so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Nothing looks like a loop.
    Quiet,
    /// The newest call extends a streak of `count`: warn the model.
    Warn { kind: LoopKind, count: u32 },
    /// The streak is too long: end the run.
    Kill { kind: LoopKind, count: u32 },
}

/// The run's most recent tool calls. Owned by one run, so no lock.
#[derive(Debug)]
pub(crate) struct LoopDetector {
    policy: LoopPolicy,
    ring: [Entry; RING],
    /// Where the next call goes.
    head: usize,
    /// Calls held, at most [`RING`].
    len: usize,
}

impl LoopDetector {
    pub(crate) const fn new(policy: LoopPolicy) -> Self {
        Self {
            policy,
            ring: [Entry::EMPTY; RING],
            head: 0,
            len: 0,
        }
    }

    /// A detector that already holds the stored tool calls of `history`
    /// since its last user message with their results, so a run that
    /// continues a turn (no new user message) picks the streak up. It
    /// counts what the live run counts, calls the tool ran: a call without
    /// a result is skipped, and so is one the loop answered itself (an
    /// error result without a correlation ID: dropped by a cap, refused,
    /// never started, or patched after an interruption). A warning the
    /// detector appended to a stored result is cut off first: its text
    /// names the streak length, so each warned result would otherwise hash
    /// differently and a streak would never reach the kill threshold
    /// across turns.
    pub(crate) fn from_history(policy: LoopPolicy, history: &[Message]) -> Self {
        // Only the newest calls matter, so walk back from the end and stop
        // once the ring is full or at a user message: an old, long session
        // hashes at most 30 results. They land newest first, then get
        // reversed.
        let mut detector = Self::new(policy);
        if policy.thresholds.is_none() {
            return detector;
        }
        let mut held = 0;
        'outer: for (at, msg) in history.iter().enumerate().rev() {
            if msg.role == Role::User {
                break;
            }
            if msg.role != Role::Assistant || msg.tool_calls.is_empty() {
                continue;
            }
            let after = history.get(at + 1..).unwrap_or_default();
            for (i, call) in msg.tool_calls.iter().enumerate().rev() {
                // A provider may reuse an ID within a turn: the k-th call
                // with it pairs with the k-th result for it.
                let nth = msg.tool_calls.get(..i).map_or(0, |before| {
                    before.iter().filter(|c| c.id == call.id).count()
                });
                let Some(result) = result_for(after, &call.id, nth) else {
                    continue;
                };
                if result.is_error && result.correlation_id.is_none() {
                    continue;
                }
                let text = text::strip_loop_warning(&result.content);
                if let Some(slot) = detector.ring.get_mut(held) {
                    *slot = Entry::new(at, &call.name, &call.arguments, text, result.answered);
                }
                held += 1;
                if held == RING {
                    break 'outer;
                }
            }
        }
        if let Some(seeded) = detector.ring.get_mut(..held) {
            seeded.reverse();
        }
        detector.len = held;
        detector.head = held % RING;
        detector
    }

    /// Records a finished call of the decision stored at `step`: `args` as
    /// the model wrote them, `result` as the model will read it, `answered`
    /// if a person gave it.
    pub(crate) fn record(
        &mut self,
        step: usize,
        tool: &str,
        args: &str,
        result: &str,
        answered: bool,
    ) {
        if self.policy.thresholds.is_some() {
            self.push(Entry::new(step, tool, args, result, answered));
        }
    }

    fn push(&mut self, entry: Entry) {
        if let Some(slot) = self.ring.get_mut(self.head) {
            *slot = entry;
        }
        self.head = (self.head + 1) % RING;
        self.len = (self.len + 1).min(RING);
    }

    /// The calls held, newest first. The newest sits just before `head`;
    /// once the ring has wrapped, the slots from `head` on hold the oldest.
    fn newest_first(&self) -> impl Iterator<Item = Entry> + '_ {
        let (before, after) = self.ring.split_at(self.head);
        before
            .iter()
            .rev()
            .chain(after.iter().rev())
            .take(self.len)
            .copied()
    }

    /// Judges the newest call. The streak is the run of calls to the same
    /// tool ending at it; a call to another tool ends the streak. Each
    /// earlier decision counts once, and the newest call's own decision
    /// not at all.
    pub(crate) fn check(&self) -> Verdict {
        let Some((warn, stop)) = self.policy.thresholds else {
            return Verdict::Quiet;
        };
        let mut calls = self.newest_first();
        let Some(last) = calls.next() else {
            return Verdict::Quiet;
        };
        let (mut same_args, mut same_result) = (1_u32, 0_u32);
        // The decision each count last took a match from.
        let (mut args_step, mut result_step) = (last.step, last.step);
        for prev in calls.take_while(|prev| prev.tool == last.tool) {
            let answered = prev.answered && last.answered;
            if prev.args == last.args {
                if answered && prev.result != last.result {
                    continue;
                }
                if prev.step != args_step {
                    same_args += 1;
                    args_step = prev.step;
                }
            } else if prev.result == last.result
                && !(prev.answered || last.answered)
                && prev.step != result_step
            {
                same_result += 1;
                result_step = prev.step;
            }
        }
        let judge = |kind, count: u32| {
            if count >= stop.get() {
                Some(Verdict::Kill { kind, count })
            } else if count >= warn.get() {
                Some(Verdict::Warn { kind, count })
            } else {
                None
            }
        };
        judge(LoopKind::SameArguments, same_args)
            .or_else(|| judge(LoopKind::SameResult, same_result))
            .unwrap_or(Verdict::Quiet)
    }
}

/// The `nth` (from 0) tool message answering call `id` among the messages
/// after its request, before the next model turn.
fn result_for<'h>(after: &'h [Message], id: &str, nth: usize) -> Option<&'h Message> {
    after
        .iter()
        .take_while(|m| m.role != Role::Assistant)
        .filter(|m| m.role == Role::Tool && m.tool_call_id.as_deref() == Some(id))
        .nth(nth)
}

#[cfg(test)]
mod tests {
    use suada_core::ToolCall;

    use super::*;

    /// Feeds each call as a decision of its own.
    fn feed(detector: &mut LoopDetector, calls: &[(&str, &str, &str)]) -> Vec<Verdict> {
        calls
            .iter()
            .map(|(tool, args, result)| {
                let step = detector.len + 1000;
                detector.record(step, tool, args, result, false);
                detector.check()
            })
            .collect()
    }

    fn detector() -> LoopDetector {
        LoopDetector::new(LoopPolicy::new())
    }

    #[test]
    fn same_arguments_warn_at_three_and_kill_at_five() {
        let mut d = detector();
        let call = ("search", r#"{"q":"x"}"#, "nothing");
        let verdicts = feed(&mut d, &[call; 5]);
        let kind = LoopKind::SameArguments;
        assert_eq!(
            verdicts,
            [
                Verdict::Quiet,
                Verdict::Quiet,
                Verdict::Warn { kind, count: 3 },
                Verdict::Warn { kind, count: 4 },
                Verdict::Kill { kind, count: 5 },
            ]
        );
    }

    #[test]
    fn same_arguments_count_whatever_the_result() {
        // A tool wrapping a model words its answer differently each time.
        let mut d = detector();
        let verdicts = feed(
            &mut d,
            &[
                ("agent", "{}", "a"),
                ("agent", "{}", "b"),
                ("agent", "{}", "c"),
            ],
        );
        assert_eq!(
            verdicts.last(),
            Some(&Verdict::Warn {
                kind: LoopKind::SameArguments,
                count: 3
            })
        );
    }

    #[test]
    fn a_same_result_streak_does_not_count_the_newest_call() {
        let mut d = detector();
        let calls = [
            ("s", "1", "r"),
            ("s", "2", "r"),
            ("s", "3", "r"),
            ("s", "4", "r"),
        ];
        let verdicts = feed(&mut d, &calls);
        assert_eq!(verdicts[2], Verdict::Quiet);
        assert_eq!(
            verdicts[3],
            Verdict::Warn {
                kind: LoopKind::SameResult,
                count: 3
            }
        );
        let more = feed(&mut d, &[("s", "5", "r"), ("s", "6", "r")]);
        assert_eq!(
            more[1],
            Verdict::Kill {
                kind: LoopKind::SameResult,
                count: 5
            }
        );
    }

    #[test]
    fn another_tool_ends_the_streak() {
        let mut d = detector();
        let x = ("search", "x", "r");
        let verdicts = feed(&mut d, &[x, x, ("fetch", "1", "page"), x]);
        assert!(verdicts.iter().all(|v| *v == Verdict::Quiet));
    }

    #[test]
    fn the_ring_keeps_the_newest_calls() {
        let mut d = detector();
        for i in 0..RING + 7 {
            d.record(i, "t", &i.to_string(), &i.to_string(), false);
        }
        assert_eq!(d.len, RING);
        let newest: Vec<_> = d.newest_first().collect();
        assert_eq!(newest.len(), RING);
        assert_eq!(newest[0], Entry::new(36, "t", "36", "36", false));
        assert_eq!(newest[RING - 1], Entry::new(7, "t", "7", "7", false));
        // The streak is still judged across the wrap.
        for step in 100..103 {
            d.record(step, "t", "same", "r", false);
        }
        assert!(matches!(d.check(), Verdict::Warn { count: 3, .. }));
    }

    fn round_trip(id: &str, args: &str, result: &str) -> [Message; 2] {
        [
            Message::assistant_tool_calls("", vec![ToolCall::new(id, "search", args)]),
            Message::tool_result(id, result),
        ]
    }

    #[test]
    fn history_seeds_the_detector_without_its_own_warnings() {
        let warned = format!("r{}", text::loop_warning("search", LoopKind::SameResult, 3));
        let mut history = vec![Message::user("go")];
        history.extend(round_trip("h1", "a", "r"));
        history.extend(round_trip("h2", "b", "r"));
        history.extend(round_trip("h3", "c", "r"));
        history.extend(round_trip("h4", "d", &warned));
        let mut d = LoopDetector::from_history(LoopPolicy::new(), &history);
        d.record(100, "search", "e", "r", false);
        assert_eq!(
            d.check(),
            Verdict::Warn {
                kind: LoopKind::SameResult,
                count: 4
            }
        );
    }

    #[test]
    fn history_skips_calls_without_a_result_and_keeps_only_the_newest() {
        let mut history = vec![
            Message::assistant_tool_calls("", vec![ToolCall::new("d", "search", "x")]),
            Message::user("next"),
        ];
        for i in 0..RING + 3 {
            history.extend(round_trip(&format!("h{i}"), &i.to_string(), "r"));
        }
        let d = LoopDetector::from_history(LoopPolicy::new(), &history);
        assert_eq!(d.len, RING);
        let newest: Vec<_> = d.newest_first().collect();
        let last = (RING + 2).to_string();
        assert_eq!(newest[0].args, hash(&last));
        assert_eq!(newest[RING - 1].args, hash("3"));
    }

    #[test]
    fn history_counts_only_calls_the_tool_ran() {
        // Two decisions ran (their results have correlation IDs); a third
        // was dropped by the per-turn cap. Live, the next identical call
        // makes three, not four.
        let ran = |id: &str| {
            let mut m = Message::tool_result(id, "r");
            m.correlation_id = Some(format!("corr-{id}"));
            m
        };
        let call =
            |id: &str| Message::assistant_tool_calls("", vec![ToolCall::new(id, "search", "x")]);
        let history = vec![
            Message::user("go"),
            call("c1"),
            ran("c1"),
            call("c2"),
            ran("c2"),
            call("c3"),
            Message::tool_error("c3", "dropped"),
        ];
        let mut d = LoopDetector::from_history(LoopPolicy::new(), &history);
        d.record(100, "search", "x", "r", false);
        assert_eq!(
            d.check(),
            Verdict::Warn {
                kind: LoopKind::SameArguments,
                count: 3
            }
        );
    }

    #[test]
    fn one_decision_fanning_out_is_not_a_loop() {
        // Six writes in one assistant message, each answering "ok".
        let mut d = detector();
        for i in 0..6 {
            d.record(7, "mark_done", &i.to_string(), "ok", false);
            assert_eq!(d.check(), Verdict::Quiet, "call {i}");
        }
        // The same fan-out repeated over decisions still counts once each.
        for step in [9, 11, 13] {
            for i in 0..3 {
                d.record(step, "mark_done", &format!("{step}-{i}"), "ok", false);
            }
        }
        assert_eq!(
            d.check(),
            Verdict::Warn {
                kind: LoopKind::SameResult,
                count: 3
            }
        );
    }

    #[test]
    fn a_user_message_starts_the_streak_over() {
        // The user asks for the build status on five turns.
        let mut history = Vec::new();
        for turn in 0..5 {
            history.push(Message::user(format!("status now? {turn}")));
            history.extend(round_trip(&format!("s{turn}"), "{}", "building"));
            history.push(Message::assistant("still building"));
        }
        history.push(Message::user("and now?"));
        let mut d = LoopDetector::from_history(LoopPolicy::new(), &history);
        d.record(100, "search", "{}", "building", false);
        assert_eq!(d.check(), Verdict::Quiet);
    }

    #[test]
    fn a_policy_that_is_off_never_warns() {
        let mut d = LoopDetector::new(LoopPolicy::off());
        let verdicts = feed(&mut d, &[("s", "x", "r"); 8]);
        assert!(verdicts.iter().all(|v| *v == Verdict::Quiet));
        let lenient = LoopPolicy::new()
            .warn_at(NonZeroU32::new(4).unwrap())
            .stop_at(NonZeroU32::new(6).unwrap());
        let mut d = LoopDetector::new(lenient);
        let verdicts = feed(&mut d, &[("s", "x", "r"); 6]);
        assert_eq!(verdicts[2], Verdict::Quiet);
        assert!(matches!(verdicts[3], Verdict::Warn { count: 4, .. }));
        assert!(matches!(verdicts[5], Verdict::Kill { count: 6, .. }));
    }

    #[test]
    fn a_reused_call_id_pairs_each_call_with_its_own_result() {
        let calls = vec![
            ToolCall::new("search", "search", "a"),
            ToolCall::new("search", "search", "b"),
        ];
        let history = vec![
            Message::assistant_tool_calls("", calls),
            Message::tool_result("search", "ra"),
            Message::tool_result("search", "rb"),
        ];
        let d = LoopDetector::from_history(LoopPolicy::new(), &history);
        let newest: Vec<_> = d.newest_first().collect();
        assert_eq!(
            newest,
            [
                Entry::new(0, "search", "b", "rb", false),
                Entry::new(0, "search", "a", "ra", false)
            ]
        );
    }

    #[test]
    fn an_empty_history_seeds_nothing() {
        let d = LoopDetector::from_history(LoopPolicy::new(), &[]);
        assert_eq!(d.check(), Verdict::Quiet);
        assert_eq!(d.newest_first().count(), 0);
    }
}
