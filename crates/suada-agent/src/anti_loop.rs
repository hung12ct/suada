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
//! end the run. The thresholds and wording are Go's.
//!
//! Calls are compared by 64-bit hashes, kept in a fixed ring: recording a
//! call never allocates. Only equality within one run matters, so the
//! hasher's stability across Rust releases does not.

use std::hash::{DefaultHasher, Hasher as _};

use suada_core::{Message, Role};

use crate::error::LoopKind;
use crate::text;

/// Calls in a streak that earn a warning.
const WARN_AT: u32 = 3;

/// Calls in a streak that end the run.
const KILL_AT: u32 = 5;

/// The most recent calls the detector remembers; a streak longer than this
/// has long since been warned about and stopped.
const RING: usize = 30;

/// One tool call, by hashes of its tool, arguments and result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Entry {
    tool: u64,
    args: u64,
    result: u64,
}

impl Entry {
    const EMPTY: Self = Self {
        tool: 0,
        args: 0,
        result: 0,
    };

    fn new(tool: &str, args: &str, result: &str) -> Self {
        Self {
            tool: hash(tool),
            args: hash(args),
            result: hash(result),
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
#[derive(Debug, Default)]
pub(crate) struct LoopDetector {
    ring: [Entry; RING],
    /// Where the next call goes.
    head: usize,
    /// Calls held, at most [`RING`].
    len: usize,
}

impl LoopDetector {
    pub(crate) const fn new() -> Self {
        Self {
            ring: [Entry::EMPTY; RING],
            head: 0,
            len: 0,
        }
    }

    /// A detector that already holds the stored tool calls of `history`
    /// with their results, so a loop that spans user turns is caught. It
    /// counts what the live run counts, calls the tool ran: a call without
    /// a result is skipped, and so is one the loop answered itself (an
    /// error result without a correlation ID: dropped by a cap, refused,
    /// never started, or patched after an interruption). A warning the
    /// detector appended to a stored result is cut off first: its text
    /// names the streak length, so each warned result would otherwise hash
    /// differently and a streak would never reach the kill threshold
    /// across turns.
    pub(crate) fn from_history(history: &[Message]) -> Self {
        // Only the newest calls matter, so walk back from the end and stop
        // once the ring is full: an old, long session hashes 30 results,
        // not all of them. They land newest first, then get reversed.
        let mut detector = Self::new();
        let mut held = 0;
        'outer: for (at, msg) in history.iter().enumerate().rev() {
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
                let result = text::strip_loop_warning(&result.content);
                if let Some(slot) = detector.ring.get_mut(held) {
                    *slot = Entry::new(&call.name, &call.arguments, result);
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

    /// Records a finished call: `args` as the model wrote them, `result` as
    /// the model will read it.
    pub(crate) fn record(&mut self, tool: &str, args: &str, result: &str) {
        self.push(Entry::new(tool, args, result));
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
    /// tool ending at it; a call to another tool ends the streak.
    pub(crate) fn check(&self) -> Verdict {
        if self.len < WARN_AT as usize {
            return Verdict::Quiet;
        }
        let mut calls = self.newest_first();
        let Some(last) = calls.next() else {
            return Verdict::Quiet;
        };
        let (mut same_args, mut same_result) = (1_u32, 0_u32);
        for prev in calls.take_while(|prev| prev.tool == last.tool) {
            if prev.args == last.args {
                same_args += 1;
            } else if prev.result == last.result {
                same_result += 1;
            }
        }
        judge(LoopKind::SameArguments, same_args)
            .or_else(|| judge(LoopKind::SameResult, same_result))
            .unwrap_or(Verdict::Quiet)
    }
}

fn judge(kind: LoopKind, count: u32) -> Option<Verdict> {
    if count >= KILL_AT {
        Some(Verdict::Kill { kind, count })
    } else if count >= WARN_AT {
        Some(Verdict::Warn { kind, count })
    } else {
        None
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

    fn feed(detector: &mut LoopDetector, calls: &[(&str, &str, &str)]) -> Vec<Verdict> {
        calls
            .iter()
            .map(|(tool, args, result)| {
                detector.record(tool, args, result);
                detector.check()
            })
            .collect()
    }

    #[test]
    fn same_arguments_warn_at_three_and_kill_at_five() {
        let mut d = LoopDetector::new();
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
        let mut d = LoopDetector::new();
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
        let mut d = LoopDetector::new();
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
        let mut d = LoopDetector::new();
        let x = ("search", "x", "r");
        let verdicts = feed(&mut d, &[x, x, ("fetch", "1", "page"), x]);
        assert!(verdicts.iter().all(|v| *v == Verdict::Quiet));
    }

    #[test]
    fn the_ring_keeps_the_newest_calls() {
        let mut d = LoopDetector::new();
        for i in 0..RING + 7 {
            d.record("t", &i.to_string(), &i.to_string());
        }
        assert_eq!(d.len, RING);
        let newest: Vec<_> = d.newest_first().collect();
        assert_eq!(newest.len(), RING);
        assert_eq!(newest[0], Entry::new("t", "36", "36"));
        assert_eq!(newest[RING - 1], Entry::new("t", "7", "7"));
        // The streak is still judged across the wrap.
        for _ in 0..3 {
            d.record("t", "same", "r");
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
        let mut d = LoopDetector::from_history(&history);
        d.record("search", "e", "r");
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
        let d = LoopDetector::from_history(&history);
        assert_eq!(d.len, RING);
        let newest: Vec<_> = d.newest_first().collect();
        let last = (RING + 2).to_string();
        assert_eq!(newest[0], Entry::new("search", &last, "r"));
        assert_eq!(newest[RING - 1], Entry::new("search", "3", "r"));
    }

    #[test]
    fn history_counts_only_calls_the_tool_ran() {
        // Two ran (they have correlation IDs); two were dropped by the
        // per-turn cap. Live, the next identical call makes three.
        let calls: Vec<_> = (1..=4)
            .map(|i| ToolCall::new(format!("c{i}"), "search", "x"))
            .collect();
        let ran = |id: &str| {
            let mut m = Message::tool_result(id, "r");
            m.correlation_id = Some(format!("corr-{id}"));
            m
        };
        let history = vec![
            Message::assistant_tool_calls("", calls),
            ran("c1"),
            ran("c2"),
            Message::tool_error("c3", "dropped"),
            Message::tool_error("c4", "dropped"),
        ];
        let mut d = LoopDetector::from_history(&history);
        d.record("search", "x", "r");
        assert_eq!(
            d.check(),
            Verdict::Warn {
                kind: LoopKind::SameArguments,
                count: 3
            }
        );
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
        let d = LoopDetector::from_history(&history);
        let newest: Vec<_> = d.newest_first().collect();
        assert_eq!(
            newest,
            [
                Entry::new("search", "b", "rb"),
                Entry::new("search", "a", "ra")
            ]
        );
    }

    #[test]
    fn an_empty_history_seeds_nothing() {
        let d = LoopDetector::from_history(&[]);
        assert_eq!(d.check(), Verdict::Quiet);
        assert_eq!(d.newest_first().count(), 0);
    }
}
