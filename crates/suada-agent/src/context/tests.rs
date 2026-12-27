use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{Arc, Mutex};

use futures_util::StreamExt as _;
use serde_json::value::RawValue;
use suada_core::event::{ContextChangeReason, EventKind};
use suada_core::{
    BoxFuture, BoxStream, Compaction, ContentPart, Delta, GenerateRequest, ImagePart, ImageSource,
    LlmError, LlmProvider, Message, Role, SessionError, SessionManager, ToolCall, ToolSpec,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::Registry;
use suada_tools::fake::FakeTool;

use super::*;
use crate::{Agent, Compactor, text};

fn window(n: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(n)
}

fn record(summary: &str) -> Message {
    let mut m = Message::system(summary);
    m.compaction = Some(Compaction::new(2));
    m
}

/// The messages `history` sends under `policy`, and a check that building
/// and dropping the request left `history` as it was.
fn sent(history: &mut Vec<Message>, policy: Policy) -> Vec<Message> {
    let before = history.clone();
    let (request, _) = Request::derive(history, policy, 0);
    let out = request.to_vec();
    drop(request);
    assert_eq!(*history, before, "the request changed the history");
    out
}

fn contents(messages: &[Message]) -> Vec<&str> {
    messages.iter().map(|m| m.content.as_str()).collect()
}

#[test]
fn hints_are_undone_whichever_way_they_went_in() {
    let original = vec![Message::system("s"), Message::user("u")];
    let mut history = original.clone();
    {
        let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
        req.merge_system("hint <marker>", "<marker>");
        // A hint whose marker is already there stays out; another joins.
        req.merge_system("again", "<marker>");
        req.merge_system("more", "<other>");
        req.append(Message::system("tail"));
        req.stamp_cache();
        assert_eq!(contents(&req), ["s\n\nhint <marker>\n\nmore", "u", "tail"]);
        assert!(req[0].cache_hint);
    }
    assert_eq!(history, original);

    // As in Go, a system message that does not open the request gets no
    // merge: the hint opens the request on its own.
    let original = vec![Message::user("u"), Message::system("s")];
    let mut history = original.clone();
    {
        let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
        req.merge_system("hint", "<marker>");
        req.stamp_cache();
        assert_eq!(contents(&req), ["hint", "u", "s"]);
        assert!(req[0].cache_hint);
    }
    assert_eq!(history, original);

    let mut bare = vec![Message::user("u")];
    {
        let (mut req, _) = Request::derive(&mut bare, Policy::default(), 0);
        req.merge_system("hint", "<marker>");
        req.merge_system("more", "<other>");
        req.append(Message::system("tail"));
        req.stamp_cache();
        assert_eq!(contents(&req), ["hint\n\nmore", "u", "tail"]);
        assert!(req[0].cache_hint);
    }
    assert_eq!(bare, [Message::user("u")]);
}

#[test]
fn the_tail_breakpoint_marks_the_last_stored_message_and_is_undone() {
    let original = vec![
        Message::user("u"),
        Message::assistant_tool_calls("", vec![ToolCall::new("c", "t", "{}")]),
        Message::tool_result("c", "r"),
    ];
    let mut history = original.clone();
    {
        let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
        req.merge_system("hint", "<marker>");
        req.append(Message::user("dynamic"));
        req.stamp_cache();
        req.stamp_tail();
        let marked: Vec<bool> = req.iter().map(|m| m.cache_hint).collect();
        // hint (opens the request), u, call, result, dynamic.
        assert_eq!(marked, [true, false, false, true, false]);
    }
    assert_eq!(history, original);

    // A stored breakpoint stays, and is not undone either.
    let mut marked = original.clone();
    marked[2].cache_hint = true;
    let before = marked.clone();
    {
        let (mut req, _) = Request::derive(&mut marked, Policy::default(), 0);
        req.stamp_tail();
    }
    assert_eq!(marked, before);
}

#[test]
fn a_system_prompt_that_explains_chaining_gets_no_hint() {
    let mut history = vec![Message::system("use <marker> refs"), Message::user("u")];
    let original = history.clone();
    let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
    req.merge_system("hint", "<marker>");
    assert_eq!(*req, *original);
}

#[test]
fn a_far_window_cut_swaps_the_head_next_to_the_kept_turns() {
    // [s1, s2, u0, a0, u1, a1, u2, a2, u3, a3, u4]: 9 conversation
    // messages, window 2, step 1 → cut at a3 (9), snapped back to u3 (8),
    // far enough from the head to swap.
    let mut history = vec![Message::system("s1"), Message::system("s2")];
    for i in 0..4 {
        history.push(Message::user(format!("u{i}")));
        history.push(Message::assistant(format!("a{i}")));
    }
    history.push(Message::user("u4"));
    let policy = Policy {
        window: window(2),
        ..Policy::default()
    };
    let derivation = derive(&history, policy);
    assert_eq!(derivation.layout.start, 8);
    assert_eq!(derivation.layout.window_dropped(), 6);
    assert_eq!(
        contents(&sent(&mut history, policy)),
        ["s1", "s2", "u3", "a3", "u4"]
    );
}

#[test]
fn a_window_cut_inside_a_long_turn_keeps_its_task_and_whole_rounds() {
    let round = |i: u32| {
        [
            Message::assistant_tool_calls("", vec![ToolCall::new(format!("c{i}"), "t", "{}")]),
            Message::tool_result(format!("c{i}"), format!("r{i}")),
        ]
    };
    let mut history = vec![Message::system("s"), Message::user("task")];
    history.extend((1..=5).flat_map(round));
    let policy = Policy {
        window: window(4),
        ..Policy::default()
    };
    let derivation = derive(&history, policy);
    assert_eq!(derivation.layout.pinned, Some(1));
    // 11 conversation messages, window 4, step 2: cut at 1 + 8 = 9 (c5's
    // call is at 10), snapped back to the round start at 8 (c4).
    assert_eq!(derivation.layout.start, 8);
    assert_eq!(derivation.layout.window_dropped(), 6);
    assert_eq!(
        contents(&sent(&mut history, policy)),
        ["s", "task", "", "r4", "", "r5"]
    );
    // Without a system prompt the task opens the request.
    let mut bare = history.split_off(1);
    assert_eq!(
        contents(&sent(&mut bare, policy)),
        ["task", "", "r4", "", "r5"]
    );
}

#[test]
fn a_near_window_cut_rotates_the_head() {
    // [s, u0, a0, u1]: window 2 keeps u1; the head block and the gap
    // overlap, so the head rotates instead of swapping.
    let mut history = vec![
        Message::system("s"),
        Message::user("u0"),
        Message::assistant("a0"),
        Message::user("u1"),
    ];
    let policy = Policy {
        window: window(2),
        ..Policy::default()
    };
    // 3 conversation messages, window 2, step 1 → cut at 2 (a0) snaps
    // back to u0: nothing dropped.
    assert_eq!(
        contents(&sent(&mut history, policy)),
        ["s", "u0", "a0", "u1"]
    );
    history.push(Message::assistant("a1"));
    history.push(Message::user("u2"));
    assert_eq!(
        contents(&sent(&mut history, policy)),
        ["s", "u1", "a1", "u2"]
    );
}

#[test]
fn a_compaction_record_folds_into_the_system_prompt() {
    let mut history = vec![
        Message::system("s"),
        Message::user("u0"),
        Message::assistant("a0"),
        record("sum"),
        Message::user("u1"),
    ];
    let sent = sent(&mut history, Policy::default());
    assert_eq!(sent.len(), 2);
    assert_eq!(
        sent[0].content,
        format!(
            "s{}{}",
            text::SUMMARY_SEPARATOR,
            text::framed_summary("sum")
        )
    );
    assert_eq!(sent[1].content, "u1");
}

#[test]
fn without_a_system_prompt_the_record_carries_the_summary() {
    let mut history = vec![
        Message::user("u0"),
        Message::assistant("a0"),
        record("sum"),
        Message::user("u1"),
    ];
    let sent = sent(&mut history, Policy::default());
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].role, Role::System);
    assert_eq!(sent[0].content, text::framed_summary("sum"));
    assert_eq!(sent[0].compaction, None, "the request is not a record");
}

#[test]
fn a_record_stored_with_another_role_is_never_clipped_as_a_tool_result() {
    // `Message::compaction` is public data: a store can hand back a record
    // on a tool message. It still opens the request as the summary.
    let summary = "s".repeat(2000);
    let mut stored_record = Message::tool_result("t0", summary.as_str());
    stored_record.compaction = Some(Compaction::new(2));
    let mut history = vec![
        Message::user("u0"),
        stored_record,
        Message::user("u1"),
        Message::tool_result("t1", "r".repeat(2000)),
        Message::user("u2"),
    ];
    let policy = Policy {
        token_budget: NonZeroU64::new(100),
        ..Policy::default()
    };
    let derivation = derive(&history, policy);
    assert!(
        derivation.changes.iter().all(|c| c.index != 1),
        "the record is not rewritten"
    );
    assert!(derivation.changes.iter().any(|c| c.index == 3));
    let sent = sent(&mut history, policy);
    assert_eq!(sent[0].role, Role::System);
    assert_eq!(sent[0].content, text::framed_summary(&summary));
}

#[test]
fn system_messages_after_the_record_stay_with_the_head_under_a_window() {
    // Go's view counts them in its leading system block, so the window
    // keeps them; the head then sits in two places in stored history.
    let mut history = vec![
        Message::system("s"),
        Message::user("u0"),
        record("sum"),
        Message::system("extra"),
    ];
    for i in 1..5 {
        history.push(Message::user(format!("u{i}")));
        history.push(Message::assistant(format!("a{i}")));
    }
    let policy = Policy {
        window: window(2),
        ..Policy::default()
    };
    let derivation = derive(&history, policy);
    assert_eq!(derivation.layout.extra, 1);
    let sent = sent(&mut history, policy);
    assert_eq!(contents(&sent[1..]), ["extra", "u4", "a4"]);
}

#[test]
fn trimming_counts_characters_and_spares_the_last_three() {
    let long = "日".repeat(4500);
    let mut history = vec![
        Message::system("s"),
        Message::user("u"),
        Message::assistant(long.clone()),
        Message::user("u2"),
        Message::assistant(long.clone()),
        Message::user("u3"),
    ];
    let mut derivation = derive(&history, Policy::default());
    assert_eq!(derivation.changes.len(), 1);
    assert_eq!(derivation.changes[0].index, 2);
    assert_eq!(derivation.changes[0].reason, ContextChangeReason::SoftTrim);
    let trace = derivation.take_trace(&history, 0).unwrap();
    assert!(trace.est_tokens_after < trace.est_tokens_before);
    let sent = sent(&mut history, Policy::default());
    let trimmed = &sent[2].content;
    assert!(trimmed.starts_with(&"日".repeat(1500)));
    assert!(trimmed.contains("... [1500 chars truncated] ..."));
    assert_eq!(sent[4].content, long, "protected");
}

#[test]
fn a_tool_loop_leaves_what_it_sent_alone_until_a_step_pays() {
    let result = "r".repeat(10_000);
    // The turn before the run ends in a long answer, trimmed as usual.
    let mut history = vec![
        Message::system("s"),
        Message::user("u0"),
        Message::assistant(result.clone()),
        Message::user("u1"),
        Message::assistant("a1"),
        Message::user("u2"),
    ];
    let policy = Policy {
        settled: Some(Settled {
            start: 1,
            len: history.len(),
        }),
        ..Policy::default()
    };
    let first = sent(&mut history, policy);
    assert!(first[2].content.len() < 4000);

    let mut last = first;
    let mut edits = Vec::new();
    for round in 0..24 {
        let id = format!("c{round}");
        let call = ToolCall::new(&id, "t", "{}");
        history.push(Message::assistant_tool_calls("", vec![call]));
        history.push(Message::tool_result(id, result.clone()));
        let now = sent(&mut history, policy);
        if now[..last.len()] != last[..] {
            edits.push(round);
        }
        last = now;
    }
    // Each trimmed result saves 7000 bytes, so ten make a step, taken once
    // the tenth is out of the last three messages.
    assert_eq!(edits, [11, 21]);
    let whole = last.iter().filter(|m| m.content == result).count();
    assert_eq!(whole, 4, "two steps trimmed twenty results");
}

/// Runs a tool loop over `history` as a turn does, `width` results of
/// `result(round)` a round, and returns the bytes each edit of an already
/// sent message saved, by round. A round whose window moved counts as 0.
fn edits(
    mut history: Vec<Message>,
    window: Option<NonZeroUsize>,
    rounds: usize,
    result: impl Fn(usize) -> String,
) -> Vec<(usize, usize)> {
    let mut policy = Policy {
        window,
        ..Policy::default()
    };
    let mut last: Option<(usize, Vec<Message>)> = None;
    let mut out = Vec::new();
    for round in 0..rounds {
        let start = derive(&history, policy).layout.start;
        let (request, report) = Request::derive(&mut history, policy, 0);
        let now = request.to_vec();
        drop(request);
        policy.settled = report.settled;
        if let Some((was, before)) = &last {
            let old: usize = before.iter().map(|m| m.content.len()).sum();
            let new: usize = now.iter().take(before.len()).map(|m| m.content.len()).sum();
            if *was != start {
                out.push((round, 0));
            } else if now[..before.len()] != before[..] {
                out.push((round, old - new));
            }
        }
        last = Some((start, now));
        let id = format!("c{round}");
        let call = ToolCall::new(&id, "t", "{}");
        history.push(Message::assistant_tool_calls("", vec![call]));
        history.push(Message::tool_result(id, result(round)));
    }
    out
}

#[test]
fn a_run_that_starts_on_a_wide_round_keeps_it_whole() {
    // A resume, or a compaction inside the run.
    let calls = (0..5).map(|i| ToolCall::new(format!("w{i}"), "t", "{}"));
    let mut history = vec![
        Message::user("u"),
        Message::assistant_tool_calls("", calls.collect()),
    ];
    history.extend((0..5).map(|i| Message::tool_result(format!("w{i}"), "r".repeat(10_000))));
    assert_eq!(edits(history, None, 5, |_| "ok".to_owned()), []);
}

#[test]
fn a_step_saves_what_it_promises_whatever_the_script() {
    // 3900 three-byte characters are never trimmed, so they save nothing.
    let mixed = |round: usize| match round % 8 {
        0 => "r".repeat(10_000),
        _ => "日".repeat(3900),
    };
    assert_eq!(edits(vec![Message::user("u")], None, 60, mixed), []);
    let steps = edits(vec![Message::user("u")], None, 60, |_| "日".repeat(8000));
    assert!(steps.len() > 2, "{steps:?}");
    assert!(steps.iter().all(|&(_, saved)| saved > 60_000), "{steps:?}");
}

#[test]
fn a_window_that_moves_inside_a_run_is_the_only_edit_then() {
    let history = vec![Message::system("s"), Message::user("u")];
    let edits = edits(history, window(40), 60, |_| "r".repeat(10_000));
    let slides: Vec<usize> = edits.iter().filter(|e| e.1 == 0).map(|e| e.0).collect();
    assert!(slides.len() >= 3, "{edits:?}");
    // No second edit right after a slide: the slide trimmed already.
    for &(round, saved) in edits.iter().filter(|e| e.1 > 0) {
        assert!(
            saved > 60_000 && !slides.contains(&(round - 1)),
            "{edits:?}"
        );
    }
}

#[test]
fn budget_pressure_inside_a_run_does_not_wait_for_a_step() {
    let mut history = vec![Message::user("u")];
    let policy = Policy {
        token_budget: NonZeroU64::new(3000),
        settled: Some(Settled { start: 0, len: 1 }),
        ..Policy::default()
    };
    for i in 0..3 {
        let id = format!("c{i}");
        history.push(Message::assistant_tool_calls(
            "x".repeat(4100),
            vec![ToolCall::new(&id, "t", "{}")],
        ));
        history.push(Message::tool_result(id, "r".repeat(600)));
    }
    let derivation = derive(&history, policy);
    assert_ne!(derivation.policy, ContextPolicy::Default);
    let trims = |c: &&ContextRef| c.reason == ContextChangeReason::SoftTrim;
    assert!(derivation.changes.iter().filter(trims).count() > 0);
}

#[test]
fn a_request_over_budget_truncates_tool_results_too() {
    // Over budget outright (~1127 > 200), and truncation alone brings it
    // under. Go skips the truncation once the estimate is over the budget
    // and only soft-trims, so this result would go out at 3000 characters.
    let result = "r".repeat(4500);
    let mut history = vec![
        Message::system("s"),
        Message::user("u"),
        Message::assistant_tool_calls("", vec![ToolCall::new("c1", "t", "{}")]),
        Message::tool_result("c1", result),
        Message::assistant("a"),
        Message::user("u2"),
    ];
    let policy = Policy {
        token_budget: NonZeroU64::new(200),
        ..Policy::default()
    };
    let derivation = derive(&history, policy);
    assert_eq!(derivation.policy, ContextPolicy::BudgetWarn);
    assert_eq!(derivation.notices.len(), 1, "{:?}", derivation.notices);
    assert!(derivation.notices[0].starts_with("Token budget near threshold"));
    assert_eq!(
        derivation.changes[0].reason,
        ContextChangeReason::ArgsTruncated
    );
    let sent = sent(&mut history, policy);
    assert_eq!(
        sent[3].content,
        format!("{}{}", "r".repeat(500), text::TRUNCATED_SUFFIX)
    );
}

#[test]
fn truncation_spares_the_results_the_model_is_about_to_read() {
    let long = |tag: &str| tag.repeat(3000);
    let mut history = vec![
        Message::system("s"),
        Message::user("u"),
        Message::assistant_tool_calls("", vec![ToolCall::new("c1", "t", "{}")]),
        Message::tool_result("c1", long("a")),
        Message::assistant_tool_calls("", vec![ToolCall::new("c2", "t", "{}")]),
        Message::tool_result("c2", long("b")),
        Message::tool_result("c3", long("c")),
    ];
    let policy = Policy {
        token_budget: NonZeroU64::new(2000),
        ..Policy::default()
    };
    let first = sent(&mut history, policy);
    assert!(first[3].content.ends_with(text::TRUNCATED_SUFFIX));
    assert_eq!(first[5].content, long("b"));
    assert_eq!(first[6].content, long("c"));

    // Depth pruning spares the whole round too, not only the last three.
    let mut wide = vec![
        Message::user("u"),
        Message::assistant_tool_calls("", vec![]),
    ];
    wide.extend((0..5).map(|i| Message::tool_result(format!("w{i}"), long("w"))));
    let pruned = sent(&mut wide, Policy::default());
    assert!(pruned.iter().skip(2).all(|m| m.content == long("w")));

    // Once a user message follows, those results are an old round.
    history.push(Message::user("next"));
    let later = sent(&mut history, policy);
    assert!(later[5].content.ends_with(text::TRUNCATED_SUFFIX));
}

#[test]
fn truncation_leaves_a_result_its_suffix_would_lengthen() {
    // 510 three-byte characters: clipped to 500 plus the suffix, it would
    // grow. 530 shrink.
    let mut history = vec![
        Message::user("u0"),
        Message::tool_result("t0", "日".repeat(510)),
        Message::tool_result("t1", "日".repeat(530)),
        Message::user("u1"),
    ];
    let policy = Policy {
        token_budget: NonZeroU64::new(800),
        ..Policy::default()
    };
    let derivation = derive(&history, policy);
    let indexes: Vec<usize> = derivation.changes.iter().map(|c| c.index).collect();
    assert_eq!(indexes, [2]);
    let sent = sent(&mut history, policy);
    assert_eq!(sent[1].content.chars().count(), 510);
    assert!(sent[2].content.ends_with(text::TRUNCATED_SUFFIX));
}

#[test]
fn an_untouched_request_reports_nothing_and_borrows_the_history() {
    let history = vec![Message::system("s"), Message::user("u")];
    let mut derivation = derive(&history, Policy::default());
    assert_eq!(derivation.rewrites, []);
    assert_eq!(derivation.take_trace(&history, 0), None);
}

#[test]
fn stamp_and_merge_in_either_order_restore_the_history() {
    // A stamp and a prepend never meet: one needs a system message first,
    // the other anything else.
    let original = vec![Message::user("u"), Message::system("s")];
    let mut history = original.clone();
    {
        let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
        req.append(Message::system("tail"));
        req.stamp_cache();
        req.merge_system("hint", "<marker>");
    }
    assert_eq!(history, original);

    let original = vec![Message::system("s"), Message::user("u")];
    let mut history = original.clone();
    {
        let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
        req.stamp_cache();
        assert!(req[0].cache_hint);
        req.merge_system("hint", "<marker>");
    }
    assert_eq!(history, original, "the stamp is undone where it went");
}

#[test]
fn a_panic_while_a_request_lives_restores_the_history() {
    let mut history = vec![
        Message::system("s"),
        Message::user("u0"),
        Message::assistant("a0"),
        record("sum"),
        Message::user("u1"),
        Message::assistant("r".repeat(5000)),
        Message::user("u2"),
        Message::assistant("a2"),
        Message::user("u3"),
    ];
    let original = history.clone();
    let policy = Policy {
        window: window(2),
        ..Policy::default()
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (mut req, _) = Request::derive(&mut history, policy, 0);
        req.merge_system("hint", "<marker>");
        req.stamp_cache();
        panic!("mid-call");
    }));
    assert!(result.is_err());
    assert_eq!(history, original);
}

#[test]
fn a_marker_quoted_by_the_summary_does_not_switch_a_hint_off() {
    let mut history = vec![
        Message::system("s"),
        Message::user("u0"),
        record("they used <marker> before"),
        Message::user("u1"),
    ];
    let (mut req, _) = Request::derive(&mut history, Policy::default(), 0);
    assert!(!req.system_mentions("<marker>"));
    req.merge_system("hint", "<marker>");
    assert!(req[0].content.ends_with("\n\nhint"));
}

/// Go's view and window, by copying: `compactedView`, `historyWindowStart`
/// and `applyHistoryWindow`, then the chaining-hint merge and the cache
/// stamp of `buildMsgsForLLM`.
fn reference(stored: &[Message], window: Option<usize>) -> Vec<Message> {
    let leading = |m: &[Message]| {
        m.iter()
            .take_while(|m| m.role == Role::System && m.compaction.is_none())
            .count()
    };
    let sys = leading(stored);
    let record = (sys..stored.len())
        .rev()
        .find(|&i| stored[i].compaction.is_some());
    let view: Vec<Message> = match record {
        None => stored.to_vec(),
        Some(rec) => {
            let framed = text::framed_summary(&stored[rec].content);
            let mut head = if sys == 0 {
                vec![Message::system(framed)]
            } else {
                let mut head = stored[..sys].to_vec();
                head[0].content = format!("{}{}{framed}", head[0].content, text::SUMMARY_SEPARATOR);
                head
            };
            head.extend_from_slice(&stored[rec + 1..]);
            head
        }
    };
    let vsys = leading(&view);
    let mut start = vsys;
    let mut pinned = None;
    if let Some(w) = window.filter(|&w| view.len() - vsys > w) {
        let step = (w / 2).max(1);
        let cut = vsys + (view.len() - vsys - w).div_ceil(step) * step;
        if let Some(i) = (vsys + 1..=cut).rev().find(|&i| view[i].role == Role::User) {
            start = i;
        } else if view[vsys].role == Role::User {
            // One long turn: cut at the latest round start, keep its task.
            let round = (vsys + 2..=cut)
                .rev()
                .find(|&i| view[i].role == Role::Assistant && view[i - 1].role == Role::Tool);
            if let Some(i) = round {
                start = i;
                pinned = Some(view[vsys].clone());
            }
        }
    }
    let mut out = view[..vsys].to_vec();
    out.extend(pinned);
    out.extend_from_slice(&view[start..]);
    if out.first().is_some_and(|m| m.role == Role::System) {
        out[0].content.push_str("\n\nhint");
    } else {
        out.insert(0, Message::system("hint"));
    }
    out[0].cache_hint = true;
    out
}

/// Histories of every shape the layout distinguishes: 0–2 system
/// messages, no record or one after 0–3 conversation messages, 0–2
/// system messages after it, and 0–7 conversation messages after that.
fn shapes() -> Vec<Vec<Message>> {
    let turn = |i: usize| match i % 4 {
        0 => Message::user(format!("u{i}")),
        1 => Message::assistant_tool_calls("", vec![ToolCall::new(format!("c{i}"), "t", "{}")]),
        2 => Message::tool_result(format!("c{}", i - 1), format!("r{i}")),
        _ => Message::assistant(format!("a{i}")),
    };
    let mut out = Vec::new();
    for sys in 0..=2 {
        for before in [None, Some(0), Some(1), Some(3)] {
            for extra in 0..=2 {
                for after in 0..=7 {
                    let mut h: Vec<Message> =
                        (0..sys).map(|i| Message::system(format!("s{i}"))).collect();
                    if let Some(before) = before {
                        h.extend((0..before).map(turn));
                        h.push(record("sum"));
                    } else if extra > 0 {
                        continue;
                    }
                    h.extend((0..extra).map(|i| Message::system(format!("x{i}"))));
                    h.extend((0..after).map(turn));
                    out.push(h);
                }
            }
        }
    }
    out
}

#[test]
fn every_layout_matches_a_copying_reference_and_restores_the_history() {
    let mut checked = 0;
    for stored in shapes() {
        for w in [None, Some(1), Some(2), Some(3), Some(4), Some(6)] {
            let mut history = stored.clone();
            let policy = Policy {
                window: w.and_then(NonZeroUsize::new),
                ..Policy::default()
            };
            {
                let (mut req, _) = Request::derive(&mut history, policy, 0);
                req.merge_system("hint", "<marker>");
                req.stamp_cache();
                assert_eq!(*req, *reference(&stored, w), "{stored:#?} window {w:?}");
            }
            assert_eq!(history, stored, "{stored:#?} window {w:?}");
            checked += 1;
        }
    }
    assert!(checked > 1000, "{checked}");
}

/// A deterministic xorshift generator, so the random test needs no crate
/// and fails the same way every run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % n as u64).unwrap()
    }

    fn text(&mut self, tag: &str) -> String {
        let unit = if self.below(2) == 0 { "x" } else { "é" };
        let len = [3, 300, 520, 4500, 50_001][self.below(5)];
        format!("{tag}{}", unit.repeat(len))
    }

    /// A history of any shape: leading system messages, records (some on
    /// a tool message), system messages mid-conversation, long tool and
    /// assistant messages, and breakpoints already set.
    fn history(&mut self) -> Vec<Message> {
        let mut out: Vec<Message> = (0..self.below(3))
            .map(|i| Message::system(format!("s{i}")))
            .collect();
        for i in 0..self.below(14) {
            let mut m = match self.below(7) {
                0 | 1 => Message::user(format!("u{i}")),
                2 => Message::assistant(self.text("a")),
                3 => Message::tool_result(format!("t{i}"), self.text("r")),
                4 => Message::system(format!("m{i}")),
                5 => record(&format!("sum{i}")),
                _ => {
                    let mut m = Message::tool_result(format!("t{i}"), self.text("rec"));
                    m.compaction = Some(Compaction::new(1));
                    m
                }
            };
            m.cache_hint = self.below(4) == 0;
            out.push(m);
        }
        out
    }
}

/// The request a derivation describes, built by copying: the view's
/// messages with the rewrites applied and the summary folded in.
fn copied(stored: &[Message], derivation: &Derivation) -> Vec<Message> {
    let view = derivation.layout.view(stored);
    let mut out: Vec<Message> = view
        .messages()
        .map(|(at, m)| {
            let mut m = m.clone();
            if let Some(r) = derivation.rewrites.iter().find(|r| r.at == at) {
                m.content.clone_from(&r.content);
            }
            m
        })
        .collect();
    if let (Some(rec), Some(head)) = (derivation.layout.record, out.first_mut()) {
        let framed = text::framed_summary(&stored[rec].content);
        if derivation.layout.synthetic() {
            *head = Message::system(framed);
        } else {
            head.content = format!("{}{}{framed}", head.content, text::SUMMARY_SEPARATOR);
        }
    }
    out
}

#[test]
fn random_histories_send_their_derivation_and_come_back_whole() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for case in 0..3000 {
        let stored = rng.history();
        let policy = Policy {
            window: NonZeroUsize::new(rng.below(9)),
            token_budget: NonZeroU64::new([0, 40, 400, 4000][rng.below(4)]),
            one_turn: false,
            settled: (rng.below(2) == 0).then(|| Settled {
                start: rng.below(3),
                len: rng.below(stored.len() + 1),
            }),
        };
        let want = copied(&stored, &derive(&stored, policy));
        let ops: Vec<usize> = (0..rng.below(5)).map(|_| rng.below(4)).collect();
        let panics = rng.below(5) == 0;
        let mut history = stored.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (mut req, _) = Request::derive(&mut history, policy, 0);
            assert_eq!(*req, *want, "case {case}: {stored:#?}");
            for &op in &ops {
                match op {
                    0 => req.merge_system("hint", "<marker>"),
                    1 => req.append(Message::system("tail")),
                    2 => req.stamp_cache(),
                    _ => _ = req.system_mentions("<marker>"),
                }
            }
            assert!(!panics, "mid-call");
        }));
        assert_eq!(result.is_err(), panics, "case {case}");
        assert_eq!(history, stored, "case {case}: {ops:?}");
    }
}

/// One entry of what the agent did, in order: a save or a request.
#[derive(Debug, Clone)]
enum Step {
    Saved(Vec<Message>),
    Sent(Vec<Message>),
}

type Log = Arc<Mutex<Vec<Step>>>;

struct LoggedSessions {
    inner: InMemorySessions,
    log: Log,
}

impl SessionManager for LoggedSessions {
    fn history<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Vec<Message>, SessionError>> {
        self.inner.history(key)
    }

    fn save_history<'a>(
        &'a self,
        key: &'a str,
        messages: &'a [Message],
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.log
            .lock()
            .unwrap()
            .push(Step::Saved(messages.to_vec()));
        self.inner.save_history(key, messages)
    }

    fn async_tasks<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<
        'a,
        Result<std::collections::BTreeMap<String, suada_core::AsyncTask>, SessionError>,
    > {
        self.inner.async_tasks(key)
    }

    fn save_async_tasks<'a>(
        &'a self,
        key: &'a str,
        tasks: &'a std::collections::BTreeMap<String, suada_core::AsyncTask>,
    ) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.save_async_tasks(key, tasks)
    }

    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<(), SessionError>> {
        self.inner.delete(key)
    }
}

struct LoggedProvider {
    inner: ScriptedProvider,
    log: Log,
}

impl LlmProvider for LoggedProvider {
    fn stream<'a>(
        &'a self,
        req: &'a GenerateRequest<'a>,
    ) -> BoxStream<'a, Result<Delta, LlmError>> {
        self.log
            .lock()
            .unwrap()
            .push(Step::Sent(req.messages.to_vec()));
        self.inner.stream(req)
    }
}

/// The conversation of a request: what must be reconstructable from the
/// stored history. System messages are the declared framing surface
/// (hints, summary), and the dynamic context is a declared injection.
fn conversation(messages: &[Message]) -> Vec<Message> {
    messages
        .iter()
        .filter(|m| m.role != Role::System && !m.content.starts_with(text::DYNAMIC_CONTEXT_PREFIX))
        .cloned()
        .collect()
}

/// Request invariant, property 2: re-deriving the history a request was
/// built from reproduces its conversation, byte for byte, across window
/// cuts, trimming, a compaction, the dynamic context and tool rounds.
#[tokio::test]
async fn every_request_is_the_derivation_of_the_history_it_was_built_from() {
    let log = Log::default();
    let dump = "日".repeat(4100);
    let mut turns = Vec::new();
    for i in 0..4 {
        turns.push(Turn::tool_calls([ToolCall::new(
            format!("c{i}"),
            "dump",
            "{}",
        )]));
        turns.push(Turn::text(format!("answer {i}")));
    }
    let llm = Arc::new(LoggedProvider {
        inner: ScriptedProvider::new(turns),
        log: Arc::clone(&log),
    });
    let summarizer = Arc::new(ScriptedProvider::new([]).with_default(Turn::text("summary")));
    let sessions = Arc::new(LoggedSessions {
        inner: InMemorySessions::new(),
        log: Arc::clone(&log),
    });
    sessions
        .inner
        .save_history("s", &[Message::system("sys")])
        .await
        .unwrap();
    let mut tools = Registry::builder();
    tools
        .register(FakeTool::new("dump").with_result(dump))
        .unwrap();
    let policy = Policy {
        window: window(6),
        token_budget: NonZeroU64::new(20_000),
        one_turn: false,
        settled: None,
    };
    let agent = Agent::builder(llm, sessions)
        .tools(tools.build().unwrap())
        .history_window(policy.window.unwrap())
        .max_token_budget(policy.token_budget.unwrap())
        .compactor(Compactor::new(summarizer))
        .dynamic_context(|_: &str| Some("today".to_owned()))
        .build();
    let mut events = Vec::new();
    for i in 0..4 {
        let run = agent.run("s", Message::user(format!("q{i}")));
        events.extend(run.collect::<Vec<_>>().await);
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Compacted(_)))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e.kind, EventKind::ContextTrace(_)))
    );

    let mut saved: Option<Vec<Message>> = None;
    let mut checked = 0;
    for step in log.lock().unwrap().iter() {
        match step {
            Step::Saved(history) => saved = Some(history.clone()),
            Step::Sent(request) => {
                let mut history = saved.clone().expect("a save precedes every request");
                // Derived, then closed as every request is: the default
                // prompt cache marks the system prompt and the last stored
                // message.
                let derived = {
                    let (mut request, _) = Request::derive(&mut history, policy, 0);
                    request.stamp_cache();
                    request.stamp_tail();
                    request.to_vec()
                };
                assert_eq!(
                    conversation(request),
                    conversation(&derived),
                    "request {checked}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 8);
}

#[test]
fn images_and_text_parts_count_toward_the_estimate() {
    let mut shot = Message::user("look");
    shot.parts = vec![
        ContentPart::Text {
            text: "x".repeat(40),
        },
        ContentPart::Image(ImagePart::new(
            "image/png",
            ImageSource::Url("https://example.com/a.png".into()),
        )),
    ];
    // "look" is 1, the text part 10, the image IMAGE_TOKENS.
    assert_eq!(estimate_tokens(&[shot]), 1 + 10 + IMAGE_TOKENS);
}

#[test]
fn tool_definitions_are_counted_four_bytes_a_token() {
    let spec = ToolSpec::new(
        "t",
        "d".repeat(39),
        RawValue::from_string("{}".into()).unwrap(),
    );
    // 1 + 39 + 2 bytes.
    assert_eq!(tool_tokens(&[spec]), 10);
}
