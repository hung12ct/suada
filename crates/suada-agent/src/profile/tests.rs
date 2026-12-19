use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use futures_util::stream;
use suada_core::{Delta, IncompleteKind, LlmError, Message};
use suada_llm::fake::{ScriptedProvider, Turn};

use super::{ProfileSummarizer, request_text};

fn summarizer(turns: impl IntoIterator<Item = Turn>) -> ProfileSummarizer {
    ProfileSummarizer::new(Arc::new(ScriptedProvider::new(turns).strict()))
}

#[test]
fn a_summary_is_due_at_twenty_then_every_ten() {
    let s = summarizer([]);
    assert_eq!(s.pending(19, 0), None);
    assert_eq!(s.pending(20, 0), Some(0..20));
    assert_eq!(s.pending(29, 20), None);
    assert_eq!(s.pending(30, 20), Some(20..30));
}

/// As Go: a regenerate cut below what was read waits for ten new
/// messages past it (30 read, cut to 28: due again at 40).
#[test]
fn a_history_cut_below_what_was_read_waits_to_grow_past_it() {
    let s = summarizer([]);
    assert_eq!(s.pending(28, 30), None);
    assert_eq!(s.pending(39, 30), None);
    assert_eq!(s.pending(40, 30), Some(30..40));
}

/// Departure from Go, which reads every message since the last summary:
/// a long session met for the first time is one short call.
#[test]
fn a_summary_reads_the_newest_hundred_messages_at_most() {
    let s = summarizer([]);
    assert_eq!(s.pending(1000, 0), Some(900..1000));
    let five = NonZeroUsize::new(5).unwrap();
    assert_eq!(s.with_max_messages(five).pending(40, 20), Some(35..40));
}

#[test]
fn long_messages_are_cut_on_a_character_boundary() {
    let long = "é".repeat(301);
    let text = request_text(&[Message::user(long)], None).unwrap();
    let want = format!("NEW MESSAGES TO ANALYZE:\n[USER]: {}...\n", "é".repeat(300));
    assert_eq!(text, want);
}

#[tokio::test]
async fn only_system_messages_make_no_call() {
    let s = summarizer([]);
    let read = s.summarize(&[Message::system("p")], Some("kept")).await;
    assert_eq!(read.unwrap(), None);
}

#[tokio::test]
async fn a_reply_cut_by_the_cap_is_kept_and_an_empty_one_is_none() {
    let cut = Turn::func(|_| {
        Box::pin(stream::iter([
            Ok(Delta::Text(" Prefers terse".into())),
            Err(LlmError::Incomplete {
                provider: "fake".into(),
                reason: "max_tokens".into(),
                kind: IncompleteKind::Truncated,
                max_tokens: Some(200),
                partial_tool_call: false,
            }),
        ]))
    });
    let s = summarizer([cut, Turn::text("  ")]);
    let msgs = [Message::user("hi")];
    assert_eq!(
        s.summarize(&msgs, None).await.unwrap().as_deref(),
        Some("Prefers terse")
    );
    assert_eq!(s.summarize(&msgs, Some("old")).await.unwrap(), None);
}

#[tokio::test]
async fn the_request_carries_the_prompt_the_messages_and_the_cap() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let turn = Turn::func(move |req| {
        let contents: Vec<String> = req.messages.iter().map(|m| m.content.clone()).collect();
        log.lock().unwrap().push((contents, req.max_tokens));
        Box::pin(stream::iter([Ok(Delta::Text("new".into()))]))
    });
    let s = summarizer([turn]).with_prompt("custom");
    let got = s.summarize(&[Message::user("hi")], Some("old")).await;
    assert_eq!(got.unwrap().as_deref(), Some("new"));
    let seen = seen.lock().unwrap();
    let (contents, cap) = &seen[0];
    assert_eq!(contents[0], "custom");
    assert_eq!(
        contents[1],
        "EXISTING PROFILE:\nold\n\nNEW MESSAGES TO ANALYZE:\n[USER]: hi\n"
    );
    assert_eq!(cap.map(std::num::NonZero::get), Some(200));
}
