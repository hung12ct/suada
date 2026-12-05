//! Phase 1 gate: the core types decode everything the Go reference encodes
//! and re-encode it to the same JSON, after `normalize`.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeSet;
use std::sync::Arc;

use bonagent_conformance::{Fixture, fixtures_root, load_dir, round_trip};
use bonagent_core::Session;
use bonagent_core::event::{Event, EventKind};

fn fixture(dir: &str, kind: &str) -> Fixture {
    load_dir(&fixtures_root().join(dir))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap_or_else(|| panic!("no {kind} fixture in {dir}; run the Go harness"))
}

#[test]
fn history_session_round_trips() {
    let f = fixture("smoke", "history.session");
    let (session, want, got) = round_trip::<Session>(&f.payload).unwrap();
    assert_eq!(got, want);
    assert_eq!(session.messages.len(), 6);
}

#[test]
fn core_messages_round_trip() {
    let f = fixture("core", "core.messages");
    let sessions = f.payload["sessions"].as_array().unwrap();
    assert_ne!(sessions.len(), 0);
    for s in sessions {
        let (_, want, got) = round_trip::<Session>(s).unwrap();
        assert_eq!(got, want, "session {}", s["key"]);
    }
}

#[test]
fn every_event_round_trips_as_a_known_kind() {
    let f = fixture("core", "core.events");
    for raw in f.payload["events"].as_array().unwrap() {
        let (ev, want, got) = round_trip::<Event>(raw).unwrap_or_else(|e| panic!("{e}: {raw}"));
        assert!(ev.kind.is_known(), "decoded as unknown: {raw}");
        assert_eq!(got, want);
    }
}

/// Fails when the Go reference gains an event type this crate lacks, or
/// when a Rust kind has no Go scenario.
#[test]
fn events_fixture_covers_every_kind() {
    let f = fixture("core", "core.events");
    let recorded: BTreeSet<&str> = f.payload["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .collect();
    let known: BTreeSet<&str> = EventKind::WIRE_TYPES.iter().copied().collect();
    assert_eq!(recorded, known);
}

#[test]
fn forwarding_matches_go() {
    let f = fixture("core", "core.events");
    for case in f.payload["forwarded"].as_array().unwrap() {
        let (input, _, _) = round_trip::<Event>(&case["input"]).unwrap();
        let source: Arc<str> = case["source"].as_str().unwrap().into();
        let parent: Arc<str> = case["parent"].as_str().unwrap().into();
        let got = serde_json::to_value(input.forwarded(&source, &parent)).unwrap();
        assert_eq!(got, case["output"]);
    }
}
