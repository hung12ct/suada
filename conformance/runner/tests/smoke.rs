//! Phase 0 smoke test: the Go harness output is present, well-formed, and
//! produced by a single pinned reference version.

use bonagent_conformance::{fixtures_root, load_dir};

#[test]
fn smoke_fixtures_load() {
    let fixtures = load_dir(&fixtures_root().join("smoke")).unwrap();
    assert!(
        !fixtures.is_empty(),
        "no smoke fixtures; run the Go harness"
    );

    let reference = &fixtures[0].reference;
    assert!(
        reference.starts_with("gopheragent@v"),
        "bad reference {reference:?}"
    );
    for f in &fixtures {
        assert_eq!(
            &f.reference, reference,
            "{}: mixed reference versions",
            f.name
        );
    }
}

#[test]
fn history_session_payload_round_trips() {
    let fixtures = load_dir(&fixtures_root().join("smoke")).unwrap();
    let f = fixtures
        .iter()
        .find(|f| f.kind == "history.session")
        .expect("history.session fixture");
    // Untyped round trip until Phase 1 introduces the typed Message model.
    let text = serde_json::to_string(&f.payload).unwrap();
    let back: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(back, f.payload);
}
