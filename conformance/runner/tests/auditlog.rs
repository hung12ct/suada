//! Phase 10 gate: audit events are laid out as Go's `auditlog` lays them
//! out, so one query reads both; fingerprints agree, and records Go signed
//! verify here. Documented differences: events are named `suada.audit.…`
//! for `gopheragent.audit.…`, and Rust records say more (which call a
//! policy ruled on, the kind of a failure).

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{Value, json};
use suada_auditlog::{
    Action, Actor, Approval, ApprovalDecision, AuditLog, Change, ConfigurationChange, Custom,
    DataAccess, DataModification, Event, Operation, Outcome, PolicyDecision, Record, Ruling,
    SecurityViolation, SigningKey, Sink, SinkError, ToolInvocation, verify,
};
use suada_conformance::{fixtures_root, load_dir};
use suada_core::BoxFuture;

#[derive(Debug, Deserialize)]
struct Payload {
    lines: Vec<Line>,
    key: String,
    hashes: BTreeMap<String, String>,
    records: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct Line {
    event_name: String,
    event: Value,
}

fn payload() -> Payload {
    let fixture = load_dir(&fixtures_root().join("auditlog")).unwrap();
    serde_json::from_value(fixture[0].payload.clone()).unwrap()
}

/// The harness's events, in its order.
fn events() -> Vec<Event> {
    let changes = || {
        let change = |name: &str, old: Option<&str>, new: Option<&str>| Change {
            name: name.into(),
            old_value: old.map(Into::into),
            new_value: new.map(Into::into),
        };
        vec![
            change("status", Some("open"), Some("paid")),
            change("note", None, None),
        ]
    };
    let mut call = ToolInvocation::new("refund", Outcome::Failure);
    call.call_id = Some("c1".into());
    call.error = Some("no funds".into());
    call.duration = Some(Duration::from_micros(1500));
    call.args_hmac = Some("hmac-sha256:00".into());
    call.args = Some(r#"{"n":1}"#.into());
    call.result = Some("partial".into());
    let mut approval = ApprovalDecision::new("refund", Approval::TimedOut);
    approval.call_id = Some("c1".into());
    let mut policy = PolicyDecision::new("refund", Ruling::Confirm);
    policy.policy = Some("finance".into());
    let mut violation = SecurityViolation::new("hook_rejected");
    violation.detail = Some("injection".into());
    let mut read = DataAccess::new("invoice", "inv-1");
    read.fields = vec!["total".into()];
    read.channel = Some("api".into());
    let mut written =
        DataModification::new("invoice", "inv-1", Operation::Update, Outcome::Success);
    written.changes = changes();
    let config = ConfigurationChange::new("flag", "beta", changes(), Outcome::Failure);
    let mut custom = Custom::new("invoice.sent");
    custom.payload.insert("to".into(), "bob".into());
    custom.payload.insert("n".into(), 2.into());

    let actions: [Action; 9] = [
        call.into(),
        ToolInvocation::new("refund", Outcome::Started).into(),
        approval.into(),
        policy.into(),
        violation.into(),
        read.into(),
        written.into(),
        config.into(),
        custom.into(),
    ];
    let at = UNIX_EPOCH + Duration::from_millis(1_772_600_767_890);
    let mut actor = Actor::tenant("acme").with_actor("alice");
    actor.impersonator_id = Some("support".into());
    actor.source_ips = vec!["10.0.0.1".into()];
    actor.app_id = Some("bot".into());
    let full = |action| {
        Event::new(actor.clone(), action)
            .with_time(at)
            .with_session("s-1")
            .with_context("ticket", "OPS-7")
    };
    let mut events: Vec<Event> = actions.into_iter().map(full).collect();
    events[1].actor = Actor::tenant("acme");
    events[1].session_id = None;
    events[1].context.clear();
    events
}

#[derive(Clone, Default)]
struct Kept(Arc<Mutex<Vec<Record>>>);

impl Sink for Kept {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        self.0.lock().unwrap().extend_from_slice(records);
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn events_are_laid_out_as_go_lays_them_out() {
    let want = payload().lines;
    let kept = Kept::default();
    let log = AuditLog::builder(kept.clone()).build().unwrap();
    for event in events() {
        log.record(&event).await.unwrap();
    }
    let got = kept.0.lock().unwrap().clone();
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(&want) {
        assert_eq!(
            got.event_name,
            want.event_name.replace("gopheragent.", "suada.")
        );
        let body: Value = serde_json::from_str(&got.body).unwrap();
        assert_eq!(body, want.event, "{}", want.event_name);
    }
}

#[test]
fn fingerprints_and_signatures_agree() {
    let payload = payload();
    let key = SigningKey::new(payload.key).unwrap();
    for (value, hash) in &payload.hashes {
        assert_eq!(key.fingerprint(value), *hash);
    }
    let records: Vec<Record> = payload
        .records
        .into_iter()
        .map(|mut go| {
            // Neither is signed, nor in Go's view of a record.
            go["tenant_id"] = json!("acme");
            go["time"] = json!("2026-03-04T05:06:07Z");
            serde_json::from_value(go).unwrap()
        })
        .collect();
    let report = verify(&key, records.clone());
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.streams.len(), 1);
    let mut forged = records;
    forged[1].body.push(' ');
    assert_eq!(verify(&key, forged).bad_signatures.len(), 1);
}
