//! An [`Audit`] on real agent runs.

#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::FutureExt as _;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_agent::{
    Agent, AgentBuilder, ApprovalRequest, Decision, HookError, PermissionRules, RunStart, SubAgent,
};
use suada_auditlog::{Actor, Audit, AuditLog, Detail, Record, SigningKey};
use suada_core::{BoxFuture, Message, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::middleware::Middleware;
use suada_tools::{Registry, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput};
use support::{Kept, Next};

fn key() -> SigningKey {
    SigningKey::new([7; 32]).unwrap()
}

fn log(kept: &Kept) -> AuditLog {
    AuditLog::builder(kept.clone())
        .signing_key(key())
        .build()
        .unwrap()
}

/// Sessions are `tenant/user`.
fn actors(session: &str) -> Actor {
    let (tenant, user) = session.split_once('/').unwrap_or((session, "?"));
    Actor::tenant(tenant).with_actor(user)
}

fn agent(calls: Vec<ToolCall>, tools: Registry) -> AgentBuilder {
    let llm = ScriptedProvider::new([Turn::tool_calls(calls), Turn::text("ok")]);
    Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new())).tools(tools)
}

fn tools(all: impl IntoIterator<Item = FakeTool>) -> Registry {
    let mut tools = Registry::builder();
    for tool in all {
        tools.register(tool).unwrap();
    }
    tools.build().unwrap()
}

/// The events of `kind`, without what differs from run to run.
fn of_kind(kept: &Kept, kind: &str) -> Vec<Value> {
    let records = kept.records();
    let parse = |r: &Record| serde_json::from_str::<Value>(&r.body).unwrap();
    let mut bodies: Vec<Value> = records.iter().map(parse).collect();
    bodies.retain(|b| b["kind"] == kind);
    for body in &mut bodies {
        let body = body.as_object_mut().unwrap();
        assert!(body.remove("time").is_some());
        for noise in ["kind", "schema_version", "duration_ns", "args_hmac"] {
            body.remove(noise);
        }
        if kind == "ToolInvocation" {
            assert!(body.remove("correlation_id").is_some());
        }
    }
    bodies
}

#[tokio::test]
async fn a_run_leaves_who_did_what_and_who_allowed_it() {
    let kept = Kept::new();
    let log = log(&kept);
    let calls = vec![
        ToolCall::new("c1", "read", r#"{"q":"alice's salary"}"#),
        ToolCall::new("c2", "drop", "{}"),
        ToolCall::new("c3", "send", "{}"),
        ToolCall::new("c4", "flaky", "{}"),
    ];
    let flaky = FakeTool::new("flaky").with_error(|| ToolError::transient("token abc123 expired"));
    let tools = tools([
        FakeTool::new("read"),
        FakeTool::new("drop"),
        FakeTool::new("send"),
        flaky,
    ]);
    let rules = PermissionRules::new()
        .deny(["drop"])
        .unwrap()
        .confirm(["send"])
        .unwrap();
    let audit = Audit::builder(log.clone(), actors).build();
    let agent = audit
        .instrument(agent(calls, tools))
        .permissions(rules)
        .approver(|_: ApprovalRequest| async { Decision::Approve })
        .build();
    agent
        .answer("acme/alice", Message::user("go"))
        .await
        .unwrap();
    log.close().await.unwrap();

    let who = |extra: Value| {
        let mut out = json!({
            "tenant_id": "acme", "actor_id": "alice", "session_id": "acme/alice",
        });
        let extra = extra.as_object().unwrap().clone();
        out.as_object_mut().unwrap().extend(extra);
        out
    };
    assert_eq!(
        of_kind(&kept, "PolicyDecision"),
        [
            who(json!({"tool": "drop", "call_id": "c2", "decision": "deny"})),
            who(json!({"tool": "send", "call_id": "c3", "decision": "confirm"})),
        ]
    );
    assert_eq!(
        of_kind(&kept, "ApprovalDecision"),
        [who(
            json!({"tool": "send", "call_id": "c3", "decision": "approved"})
        )]
    );
    let mut ran = of_kind(&kept, "ToolInvocation");
    ran.sort_by_key(|e| e["tool"].to_string());
    assert_eq!(
        ran,
        [
            // Neither what was asked nor what the error quotes.
            who(
                json!({"tool": "flaky", "call_id": "c4", "outcome": "failure", "error_kind": "transient"})
            ),
            who(json!({"tool": "read", "call_id": "c1", "outcome": "success"})),
            who(json!({"tool": "send", "call_id": "c3", "outcome": "success"})),
        ]
    );
    let all = format!("{:?}", kept.records());
    assert!(!all.contains("salary") && !all.contains("abc123"));
    let known = key().fingerprint(r#"{"q":"alice's salary"}"#);
    assert!(all.contains(&known), "found again by its fingerprint");
}

#[tokio::test]
async fn detail_is_chosen_per_tool() {
    let kept = Kept::new();
    let log = log(&kept);
    let calls = ["full", "request", "none"]
        .map(|tool| ToolCall::new(tool, tool, format!(r#"{{"x":"{}"}}"#, "y".repeat(5000))));
    let tools = tools(["full", "request", "none"].map(|t| FakeTool::new(t).with_result("r")));
    let audit = Audit::builder(log.clone(), Actor::tenant("t"))
        .detail_of(|tool| match tool.name.as_str() {
            "full" => Some(Detail::Full),
            "request" => Some(Detail::Request),
            _ => None,
        })
        .build();
    let agent = audit.instrument(agent(calls.to_vec(), tools)).build();
    agent.answer("s", Message::user("go")).await.unwrap();
    log.close().await.unwrap();
    let mut ran = of_kind(&kept, "ToolInvocation");
    ran.sort_by_key(|e| e["tool"].to_string());
    assert_eq!(ran.len(), 2);
    assert_eq!(ran[0]["result"], "r");
    assert_eq!(ran[1]["result"], Value::Null);
    // Cut to the limit, not lost to it.
    let args = ran[1]["args"].as_str().unwrap();
    assert!(args.len() <= 4096 && args.contains("truncated"), "{args}");
}

#[tokio::test]
async fn fail_closed_runs_nothing_it_could_not_record() {
    let ran = Arc::new(AtomicUsize::new(0));
    let run = async |kept: &Kept| {
        let log = log(kept);
        let counter = Arc::clone(&ran);
        let pay = FakeTool::new("pay").with_error(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            ToolError::user("no funds")
        });
        let audit = Audit::builder(log.clone(), Actor::tenant("t"))
            .fail_closed(true)
            .build();
        let calls = vec![ToolCall::new("c", "pay", "{}")];
        let agent = audit.instrument(agent(calls, tools([pay]))).build();
        agent.answer("s", Message::user("go")).await.unwrap();
        let _ = log.close().await;
    };
    let kept = Kept::failing(&[Next::Fail]);
    run(&kept).await;
    assert_eq!(ran.load(Ordering::SeqCst), 0);
    // A sink may store what it seemed to fail: the end is told all the same.
    let refused = of_kind(&kept, "ToolInvocation");
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0]["outcome"], "cancelled");

    let kept = Kept::new();
    run(&kept).await;
    assert_eq!(ran.load(Ordering::SeqCst), 1);
    let outcomes: Vec<_> = of_kind(&kept, "ToolInvocation")
        .iter()
        .map(|e| e["outcome"].clone())
        .collect();
    assert_eq!(outcomes, ["started", "failure"]);
}

#[tokio::test(start_paused = true)]
async fn a_cancelled_run_leaves_its_open_calls_and_prompts() {
    let kept = Kept::new();
    let log = log(&kept);
    let calls = vec![
        ToolCall::new("c1", "slow", "{}"),
        ToolCall::new("c2", "send", "{}"),
    ];
    let mut set = Registry::builder();
    set.register(support_slow()).unwrap();
    set.register(FakeTool::new("send")).unwrap();
    let audit = Audit::builder(log.clone(), Actor::tenant("t")).build();
    let agent = audit
        .instrument(agent(calls, set.build().unwrap()))
        .permissions(PermissionRules::new().confirm(["send"]).unwrap())
        .approver(|_: ApprovalRequest| std::future::pending::<Decision>())
        .build();
    let run = agent.answer("s", Message::user("go"));
    assert!(
        tokio::time::timeout(Duration::from_secs(3), run)
            .await
            .is_err()
    );
    log.close().await.unwrap();
    let ran = of_kind(&kept, "ToolInvocation");
    assert_eq!((ran.len(), &ran[0]["outcome"]), (1, &json!("cancelled")));
    let ruled = of_kind(&kept, "ApprovalDecision");
    assert_eq!(
        (ruled.len(), &ruled[0]["decision"]),
        (1, &json!("cancelled"))
    );
}

/// A tool that takes an hour.
fn support_slow() -> impl suada_tools::Tool + 'static {
    #[derive(serde::Deserialize)]
    struct Nothing {}
    impl schemars::JsonSchema for Nothing {
        fn schema_name() -> std::borrow::Cow<'static, str> {
            "Nothing".into()
        }
        fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
            schemars::json_schema!({"type": "object"})
        }
    }
    suada_tools::FnTool::new("slow", "slow", |_: Nothing, _| async {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        Ok::<_, ToolError>(suada_tools::ToolOutput::text("late"))
    })
    .unwrap()
}

#[tokio::test]
async fn a_worker_is_audited_as_the_user_it_works_for_and_once() {
    let kept = Kept::new();
    let log = log(&kept);
    let audit = Audit::builder(log.clone(), actors).build();
    let send = vec![ToolCall::new("w1", "send", "{}")];
    let worker = audit
        .instrument(agent(send, tools([FakeTool::new("send")])))
        .permissions(PermissionRules::new().confirm(["send"]).unwrap())
        .build();
    let mut own = Registry::builder();
    own.register(SubAgent::new("mailer", "sends mail", worker).unwrap())
        .unwrap();
    let ask = vec![ToolCall::new("m", "mailer", r#"{"task_description":"x"}"#)];
    let caller = audit
        .instrument(agent(ask, own.build().unwrap()))
        .approver(|_: ApprovalRequest| async { Decision::Deny })
        .build();
    caller
        .answer("acme/alice", Message::user("go"))
        .await
        .unwrap();
    log.close().await.unwrap();
    let ruled = of_kind(&kept, "ApprovalDecision");
    assert_eq!(ruled.len(), 1, "one prompt, one record");
    assert_eq!(ruled[0]["actor_id"], "alice");
    assert_eq!(ruled[0]["context"]["agent"], "mailer");
    let ran = of_kind(&kept, "ToolInvocation");
    assert_eq!(ran.len(), 1, "the denied call did not run: {ran:?}");
    assert_eq!(ran[0]["tool"], "mailer");
}

#[tokio::test]
async fn an_answered_call_is_on_record_as_answered_and_not_run() {
    let kept = Kept::new();
    let log = log(&kept);
    let ask = vec![ToolCall::new("q1", "ask_user", "{}")];
    let agent = Audit::builder(log.clone(), actors)
        .build()
        .instrument(agent(ask, tools([FakeTool::new("ask_user")])))
        .permissions(PermissionRules::new().confirm(["ask_user"]).unwrap())
        .approver(|_: ApprovalRequest| async { Decision::Answer("blue".into()) })
        .build();
    agent
        .answer("acme/alice", Message::user("go"))
        .await
        .unwrap();
    log.close().await.unwrap();
    let ruled = of_kind(&kept, "ApprovalDecision");
    assert_eq!(ruled.len(), 1);
    assert_eq!(ruled[0]["decision"], "answered");
    assert_eq!(of_kind(&kept, "ToolInvocation").len(), 0);
}

#[tokio::test]
async fn a_rejected_run_is_a_security_violation() {
    let kept = Kept::new();
    let log = log(&kept);
    let agent = Audit::builder(log.clone(), actors)
        .build()
        .instrument(agent(vec![], tools([])))
        .before_run(|_: RunStart<'_>| async { Err(HookError::msg("prompt injection")) })
        .build();
    agent
        .answer("acme/eve", Message::user("go"))
        .await
        .unwrap_err();
    log.close().await.unwrap();
    let got = of_kind(&kept, "SecurityViolation");
    assert_eq!(got[0]["category"], "hook_rejected");
    assert_eq!(got[0]["detail"], "prompt injection");
    assert_eq!(got[0]["actor_id"], "eve");
}

/// A layer that calls each tool twice.
struct Twice;

struct CalledTwice(Arc<dyn Tool>);

impl Middleware for Twice {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        Arc::new(CalledTwice(next))
    }
}

impl Tool for CalledTwice {
    fn descriptor(&self) -> &ToolDescriptor {
        self.0.descriptor()
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let _ = self.0.call(args, cx).await;
            self.0.call(args, cx).await
        })
    }
}

#[tokio::test]
async fn whatever_wraps_the_tools_each_call_is_recorded_once() {
    let kept = Kept::new();
    let log = log(&kept);
    let audit = Audit::builder(log.clone(), Actor::tenant("t")).build();
    let calls = vec![ToolCall::new("c", "read", "{}")];
    let once = audit.instrument(agent(calls, tools([FakeTool::new("read")])));
    let agent = audit.clone().instrument(once).tool_layer(Twice).build();
    agent.answer("s", Message::user("go")).await.unwrap();
    log.close().await.unwrap();
    assert_eq!(of_kind(&kept, "ToolInvocation").len(), 1);
}

#[tokio::test]
async fn a_panic_is_a_failure_and_a_missing_approver_a_ruling() {
    let kept = Kept::new();
    let log = log(&kept);
    let calls = vec![
        ToolCall::new("c1", "bad", "{}"),
        ToolCall::new("c2", "send", "{}"),
    ];
    let bad = FakeTool::new("bad").with_error(|| unreachable!("a bug"));
    let agent = Audit::builder(log.clone(), Actor::tenant("t"))
        .build()
        .instrument(agent(calls, tools([bad, FakeTool::new("send")])))
        .name("support")
        .permissions(PermissionRules::new().confirm(["send"]).unwrap())
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    log.close().await.unwrap();
    let ran = of_kind(&kept, "ToolInvocation");
    assert_eq!(ran.len(), 1);
    assert_eq!(ran[0]["outcome"], "failure");
    assert_eq!(ran[0]["error_kind"], "panic");
    assert_eq!(ran[0]["context"]["agent"], "support");
    let ruled = of_kind(&kept, "ApprovalDecision");
    assert_eq!(ruled[0]["decision"], "no_approver");
}

#[tokio::test]
async fn a_scope_names_who_acts() {
    let kept = Kept::new();
    let log = log(&kept);
    let agent = Audit::builder(log.clone(), actors)
        .build()
        .instrument(agent(
            vec![ToolCall::new("c", "read", "{}")],
            tools([FakeTool::new("read")]),
        ))
        .build();
    let manager = Actor::tenant("acme").with_actor("bob");
    manager
        .scope(agent.answer("acme/alice", Message::user("go")))
        .await
        .unwrap();
    log.close().await.unwrap();
    let ran = of_kind(&kept, "ToolInvocation");
    assert_eq!(ran[0]["actor_id"], "bob");
    assert_eq!(ran[0]["session_id"], "acme/alice");
}

#[tokio::test(start_paused = true)]
async fn a_call_cut_off_while_announced_is_not_left_started() {
    let kept = Kept::new();
    let log = log(&kept);
    let agent = Audit::builder(log.clone(), Actor::tenant("t"))
        .fail_closed(true)
        .build()
        .instrument(agent(
            vec![ToolCall::new("c", "pay", "{}")],
            tools([FakeTool::new("pay")]),
        ))
        .build();
    // The sink stores nothing until the run has given up.
    let permits = kept.gate.available_permits();
    kept.gate.forget_permits(permits);
    let run = agent.answer("s", Message::user("go"));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), run)
            .await
            .is_err()
    );
    kept.gate.add_permits(100);
    log.close().await.unwrap();
    let ran = of_kind(&kept, "ToolInvocation");
    let outcomes: Vec<_> = ran.iter().map(|e| e["outcome"].clone()).collect();
    assert_eq!(outcomes, ["started", "cancelled"]);
}

#[tokio::test]
async fn a_call_has_one_fingerprint_however_the_model_spaced_it() {
    for (arguments, given) in [("", "{}"), (" {\"a\":1} ", "{\"a\":1}")] {
        let kept = Kept::new();
        let log = log(&kept);
        let agent = Audit::builder(log.clone(), Actor::tenant("t"))
            .record_allowed(true)
            .build()
            .instrument(agent(
                vec![ToolCall::new("c", "read", arguments)],
                tools([FakeTool::new("read")]),
            ))
            .permissions(PermissionRules::new().allow(["read"]).unwrap())
            .build();
        agent.answer("s", Message::user("go")).await.unwrap();
        log.close().await.unwrap();
        let records = kept.records();
        assert_eq!(records.len(), 2);
        for record in records {
            assert!(record.body.contains(&key().fingerprint(given)));
        }
    }
}

#[tokio::test]
async fn a_lookup_that_panics_in_a_drop_does_not_abort() {
    let kept = Kept::new();
    let log = log(&kept);
    // The approver panics, and while the run unwinds so does the lookup.
    let lost = |_: &str| -> Actor { unreachable!("no such session") };
    let agent = Audit::builder(log.clone(), lost)
        .build()
        .instrument(agent(
            vec![ToolCall::new("c", "send", "{}")],
            tools([FakeTool::new("send").with_descriptor(|d| d.with_confirmation(true))]),
        ))
        .approver(|_: ApprovalRequest| async { unreachable!("a bug") })
        .build();
    let run = tokio::spawn(async move { agent.answer("s", Message::user("go")).await });
    assert!(run.await.unwrap_err().is_panic());
}

/// Never answers.
struct Hangs(ToolDescriptor);

impl Tool for Hangs {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.0
    }

    fn call<'a>(
        &'a self,
        _: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(std::future::pending())
    }
}

#[tokio::test]
async fn a_lookup_that_panics_while_a_call_unwinds_does_not_abort() {
    let kept = Kept::new();
    let lost = |_: &str| -> Actor {
        assert!(!std::thread::panicking(), "no such session");
        Actor::tenant("t")
    };
    let audit = Audit::builder(log(&kept), lost).build();
    let tool = FakeTool::new("read");
    let tool = audit.wrap(Arc::new(Hangs(tool.descriptor().clone())));
    let run = tokio::spawn(async move {
        let args = RawValue::from_string("{}".into()).unwrap();
        let cx = ToolCx::new("c");
        let mut call = tool.call(&args, &cx);
        assert!((&mut call).now_or_never().is_none());
        unreachable!("the run fails with the call open")
    });
    let run: Result<(), _> = run.await;
    assert!(run.unwrap_err().is_panic());
}
