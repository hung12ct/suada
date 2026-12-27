//! Verdict hooks: each decision reported once, whoever made it and however
//! the run ends.

#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use suada_agent::{
    Agent, AgentBuilder, ApprovalRequest, Decision, HookError, Permission, PermissionRules,
    RunStart, SubAgent, Verdict, VerdictHook, VerdictKind,
};
use suada_core::{Message, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::Registry;
use suada_tools::fake::FakeTool;
use suada_tools::middleware::Timing;

type Log = Arc<Mutex<Vec<String>>>;

/// A hook that writes verdicts down, and what it wrote.
fn recorder() -> (Arc<dyn VerdictHook>, Log) {
    let log = Log::default();
    let sink = Arc::clone(&log);
    let hook = move |v: &Verdict<'_>| {
        let what = match v.kind {
            VerdictKind::Policy { call, permission } => {
                format!("{} {} policy {permission:?}", call.id, call.tool)
            }
            VerdictKind::Approval { call, outcome } => {
                format!("{} {} {outcome:?}", call.id, call.tool)
            }
            VerdictKind::PlanMode { call } => format!("{} {} plan mode", call.id, call.tool),
            VerdictKind::HookRejected { error } => format!("rejected: {error}"),
            _ => "?".to_owned(),
        };
        let agent = v.agent.unwrap_or("-");
        sink.lock()
            .unwrap()
            .push(format!("{}/{agent}: {what}", v.session_key));
    };
    (Arc::new(hook), log)
}

fn agent(turns: Vec<Turn>, tools: Registry) -> AgentBuilder {
    Agent::builder(
        Arc::new(ScriptedProvider::new(turns)),
        Arc::new(InMemorySessions::new()),
    )
    .tools(tools)
}

fn tools(names: &[&str]) -> Registry {
    let mut tools = Registry::builder();
    for name in names {
        tools
            .register(FakeTool::new(*name).with_descriptor(|d| d.with_read_only(true)))
            .unwrap();
    }
    tools.build().unwrap()
}

fn calls<const N: usize>(names: [&str; N]) -> Turn {
    let call = |(i, name): (usize, &str)| ToolCall::new(format!("c{i}"), name, "{}");
    Turn::tool_calls(names.into_iter().enumerate().map(call).collect::<Vec<_>>())
}

#[tokio::test]
async fn each_decision_is_reported_once() {
    let (hook, log) = recorder();
    let rules = PermissionRules::new()
        .deny(["drop"])
        .unwrap()
        .allow(["read"])
        .unwrap()
        .confirm(["send", "pay"])
        .unwrap();
    // `send` twice with the same arguments: folded, asked once. `read`
    // starts early, so the policy judges it more than once.
    let turns = vec![
        calls(["drop", "read", "send", "pay", "send", "free"]),
        Turn::text("ok"),
    ];
    let agent = agent(turns, tools(&["drop", "read", "send", "pay", "free"]))
        .permissions(rules)
        .approver(|r: ApprovalRequest| async move { Decision::from_approved(r.tool == "send") })
        .speculative_tools(true)
        .on_verdict(hook)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    let mut got = log.lock().unwrap().clone();
    got.sort_unstable();
    assert_eq!(
        got,
        [
            "s/-: c0 drop policy Deny",
            "s/-: c1 read policy Allow",
            "s/-: c2 send Approved",
            "s/-: c2 send policy Confirm",
            "s/-: c3 pay Denied",
            "s/-: c3 pay policy Confirm",
        ]
    );
}

#[tokio::test]
async fn a_call_started_early_is_reported_under_the_ruling_it_started_by() {
    let (hook, log) = recorder();
    // A quota: the first ruling allows, every later one denies.
    let asked = AtomicUsize::new(0);
    let quota = move |_: &str, _: &str| match asked.fetch_add(1, Ordering::SeqCst) {
        0 => Permission::Allow,
        _ => Permission::Deny,
    };
    let agent = agent(vec![calls(["read"]), Turn::text("ok")], tools(&["read"]))
        .permissions(quota)
        .speculative_tools(true)
        .on_verdict(hook)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(*log.lock().unwrap(), ["s/-: c0 read policy Allow"]);
}

#[tokio::test]
async fn refusals_without_a_question_are_reported() {
    let (hook, log) = recorder();
    let agent = agent(
        vec![
            calls(["send"]),
            Turn::text("ok"),
            calls(["send", "exit_plan_mode"]),
            Turn::text("ok"),
        ],
        tools(&["send"]),
    )
    .permissions(PermissionRules::new().confirm(["send"]).unwrap())
    .on_verdict(hook)
    .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    agent.set_plan_mode("s", true);
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(
        *log.lock().unwrap(),
        [
            "s/-: c0 send policy Confirm",
            "s/-: c0 send NoApprover",
            "s/-: c0 send plan mode",
            "s/-: c1 exit_plan_mode NoApprover",
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn an_unanswered_prompt_times_out_or_is_cancelled() {
    let build = |limit: Option<Duration>| {
        let (hook, log) = recorder();
        let mut builder = agent(vec![calls(["send"]), Turn::text("ok")], tools(&["send"]))
            .permissions(PermissionRules::new().confirm(["send"]).unwrap())
            .approver(|_: ApprovalRequest| std::future::pending::<Decision>())
            .on_verdict(hook);
        if let Some(limit) = limit {
            builder = builder.approval_timeout(limit);
        }
        (builder.build(), log)
    };
    let (agent, log) = build(Some(Duration::from_secs(1)));
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(log.lock().unwrap()[1..], ["s/-: c0 send TimedOut"]);

    let (agent, log) = build(None);
    let run = agent.answer("s", Message::user("go"));
    assert!(
        tokio::time::timeout(Duration::from_secs(9), run)
            .await
            .is_err()
    );
    assert_eq!(log.lock().unwrap()[1..], ["s/-: c0 send Cancelled"]);
}

#[tokio::test]
async fn decisions_handed_to_a_resume_are_reported() {
    let (hook, log) = recorder();
    let agent = agent(vec![calls(["send"]), Turn::text("ok")], tools(&["send"]))
        .permissions(PermissionRules::new().confirm(["send"]).unwrap())
        .defer_approvals(true)
        .on_verdict(hook)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap_err();
    log.lock().unwrap().clear();
    let waiting = agent.pending_approvals("s").await.unwrap().remove(0);
    let decisions = HashMap::from([(waiting.id, Decision::Approve)]);
    let mut run = agent.resume("s", decisions);
    while futures_util::StreamExt::next(&mut run).await.is_some() {}
    // The call by the model's ID, as in every other verdict on it.
    assert_eq!(
        *log.lock().unwrap(),
        ["s/-: c0 send policy Confirm", "s/-: c0 send Approved"]
    );
}

#[tokio::test]
async fn an_answer_is_reported_as_one() {
    let (hook, log) = recorder();
    let agent = agent(vec![calls(["send"]), Turn::text("ok")], tools(&["send"]))
        .permissions(PermissionRules::new().confirm(["send"]).unwrap())
        .approver(|_: ApprovalRequest| async { Decision::Answer("sent by hand".into()) })
        .on_verdict(hook)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(log.lock().unwrap()[1..], ["s/-: c0 send Answered"]);
}

#[tokio::test]
async fn a_workers_verdicts_reach_its_callers_hook_once() {
    let (hook, log) = recorder();
    let worker = agent(vec![calls(["send"]), Turn::text("done")], tools(&["send"]))
        .permissions(PermissionRules::new().confirm(["send"]).unwrap())
        // Shared by both agents.
        .on_verdict(Arc::clone(&hook))
        .build();
    let mut own = Registry::builder();
    own.register(SubAgent::new("mailer", "sends mail", worker).unwrap())
        .unwrap();
    let ask = Turn::tool_calls([ToolCall::new("m", "mailer", r#"{"task_description":"x"}"#)]);
    let caller = agent(vec![ask, Turn::text("ok")], own.build().unwrap())
        .approver(|_: ApprovalRequest| async { Decision::Approve })
        .on_verdict(hook)
        .build();
    caller.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(
        *log.lock().unwrap(),
        [
            "s/mailer: c0 send policy Confirm",
            "s/mailer: c0 send Approved"
        ]
    );
}

#[tokio::test]
async fn a_hooks_rejection_is_reported() {
    let (hook, log) = recorder();
    let agent = agent(vec![], tools(&[]))
        .before_run(|_: RunStart<'_>| async { Err(HookError::msg("not signed in")) })
        .on_verdict(hook)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap_err();
    assert_eq!(*log.lock().unwrap(), ["s/-: rejected: not signed in"]);
}

#[tokio::test]
async fn a_tool_layer_wraps_tools_set_after_it() {
    let seen = Log::default();
    let sink = Arc::clone(&seen);
    let layer = Timing::new(move |tool: &str, _, _: Option<&_>| {
        sink.lock().unwrap().push(tool.to_owned());
    });
    let agent = Agent::builder(
        Arc::new(ScriptedProvider::new([calls(["read"]), Turn::text("ok")])),
        Arc::new(InMemorySessions::new()),
    )
    .tool_layer(layer)
    .tools(tools(&["read"]))
    .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(*seen.lock().unwrap(), ["read"]);
}

#[tokio::test]
async fn a_hook_that_panics_hides_no_approval_from_the_next() {
    let (hook, log) = recorder();
    let broken = |v: &Verdict<'_>| {
        assert!(!matches!(v.kind, VerdictKind::Approval { .. }), "a bug");
    };
    let calls = vec![ToolCall::new("c1", "send", "{}")];
    let agent = agent(
        vec![Turn::tool_calls(calls), Turn::text("ok")],
        tools(&["send"]),
    )
    .permissions(PermissionRules::new().confirm(["send"]).unwrap())
    .approver(|_: ApprovalRequest| async { Decision::Approve })
    .on_verdict(Arc::new(broken))
    .on_verdict(hook)
    .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    let log = log.lock().unwrap();
    assert!(log.iter().any(|v| v.ends_with("Approved")), "{log:?}");
}
