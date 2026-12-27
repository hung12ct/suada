//! Approvals, permissions, resume, continue, regenerate, fork and plan mode
//! where they deliberately depart from Go, or where the Go fixtures cannot
//! show the behavior: a prompt does not hold up the wave, prompts are asked
//! one at a time in call order, an approved call waits for room under the
//! parallel cap, a timeout withdraws the approver, copies of a call a
//! confirm rule gates are asked once, the gate stops speculation, resume
//! decisions answer one turn, pending approvals see resolved references,
//! the loop check passes a deferred call, resume places results a host
//! delivered, regenerate is lazy, names the superseded answer of its own
//! turn and announces no new session, and a fork copies the session
//! before its last message without overwriting another.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt as _;
use serde_json::value::RawValue;
use suada_agent::{
    Agent, AgentError, ApprovalRequest, Decision, Permission, PermissionRules, PlanProposal,
};
use suada_core::event::{Event, EventKind};
use suada_core::{BoxFuture, Message, Role, SessionManager as _, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::fake::FakeTool;
use suada_tools::{Registry, Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput, ToolSchema};
use tokio::sync::Notify;

fn kinds(events: &[Event]) -> Vec<&str> {
    events.iter().map(Event::wire_type).collect()
}

fn sessions() -> Arc<InMemorySessions> {
    Arc::new(InMemorySessions::new().with_system_prompt("You are terse."))
}

fn gated(name: &str) -> Arc<FakeTool> {
    Arc::new(
        FakeTool::new(name)
            .with_descriptor(|d| d.with_confirmation(true))
            .with_script(|args| Ok(ToolOutput::text(format!("done {args}")))),
    )
}

fn registry(tools: &[Arc<FakeTool>]) -> Registry {
    let mut builder = Registry::builder();
    for tool in tools {
        builder.register(Arc::clone(tool)).unwrap();
    }
    builder.build().unwrap()
}

fn error_of(events: &[Event]) -> Option<&str> {
    events.iter().find_map(|e| match &e.kind {
        EventKind::Error(e) => Some(e.message.as_str()),
        _ => None,
    })
}

/// Results of the last tool turn, by call ID.
fn results(history: &[Message]) -> Vec<(String, String)> {
    history
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| (m.tool_call_id.clone().unwrap(), m.content.clone()))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn the_wave_runs_while_a_prompt_is_open() {
    // The approver answers only once the ungated call has run: a wave that
    // waited for the prompt before starting it would never finish.
    let ran = Arc::new(Notify::new());
    let signal = Arc::clone(&ran);
    let lookup = Arc::new(FakeTool::new("lookup").with_script(move |_| {
        signal.notify_one();
        Ok(ToolOutput::text("sunny"))
    }));
    let delete = gated("delete");
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "delete", r#"{"p":"a"}"#),
            ToolCall::new("c2", "lookup", "{}"),
        ]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[lookup, Arc::clone(&delete)]))
        .approver(move |_: ApprovalRequest| {
            let ran = Arc::clone(&ran);
            async move {
                ran.notified().await;
                Decision::Approve
            }
        })
        .build();
    let run = agent.answer("s", Message::user("go"));
    let answer = tokio::time::timeout(Duration::from_secs(5), run).await;
    assert_eq!(answer.unwrap().unwrap(), "Done.");
    assert_eq!(delete.calls(), 1);
}

/// How many of something are open at once, and the most there were.
#[derive(Default)]
struct Gauge {
    open: AtomicUsize,
    peak: AtomicUsize,
}

impl Gauge {
    fn enter(&self) {
        let now = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
    }

    fn leave(&self) {
        self.open.fetch_sub(1, Ordering::SeqCst);
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

#[tokio::test(start_paused = true)]
async fn prompts_are_asked_one_at_a_time_in_call_order() {
    // Go asks from a goroutine per call, in whatever order they lock.
    // Each answer takes a second: prompts opened together would overlap.
    let asked = Arc::new(Mutex::new(Vec::new()));
    let gauge = Arc::new(Gauge::default());
    let (log, open) = (Arc::clone(&asked), Arc::clone(&gauge));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "delete", r#"{"p":"a"}"#),
            ToolCall::new("c2", "delete", r#"{"p":"b"}"#),
            ToolCall::new("c3", "delete", r#"{"p":"c"}"#),
        ]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[gated("delete")]))
        .approver(move |r: ApprovalRequest| {
            log.lock().unwrap().push(r.id.clone());
            open.enter();
            let open = Arc::clone(&open);
            async move {
                tokio::time::sleep(Duration::from_secs(1)).await;
                open.leave();
                Decision::from_approved(r.id != "c2")
            }
        })
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    assert_eq!(*asked.lock().unwrap(), ["c1", "c2", "c3"]);
    assert_eq!(gauge.peak(), 1);
    let denied = events
        .iter()
        .filter(|e| e.wire_type() == "hitl_denied")
        .count();
    assert_eq!(denied, 1);
}

/// A tool that takes a second, counting the calls in flight.
struct Slow {
    descriptor: ToolDescriptor,
    gauge: Arc<Gauge>,
}

impl Slow {
    fn new(name: &str, gauge: &Arc<Gauge>, confirm: bool) -> Arc<Self> {
        let descriptor =
            ToolDescriptor::new(name, "slow tool", ToolSchema::object()).with_confirmation(confirm);
        Arc::new(Self {
            descriptor,
            gauge: Arc::clone(gauge),
        })
    }
}

impl Tool for Slow {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        _: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            self.gauge.enter();
            tokio::time::sleep(Duration::from_secs(1)).await;
            self.gauge.leave();
            Ok(ToolOutput::text(self.descriptor.name.clone()))
        })
    }
}

#[tokio::test(start_paused = true)]
async fn an_approved_call_waits_for_room_under_the_parallel_cap() {
    // The approval lands while `a` runs and `b` waits for the one slot;
    // the approved call must wait too (Go takes the slot before the gate).
    let gauge = Arc::new(Gauge::default());
    let mut tools = Registry::builder();
    tools.register(Slow::new("delete", &gauge, true)).unwrap();
    tools.register(Slow::new("a", &gauge, false)).unwrap();
    tools.register(Slow::new("b", &gauge, false)).unwrap();
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "delete", "{}"),
            ToolCall::new("c2", "a", "{}"),
            ToolCall::new("c3", "b", "{}"),
        ]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(tools.build().unwrap())
        .max_parallel_tool_calls(NonZeroUsize::new(1))
        .approver(|_: ApprovalRequest| async { Decision::Approve })
        .build();
    let answer = agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(answer, "Done.");
    assert_eq!(gauge.peak(), 1);
}

/// Sets its flag when dropped.
struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test(start_paused = true)]
async fn a_timed_out_prompt_is_withdrawn() {
    // Go's timeout only helps if the callback watches its context; here
    // the approver's future is dropped.
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&dropped);
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "delete", "{}")]),
        Turn::text("The window closed."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[gated("delete")]))
        .approver(move |_: ApprovalRequest| {
            let guard = DropFlag(Arc::clone(&flag));
            async move {
                let _guard = guard;
                std::future::pending::<Decision>().await
            }
        })
        .approval_timeout(Duration::from_secs(30))
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    assert!(kinds(&events).contains(&"hitl_timed_out"));
    assert!(dropped.load(Ordering::SeqCst));
}

#[tokio::test]
async fn copies_of_a_call_a_confirm_rule_gates_are_asked_once() {
    // Go folds copies only of tools that require confirmation.
    let asked = Arc::new(Mutex::new(0));
    let count = Arc::clone(&asked);
    let write = Arc::new(FakeTool::new("write").with_result("ok"));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "write", r#"{"path":"/etc/x"}"#),
            ToolCall::new("c2", "write", r#"{ "path" : "/etc/x" }"#),
        ]),
        Turn::text("Written."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[Arc::clone(&write)]))
        .permissions(
            PermissionRules::new()
                .confirm([r#"write(*"/etc/*"*)"#])
                .unwrap(),
        )
        .approver(move |_: ApprovalRequest| {
            *count.lock().unwrap() += 1;
            async { Decision::Approve }
        })
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(*asked.lock().unwrap(), 1);
    assert_eq!(write.calls(), 1);
}

#[tokio::test]
async fn the_gate_keeps_calls_from_starting_early() {
    // A read-only tool the policy denies must not run while the model
    // streams (as in Go, which checks the policy before speculating).
    let lookup = Arc::new(
        FakeTool::new("lookup")
            .with_descriptor(|d| d.with_read_only(true))
            .with_result("secret"),
    );
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "lookup", "{}")]),
        Turn::text("Refused."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[Arc::clone(&lookup)]))
        .speculative_tools(true)
        .permissions(|_: &str, _: &str| Permission::Deny)
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(lookup.calls(), 0);
}

#[tokio::test]
async fn identical_deferred_calls_wait_on_one_decision() {
    let delete = gated("delete");
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "delete", r#"{"p":"a","q":1}"#),
            ToolCall::new("c2", "delete", r#"{"q":1,"p":"a"}"#),
        ]),
        Turn::text("Deleted."),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[Arc::clone(&delete)]))
        .defer_approvals(true)
        .build();
    let err = agent.answer("s", Message::user("go")).await.unwrap_err();
    assert!(
        matches!(err, AgentError::ApprovalPending { calls: 1 }),
        "{err}"
    );
    let pending = agent.pending_approvals("s").await.unwrap();
    assert_eq!(
        pending.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(),
        ["c1"]
    );

    let decisions = HashMap::from([("c1".to_owned(), Decision::Approve)]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(error_of(&events), None);
    assert_eq!(delete.calls(), 1);
    let history = store.history("s").await.unwrap();
    let ids: Vec<_> = results(&history).into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, ["c1", "c2"]);
}

#[tokio::test]
async fn a_decision_for_a_call_that_needs_none_is_refused() {
    // c2 waits only because c1 does; it needs no approval of its own.
    let llm = Arc::new(ScriptedProvider::new([Turn::tool_calls([
        ToolCall::new("c1", "delete", "{}"),
        ToolCall::new("c2", "lookup", r#"{"q":"<output_of:c1>"}"#),
    ])]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[
            gated("delete"),
            Arc::new(FakeTool::new("lookup")),
        ]))
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let before = store.history("s").await.unwrap();
    let decisions = HashMap::from([("c2".to_owned(), Decision::Approve)]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(kinds(&events), ["error"]);
    assert_eq!(
        error_of(&events),
        Some(r#"agent: no pending tool call with this ID: "c2""#)
    );
    assert_eq!(store.history("s").await.unwrap(), before);
}

#[tokio::test]
async fn resume_places_results_a_host_delivered_out_of_order() {
    let store = sessions();
    let seed = vec![
        Message::system("You are terse."),
        Message::user("go"),
        Message::assistant_tool_calls(
            "",
            vec![
                ToolCall::new("c1", "lookup", "{}"),
                ToolCall::new("c2", "delete", "{}"),
                ToolCall::new("c3", "lookup", r#"{"n":3}"#),
            ],
        ),
        Message::tool_result("c3", "third"),
        Message::tool_result("c1", "first"),
    ];
    store.save_history("s", &seed).await.unwrap();
    // The tool turn is already stored; the model only answers.
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Done.")]));
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[
            gated("delete"),
            Arc::new(FakeTool::new("lookup")),
        ]))
        .defer_approvals(true)
        .build();
    let decisions = HashMap::from([("c2".to_owned(), Decision::Approve)]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(error_of(&events), None);
    let history = store.history("s").await.unwrap();
    let ids: Vec<_> = results(&history).into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, ["c1", "c2", "c3"]);
}

#[tokio::test]
async fn regenerate_changes_nothing_until_polled() {
    // Go truncates the history when Regenerate is called, before its
    // stream is read; a caller that drops the stream loses the answer.
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Hello.")]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone()).build();
    agent.answer("s", Message::user("hi")).await.unwrap();
    let before = store.history("s").await.unwrap();
    drop(agent.regenerate("s"));
    assert_eq!(store.history("s").await.unwrap(), before);
}

#[tokio::test]
async fn regenerate_names_the_answer_of_its_own_turn() {
    // The last turn failed before any answer; Go names the previous
    // turn's answer as the superseded one.
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Again.")]));
    let store = sessions();
    let seed = vec![
        Message::system("You are terse."),
        Message::user("first"),
        Message::assistant("One."),
        Message::user("second"),
    ];
    store.save_history("s", &seed).await.unwrap();
    let agent = Agent::builder(llm, store.clone()).build();
    let events: Vec<Event> = agent.regenerate("s").collect().await;
    let EventKind::Regenerated(event) = &events[0].kind else {
        panic!("{:?}", kinds(&events));
    };
    assert_eq!(event.previous_assistant_index, None);
    assert_eq!(event.truncated_at, 3);
    assert!(!kinds(&events).contains(&"session_created"));
    let history = store.history("s").await.unwrap();
    assert_eq!(history.len(), 5);
    assert_eq!(history[4].content, "Again.");
}

#[tokio::test]
async fn regenerating_a_first_turn_is_not_a_new_session() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("Hi."),
        Turn::text("Hello."),
    ]));
    let agent = Agent::builder(llm, sessions()).build();
    agent.answer("s", Message::user("hi")).await.unwrap();
    let events: Vec<Event> = agent.regenerate("s").collect().await;
    assert_eq!(kinds(&events), ["regenerated", "content", "done"]);
}

#[tokio::test]
async fn a_fork_copies_the_session_before_its_last_message() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::text("One."),
        Turn::text("Two."),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone()).build();
    let err = agent.fork_at_last_user("s").await.unwrap_err();
    assert!(matches!(err, AgentError::NothingToFork { .. }), "{err}");
    agent.answer("s", Message::user("first")).await.unwrap();
    agent.answer("s", Message::user("second")).await.unwrap();

    let fork = agent.fork_at_last_user("s").await.unwrap();
    assert!(
        fork.starts_with("s-fork-") && fork.len() == "s-fork-".len() + 8,
        "{fork}"
    );
    let copied = store.history(&fork).await.unwrap();
    let contents: Vec<_> = copied.iter().map(|m| m.content.as_str()).collect();
    assert_eq!(contents, ["You are terse.", "first", "One."]);
    assert_eq!(store.history("s").await.unwrap().len(), 5);
}

#[tokio::test]
async fn plan_mode_offers_exit_plan_mode_and_starts_nothing_early() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let lookup = Arc::new(
        FakeTool::new("lookup")
            .with_descriptor(|d| d.with_read_only(true))
            .with_result("sunny"),
    );
    let llm = Arc::new(ScriptedProvider::new([
        Turn::func(move |req| {
            let names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
            log.lock().unwrap().push(names);
            let call = ToolCall::new("c1", "lookup", "{}");
            Box::pin(futures_util::stream::iter([Ok(
                suada_core::Delta::ToolCall(call),
            )]))
        }),
        Turn::text("I need a plan first."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[Arc::clone(&lookup)]))
        .speculative_tools(true)
        .plan_approver(|_: PlanProposal| async { Decision::Approve })
        .build();
    agent.set_plan_mode("s", true);
    agent.answer("s", Message::user("weather?")).await.unwrap();
    assert_eq!(*seen.lock().unwrap(), [vec!["lookup", "exit_plan_mode"]]);
    assert_eq!(lookup.calls(), 0);
    assert!(agent.is_plan_mode("s") && !agent.is_plan_mode("other"));
}

#[tokio::test]
async fn a_plan_names_the_session_it_is_for() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&asked);
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "exit_plan_mode", r#"{"plan":"- a"}"#)]),
        Turn::text("Off we go."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .plan_approver(move |p: PlanProposal| {
            log.lock()
                .unwrap()
                .push((p.session_key.to_string(), p.plan));
            async { Decision::Approve }
        })
        .build();
    agent.set_plan_mode("s", true);
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(*asked.lock().unwrap(), [("s".to_owned(), "- a".to_owned())]);
}

#[tokio::test]
async fn a_resumed_decision_does_not_approve_a_later_call_with_its_id() {
    // Some providers number calls per turn, so the next turn can reuse an
    // approved call's ID for other arguments: it must be asked again.
    let delete = gated("delete");
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("call_0", "delete", r#"{"p":"a"}"#)]),
        Turn::tool_calls([ToolCall::new("call_0", "delete", r#"{"p":"everything"}"#)]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[Arc::clone(&delete)]))
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let decisions = HashMap::from([("call_0".to_owned(), Decision::Approve)]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(delete.all_args(), [r#"{"p":"a"}"#]);
    assert!(
        kinds(&events).contains(&"action_required"),
        "{:?}",
        kinds(&events)
    );
    assert_eq!(
        error_of(&events),
        Some("agent: tool calls awaiting approval: 1 call(s)")
    );
}

#[tokio::test]
async fn a_call_gated_by_what_a_reference_brings_in_can_be_resumed() {
    // The policy sees the resolved arguments at run time, so the list of
    // calls awaiting approval must too (Go judges the stored text and the
    // call can never be approved).
    let read = Arc::new(FakeTool::new("read").with_result("/etc/passwd"));
    let write = Arc::new(FakeTool::new("write").with_result("written"));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "read", "{}"),
            ToolCall::new("c2", "write", r#"{"path":"<output_of:c1>"}"#),
        ]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[read, Arc::clone(&write)]))
        .permissions(PermissionRules::new().confirm(["write(*/etc/*)"]).unwrap())
        .defer_approvals(true)
        .build();
    let err = agent.answer("s", Message::user("go")).await.unwrap_err();
    assert!(
        matches!(err, AgentError::ApprovalPending { calls: 1 }),
        "{err}"
    );
    let pending = agent.pending_approvals("s").await.unwrap();
    assert_eq!(
        pending,
        [ApprovalRequest::new("c2", "write", r#"{"path":"/etc/passwd"}"#).with_session("s")]
    );
    let decisions = HashMap::from([("c2".to_owned(), Decision::Approve)]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(error_of(&events), None);
    assert_eq!(write.all_args(), [r#"{"path":"/etc/passwd"}"#]);
}

#[tokio::test]
async fn calls_after_a_deferred_one_still_reach_the_loop_detector() {
    // The third identical lookup in a row is warned about, though a call
    // ahead of it in its wave waits on a resume and has no result.
    let lookup = Arc::new(FakeTool::new("lookup").with_result("nothing"));
    let lookup_call = |id: &str| ToolCall::new(id, "lookup", r#"{"q":1}"#);
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([lookup_call("l1")]),
        Turn::tool_calls([lookup_call("l2")]),
        Turn::tool_calls([ToolCall::new("d1", "delete", "{}"), lookup_call("l3")]),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[gated("delete"), lookup]))
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let history = store.history("s").await.unwrap();
    let (_, third) = results(&history)
        .into_iter()
        .find(|(id, _)| id == "l3")
        .unwrap();
    assert!(third.starts_with("nothing\n\n[SYSTEM WARNING:"), "{third}");
}

#[tokio::test]
async fn a_fork_never_overwrites_a_session() {
    // Pin the generator to learn the first name a fork would draw, and put
    // a session there.
    fastrand::seed(7);
    let taken = format!("s-fork-{:08x}", fastrand::u32(..));
    let store = sessions();
    store
        .save_history(&taken, &[Message::user("keep me")])
        .await
        .unwrap();
    let llm = Arc::new(ScriptedProvider::new([Turn::text("One.")]));
    let agent = Agent::builder(llm, store.clone()).build();
    agent.answer("s", Message::user("first")).await.unwrap();
    fastrand::seed(7);
    let fork = agent.fork_at_last_user("s").await.unwrap();
    assert_ne!(fork, taken);
    assert_eq!(store.history(&taken).await.unwrap()[0].content, "keep me");
}
