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
    ToolCallInfo,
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

/// `decision` on the one waiting call of `tool`.
async fn on(agent: &Agent, tool: &str, decision: Decision) -> HashMap<String, Decision> {
    let pending = agent.pending_approvals("s").await.unwrap();
    let mut waiting = pending.into_iter().filter(|a| a.tool == tool);
    let id = waiting.next().unwrap().id;
    assert!(waiting.next().is_none(), "more than one {tool} waits");
    HashMap::from([(id, decision)])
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
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].arguments, r#"{"p":"a","q":1}"#);

    let decisions = on(&agent, "delete", Decision::Approve).await;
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
    let decisions = on(&agent, "delete", Decision::Approve).await;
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
    // Neither turn has approval IDs: the first was stored without, and the
    // agent that resumes it does not defer. Some providers number calls per
    // turn, so the next turn reuses the approved call's ID.
    let delete = gated("delete");
    let store = sessions();
    let calls = vec![ToolCall::new("call_0", "delete", r#"{"p":"a"}"#)];
    let seed = [
        Message::user("go"),
        Message::assistant_tool_calls("", calls),
    ];
    store.save_history("s", &seed).await.unwrap();
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("call_0", "delete", r#"{"p":"everything"}"#)]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, store)
        .tools(registry(&[Arc::clone(&delete)]))
        .approver(|_: ApprovalRequest| async { Decision::Deny })
        .build();
    let decisions = HashMap::from([("call_0".to_owned(), Decision::Approve)]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(error_of(&events), None);
    assert_eq!(delete.all_args(), [r#"{"p":"a"}"#]);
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
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].arguments, r#"{"path":"/etc/passwd"}"#);
    assert_eq!(&*pending[0].session_key, "s");
    let decisions = on(&agent, "write", Decision::Approve).await;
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

/// A tool that asks the user: its result is what they say.
fn ask_user() -> Arc<FakeTool> {
    gated("ask_user")
}

#[tokio::test]
async fn an_answer_is_the_calls_result_and_the_tool_does_not_run() {
    // One resume approves a call and answers another (Go takes two).
    let (ask, delete) = (ask_user(), gated("delete"));
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c1", "ask_user", r#"{"q":"which file?"}"#),
            ToolCall::new("c2", "delete", "{}"),
            ToolCall::new("c3", "lookup", r#"{"q":"<output_of:c1>"}"#),
        ]),
        Turn::text("Done."),
    ]));
    let lookup = Arc::new(FakeTool::new("lookup").with_result("found"));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[
            Arc::clone(&ask),
            Arc::clone(&delete),
            Arc::clone(&lookup),
        ]))
        .on_tool_result(
            |info: &ToolCallInfo<'_>, out: Result<ToolOutput, ToolError>| {
                out.map(|o| ToolOutput::text(format!("{}: {}", info.tool, o.text)))
            },
        )
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let mut decisions = on(&agent, "ask_user", Decision::Answer("a.txt".into())).await;
    decisions.extend(on(&agent, "delete", Decision::Approve).await);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;

    assert_eq!(error_of(&events), None);
    assert_eq!(ask.calls(), 0);
    assert_eq!(delete.calls(), 1);
    assert_eq!(lookup.all_args(), [r#"{"q":"ask_user: a.txt"}"#]);
    let history = store.history("s").await.unwrap();
    let got = results(&history);
    assert_eq!(got[0], ("c1".to_owned(), "ask_user: a.txt".to_owned()));
    // The UI can tie the result to an announced call, as for any other.
    let result = history.iter().find(|m| m.role == Role::Tool).unwrap();
    assert!(events.iter().any(|e| matches!(&e.kind,
        EventKind::ToolCall(c) if Some(&c.id) == result.correlation_id.as_ref())));
}

#[tokio::test]
async fn an_approver_can_answer_too() {
    let ask = ask_user();
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "ask_user", "{}")]),
        Turn::text("Done."),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[Arc::clone(&ask)]))
        .approver(|_: ApprovalRequest| async { Decision::Answer("blue".into()) })
        .build();
    agent.answer("s", Message::user("go")).await.unwrap();
    assert_eq!(ask.calls(), 0);
    let history = store.history("s").await.unwrap();
    assert_eq!(results(&history), [("c1".to_owned(), "blue".to_owned())]);
}

#[tokio::test]
async fn words_on_a_plan_are_read_back_and_do_not_approve_it() {
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("c1", "exit_plan_mode", r#"{"plan":"- a"}"#)]),
        Turn::text("Revising."),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .plan_approver(|_: PlanProposal| async { Decision::Answer("do b first".into()) })
        .build();
    agent.set_plan_mode("s", true);
    agent.answer("s", Message::user("go")).await.unwrap();
    assert!(agent.is_plan_mode("s"));
    let history = store.history("s").await.unwrap();
    assert_eq!(
        results(&history),
        [("c1".to_owned(), "do b first".to_owned())]
    );
}

#[tokio::test]
async fn an_answer_passes_plan_mode_and_an_approval_does_not() {
    // Plan mode switched on while the question waited: an answer runs
    // nothing, an approved tool would.
    for (decision, result) in [
        (Decision::Answer("blue".into()), "blue"),
        (Decision::Approve, "plan mode"),
    ] {
        let ask = ask_user();
        let llm = Arc::new(ScriptedProvider::new([
            Turn::tool_calls([ToolCall::new("c1", "ask_user", "{}")]),
            Turn::text("Done."),
        ]));
        let store = sessions();
        let agent = Agent::builder(llm, store.clone())
            .tools(registry(&[Arc::clone(&ask)]))
            .defer_approvals(true)
            .build();
        let _ = agent.answer("s", Message::user("go")).await;
        agent.set_plan_mode("s", true);
        let decisions = on(&agent, "ask_user", decision).await;
        let events: Vec<Event> = agent.resume("s", decisions).collect().await;
        assert_eq!(error_of(&events), None);
        assert_eq!(ask.calls(), 0);
        let history = store.history("s").await.unwrap();
        let (_, got) = &results(&history)[0];
        assert!(got.contains(result), "{got}");
    }
}

#[tokio::test]
async fn an_answer_sent_twice_does_not_reach_the_next_question() {
    // The provider numbers calls per turn, so both questions are `call_0`.
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("call_0", "ask_user", r#"{"q":"name?"}"#)]),
        Turn::tool_calls([ToolCall::new(
            "call_0",
            "ask_user",
            r#"{"q":"delete all?"}"#,
        )]),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[ask_user()]))
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let decisions = on(&agent, "ask_user", Decision::Answer("yes".into())).await;
    let _: Vec<Event> = agent.resume("s", decisions.clone()).collect().await;
    let before = store.history("s").await.unwrap();

    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert!(
        error_of(&events).is_some_and(|e| e.contains("no pending tool call")),
        "{events:?}"
    );
    assert_eq!(store.history("s").await.unwrap(), before);
}

#[tokio::test]
async fn a_turn_stored_without_approval_ids_resumes_by_the_models() {
    let store = sessions();
    let calls = vec![ToolCall::new("c1", "ask_user", "{}")];
    let seed = [
        Message::user("go"),
        Message::assistant_tool_calls("", calls),
    ];
    store.save_history("s", &seed).await.unwrap();
    let llm = Arc::new(ScriptedProvider::new([Turn::text("Done.")]));
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[ask_user()]))
        .defer_approvals(true)
        .build();
    let decisions = HashMap::from([("c1".to_owned(), Decision::Answer("blue".into()))]);
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(error_of(&events), None);
}

#[tokio::test]
async fn calls_with_a_shared_or_empty_id_are_each_answered_under_one_of_their_own() {
    // By ID, one call's result would stand for all three.
    let delete = gated("delete");
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("x", "lookup", "{}"),
            ToolCall::new("x", "delete", r#"{"p":"a"}"#),
            ToolCall::new("", "lookup", r#"{"q":1}"#),
        ]),
        Turn::text("Done."),
    ]));
    let store = sessions();
    let agent = Agent::builder(llm, store.clone())
        .tools(registry(&[
            Arc::new(FakeTool::new("lookup").with_result("found")),
            Arc::clone(&delete),
        ]))
        .defer_approvals(true)
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    let announced: Vec<_> = events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCallReady(call) => Some(call.id.clone()),
            _ => None,
        })
        .collect();
    let decisions = on(&agent, "delete", Decision::Approve).await;
    let events: Vec<Event> = agent.resume("s", decisions).collect().await;
    assert_eq!(error_of(&events), None);
    assert_eq!(delete.calls(), 1);
    let history = store.history("s").await.unwrap();
    let ids: Vec<_> = results(&history).into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, announced);
    assert_eq!(ids[0], "x");
    assert!(ids[1].starts_with("call_") && ids[2].starts_with("call_"));
    assert_ne!(ids[1], ids[2]);
}

#[tokio::test]
async fn the_event_names_a_waiting_call_as_the_pending_list_does() {
    let llm = Arc::new(ScriptedProvider::new([Turn::tool_calls([ToolCall::new(
        "c1", "ask_user", "{}",
    )])]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[ask_user()]))
        .defer_approvals(true)
        .build();
    let events: Vec<Event> = agent.run("s", Message::user("go")).collect().await;
    let asked = events.iter().find_map(|e| match &e.kind {
        EventKind::ActionRequired(asked) => asked.id.clone(),
        _ => None,
    });
    let pending = agent.pending_approvals("s").await.unwrap();
    assert_eq!(asked.as_ref(), Some(&pending[0].id));
    assert_ne!(asked.as_deref(), Some("c1"));
}

/// Asks `questions` one turn after another, answers each with the matching
/// one of `answers` over a resume, and returns how the last run ended.
async fn interview(questions: &[&str], answers: &[&str]) -> (Option<String>, Vec<Message>) {
    let ask = |q: &&str| Turn::tool_calls([ToolCall::new("c", "ask_user", *q)]);
    let script = questions.iter().map(ask).chain([Turn::text("Done.")]);
    let store = sessions();
    let agent = Agent::builder(Arc::new(ScriptedProvider::new(script)), store.clone())
        .tools(registry(&[ask_user()]))
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let mut last = None;
    for answer in answers {
        let decisions = on(&agent, "ask_user", Decision::Answer((*answer).into())).await;
        let events: Vec<Event> = agent.resume("s", decisions).collect().await;
        last = error_of(&events).map(str::to_owned);
        if last.as_ref().is_some_and(|e| e.contains("loop")) {
            break;
        }
    }
    (last, store.history("s").await.unwrap())
}

#[tokio::test]
async fn a_persons_answers_are_not_a_stuck_model() {
    let six = [
        r#"{"q":1}"#,
        r#"{"q":2}"#,
        r#"{"q":3}"#,
        r#"{"q":4}"#,
        r#"{"q":5}"#,
        r#"{"q":6}"#,
    ];
    // "Yes" to six questions; and "anything else?", answered anew each time.
    for (questions, answers) in [
        (six, ["yes"; 6]),
        (["{}"; 6], ["a", "b", "c", "d", "e", "f"]),
    ] {
        let (error, history) = interview(&questions, &answers).await;
        assert_eq!(error, None);
        let said: Vec<_> = results(&history).into_iter().map(|(_, r)| r).collect();
        assert_eq!(said, answers, "no warning is put in a person's mouth");
    }
    // The same question with the same answer is one.
    let (error, _) = interview(&["{}"; 6], &["yes"; 6]).await;
    assert!(error.is_some_and(|e| e.contains("loop")));
}

#[tokio::test]
async fn a_decision_behind_a_call_still_waiting_is_applied() {
    // c3 waits for c1 only, but in a later wave than the open c2.
    for (decision, result) in [
        (Decision::Answer("blue".into()), "blue"),
        (Decision::Approve, r#"done {"q":"found?"}"#),
    ] {
        let llm = Arc::new(ScriptedProvider::new([
            Turn::tool_calls([
                ToolCall::new("c1", "lookup", "{}"),
                ToolCall::new("c2", "delete", "{}"),
                ToolCall::new("c3", "ask_user", r#"{"q":"<output_of:c1>?"}"#),
                ToolCall::new("c4", "lookup", r#"{"q":"<output_of:c2>"}"#),
            ]),
            Turn::text("Done."),
        ]));
        let store = sessions();
        let agent = Agent::builder(llm, store.clone())
            .tools(registry(&[
                Arc::new(FakeTool::new("lookup").with_result("found")),
                gated("delete"),
                ask_user(),
            ]))
            .defer_approvals(true)
            .build();
        // Both are asked about at once: neither needs the other.
        let err = agent.answer("s", Message::user("go")).await.unwrap_err();
        assert!(
            matches!(err, AgentError::ApprovalPending { calls: 2 }),
            "{err}"
        );
        let decisions = on(&agent, "ask_user", decision).await;
        let events: Vec<Event> = agent.resume("s", decisions).collect().await;
        assert_eq!(
            error_of(&events),
            Some("agent: tool calls awaiting approval: 1 call(s)")
        );
        let history = store.history("s").await.unwrap();
        assert_eq!(
            results(&history),
            [
                ("c1".to_owned(), "found".to_owned()),
                ("c3".to_owned(), result.to_owned())
            ]
        );
        let decisions = on(&agent, "delete", Decision::Approve).await;
        let events: Vec<Event> = agent.resume("s", decisions).collect().await;
        assert_eq!(error_of(&events), None);
        assert_eq!(results(&store.history("s").await.unwrap()).len(), 4);
    }
}

#[tokio::test]
async fn a_repeat_in_a_later_wave_can_be_resumed() {
    // c0 turns into c2's call once c1 has run, one wave later: the gate
    // stops c2, so c2 must be listed.
    let delete = gated("delete");
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([
            ToolCall::new("c0", "delete", r#"{"p":"<output_of:c1>"}"#),
            ToolCall::new("c1", "lookup", "{}"),
            ToolCall::new("c2", "delete", r#"{"p":"x"}"#),
        ]),
        Turn::text("Done."),
    ]));
    let agent = Agent::builder(llm, sessions())
        .tools(registry(&[
            Arc::new(FakeTool::new("lookup").with_result("x")),
            Arc::clone(&delete),
        ]))
        .defer_approvals(true)
        .build();
    let _ = agent.answer("s", Message::user("go")).await;
    let pending = agent.pending_approvals("s").await.unwrap();
    let decisions = pending.into_iter().map(|a| (a.id, Decision::Approve));
    let events: Vec<Event> = agent.resume("s", decisions.collect()).collect().await;
    assert_eq!(error_of(&events), None);
    assert_eq!(delete.calls(), 2);
}

#[tokio::test]
async fn a_persons_word_stands_when_the_policy_turns_to_allow() {
    for (decision, said) in [
        (Decision::Answer("blue".into()), "blue"),
        (Decision::Deny, "denied"),
    ] {
        let ask = ask_user();
        let llm = Arc::new(ScriptedProvider::new([
            Turn::tool_calls([ToolCall::new("c1", "ask_user", "{}")]),
            Turn::text("Done."),
        ]));
        // Resuming, the policy is asked once to find the open calls, once
        // to fold repeats (not here: one call), and then by the gate.
        let resumed = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let left = Arc::clone(&resumed);
        let store = sessions();
        let agent = Agent::builder(llm, store.clone())
            .tools(registry(&[Arc::clone(&ask)]))
            .permissions(move |_: &str, _: &str| {
                if left.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                    left.store(0, std::sync::atomic::Ordering::Relaxed);
                    Permission::Allow
                } else {
                    Permission::Confirm
                }
            })
            .defer_approvals(true)
            .build();
        let _ = agent.answer("s", Message::user("go")).await;
        let decisions = on(&agent, "ask_user", decision).await;
        resumed.store(1, std::sync::atomic::Ordering::Relaxed);
        let events: Vec<Event> = agent.resume("s", decisions).collect().await;
        assert_eq!(error_of(&events), None);
        assert_eq!(ask.calls(), 0);
        let history = store.history("s").await.unwrap();
        let (_, got) = &results(&history)[0];
        assert!(got.contains(said), "{got}");
    }
}
