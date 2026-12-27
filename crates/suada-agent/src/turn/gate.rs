//! The gate a tool call passes before it runs: plan mode, the permission
//! policy, then approval (a decision handed to a resume, a deferral, the
//! approver, or a fail-closed refusal). Also the entry points that pick a
//! stored conversation back up: resume, continue and regenerate.
//!
//! An approval prompt does not hold up the wave: the call waits in a
//! queue while the wave's other calls start and run, and one prompt is
//! open at a time, in call order (see [`Turn::run_wave`]).

use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;
use suada_core::event::{
    ActionRequiredEvent, ContinuedEvent, HitlDeniedEvent, HitlTimedOutEvent, RegeneratedEvent,
    ThoughtEvent,
};
use suada_core::{BoxFuture, Message, Role, ToolCall, patch_dangling_tool_calls, safe_prefix_len};
use suada_tools::{Tool, ToolOutput};
use tracing::Instrument as _;

use super::Turn;
use super::chain;
use super::wave::{Answers, Begun, Dispatch, call_at, random_id, resolved};
use crate::agent::Inner;
use crate::anti_loop::LoopDetector;
use crate::approval::{ApprovalRequest, Decision, PlanProposal};
use crate::error::AgentError;
use crate::hooks::RunKind;
use crate::permission::Permission;
use crate::sink::Sink;
use crate::spans::{self, OpenSpan};
use crate::text;
use crate::verdict::{ApprovalOutcome, Asking, JudgedCall, VerdictKind};

/// What waits on a human.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ask {
    /// A tool call, for the approver.
    Tool,
    /// A plan, for the plan approver.
    Plan,
}

/// An open approval prompt: the call it is for, and the answer to come.
pub(super) struct Prompt<'a> {
    pub(super) index: usize,
    pub(super) ask: Ask,
    /// `None` when the approval timeout passed first.
    pub(super) answer: BoxFuture<'a, Option<Decision>>,
    /// Open as long as the prompt is.
    pub(super) span: OpenSpan,
    /// The verdict owed to the hooks, if any listen.
    pub(super) verdict: Option<Asking<'a>>,
}

/// How the gate left a call.
pub(super) enum Screened<'a> {
    /// Runs, with this tool.
    Run(&'a Arc<dyn Tool>),
    /// Does not run now.
    Stop(Begun),
}

impl<'a, S: Sink> Turn<'a, S> {
    /// Passes `call` (running with `arguments`) through plan mode, the
    /// permission policy and approval, announcing each verdict.
    pub(super) async fn screen(&mut self, call: &ToolCall, arguments: &str) -> Screened<'a> {
        let inner = self.inner;
        let decided = self.decisions.get(approval_key(call)).cloned();
        // An answered call runs nothing, so plan mode lets it pass.
        let answered = matches!(decided, Some(Decision::Answer(_)));
        if inner.plan_modes.is_on(self.key) && !answered {
            return Screened::Stop(self.plan_gate(call, arguments).await);
        }
        let Some(tool) = inner.tools.get(&call.name) else {
            let message = text::tool_not_found(&call.name);
            let result = Message::tool_error(call.id.clone(), message.clone());
            self.sink.emit(ThoughtEvent { message }.into()).await;
            return Screened::Stop(Begun::Refused(result));
        };
        let confirm = tool.descriptor().requires_confirmation;
        let permission = inner.gate.permission(&call.name, arguments);
        self.report_policy(call, arguments, permission);
        match permission {
            Permission::Deny => {
                let message = text::permission_denied_notice(&call.name);
                self.sink.emit(ThoughtEvent { message }.into()).await;
                let result =
                    Message::tool_error(call.id.clone(), text::permission_denied(&call.name));
                return Screened::Stop(Begun::Refused(result));
            }
            // A person's refusal or answer stands, even if the policy has
            // changed its mind since the call was put to them.
            Permission::Allow if matches!(decided, Some(Decision::Deny | Decision::Answer(_))) => {}
            Permission::Allow => {
                if confirm {
                    let message = text::permission_allowed_notice(&call.name);
                    self.sink.emit(ThoughtEvent { message }.into()).await;
                }
                return Screened::Run(tool);
            }
            Permission::Confirm => {}
            Permission::Prompt if confirm => {}
            Permission::Prompt => return Screened::Run(tool),
        }
        if let Some(decision) = &decided {
            self.verdicts().report(VerdictKind::Approval {
                call: judged(call, arguments),
                outcome: decision.into(),
            });
        }
        match decided {
            Some(Decision::Approve) => {
                let message = text::APPROVED_NOTICE.to_owned();
                self.sink.emit(ThoughtEvent { message }.into()).await;
                Screened::Run(tool)
            }
            Some(Decision::Deny) => Screened::Stop(self.denied(call, arguments).await),
            Some(Decision::Answer(text)) => {
                Screened::Stop(self.answered(call, arguments, text).await)
            }
            None if self.defers() => {
                self.require_action(Some(approval_key(call)), &call.name, arguments)
                    .await;
                Screened::Stop(Begun::Deferred)
            }
            None if self.lineage.settings.approver.is_some() => {
                Screened::Stop(Begun::Asking(Ask::Tool))
            }
            None => Screened::Stop(Begun::Refused(
                self.refuse_unconfirmed(call, arguments).await,
            )),
        }
    }

    /// Whether calls that need approval are left for a resume. A worker's
    /// are not: nobody could resume it, its history ends with its run.
    pub(super) fn defers(&self) -> bool {
        self.inner.gate.defer && !self.lineage.is_worker()
    }

    /// Reports the policy's ruling on `call`, if it made one.
    pub(super) fn report_policy(&self, call: &ToolCall, arguments: &str, permission: Permission) {
        if permission != Permission::Prompt {
            self.verdicts().report(VerdictKind::Policy {
                call: judged(call, arguments),
                permission,
            });
        }
    }

    /// Reports that `call` needed an approval nobody is there to give.
    fn report_unasked(&self, call: &ToolCall, arguments: &str) {
        self.verdicts().report(VerdictKind::Approval {
            call: judged(call, arguments),
            outcome: ApprovalOutcome::NoApprover,
        });
    }

    /// Plan mode: only `exit_plan_mode` passes, to the plan approver.
    async fn plan_gate(&mut self, call: &ToolCall, arguments: &str) -> Begun {
        if call.name != text::EXIT_PLAN_MODE {
            self.verdicts().report(VerdictKind::PlanMode {
                call: judged(call, arguments),
            });
            let result = Message::tool_error(call.id.clone(), text::plan_mode_blocked(&call.name));
            return Begun::Refused(result);
        }
        if self.inner.gate.plan_approver.is_some() {
            return Begun::Asking(Ask::Plan);
        }
        self.report_unasked(call, arguments);
        let message = text::PLAN_PROPOSED_NOTICE.to_owned();
        self.sink.emit(ThoughtEvent { message }.into()).await;
        self.require_action(None, text::EXIT_PLAN_MODE, &plan_text(arguments))
            .await;
        Begun::Refused(Message::tool_error(call.id.clone(), text::PLAN_DENIED))
    }

    /// Opens the `ask` prompt for call `index`, announcing it. Takes the
    /// call's resolved `arguments` by value: the wave is not `Sync`, so
    /// no borrow of it may live in this future.
    pub(super) async fn ask(
        &mut self,
        history: &[Message],
        request: usize,
        (index, ask): (usize, Ask),
        arguments: String,
    ) -> Option<Prompt<'a>> {
        let call = call_at(history, request, index)?;
        let (id, tool) = (call.id.clone(), call.name.clone());
        let verdict = self.verdicts().asking(&id, &tool, &arguments);
        let span;
        let answer: BoxFuture<'a, Option<Decision>> = match ask {
            Ask::Tool => {
                let settings = &self.lineage.settings;
                let approver = settings.approver.as_deref()?;
                let message = text::CONFIRMATION_NOTICE.to_owned();
                self.sink.emit(ThoughtEvent { message }.into()).await;
                span = spans::approval(&self.span, self.actor(), self.iteration, &tool, &id);
                let mut request = ApprovalRequest::new(id, tool, arguments)
                    .with_session(Arc::clone(&self.lineage.owner));
                request.source.clone_from(&self.lineage.source);
                let pending = span.in_scope(|| approver.approve(request));
                let timeout = settings.approval_timeout;
                let wait = async move {
                    match timeout {
                        // Dropping the approver's future withdraws the
                        // prompt; Go can only ask its callback to stop.
                        Some(limit) => tokio::time::timeout(limit, pending).await.ok(),
                        None => Some(pending.await),
                    }
                };
                Box::pin(wait.instrument(span.clone()))
            }
            Ask::Plan => {
                let approver = self.inner.gate.plan_approver.as_deref()?;
                let message = text::PLAN_PROPOSED_NOTICE.to_owned();
                self.sink.emit(ThoughtEvent { message }.into()).await;
                span = spans::approval(&self.span, self.actor(), self.iteration, &tool, &id);
                let plan = PlanProposal::new(plan_text(&arguments), arguments)
                    .with_session(Arc::clone(&self.lineage.owner));
                let pending = span.in_scope(|| approver.review(plan));
                Box::pin(async move { Some(pending.await) }.instrument(span.clone()))
            }
        };
        Some(Prompt {
            index,
            ask,
            answer,
            span,
            verdict,
        })
    }

    /// Acts on `decision`, the answer to the `ask` prompt for call `index`:
    /// an approved call is [`Begun::Approved`], to start when the parallel
    /// cap has room; anything else answers it.
    pub(super) async fn decided(
        &mut self,
        history: &[Message],
        request: usize,
        (index, ask): (usize, Ask),
        decision: Option<Decision>,
        dispatch: &mut Dispatch<'a>,
    ) -> Begun {
        let Some(call) = call_at(history, request, index) else {
            return Begun::Running;
        };
        let arguments = dispatch.arguments(index, call).to_owned();
        match (ask, decision) {
            (Ask::Tool, Some(Decision::Approve)) => {
                let message = text::APPROVED_NOTICE.to_owned();
                self.sink.emit(ThoughtEvent { message }.into()).await;
                Begun::Approved
            }
            (Ask::Tool, Some(Decision::Deny)) => self.denied(call, &arguments).await,
            (Ask::Tool, Some(Decision::Answer(text))) => {
                self.answered(call, &arguments, text).await
            }
            (Ask::Tool, None) => {
                let timeout = self.lineage.settings.approval_timeout.unwrap_or_default();
                let event = HitlTimedOutEvent {
                    tool: call.name.clone(),
                    args: arguments,
                    timeout,
                };
                self.sink.emit(event.into()).await;
                let result = text::approval_timed_out(&call.name, timeout);
                Begun::Refused(Message::tool_error(call.id.clone(), result))
            }
            (Ask::Plan, Some(Decision::Approve)) => {
                self.inner.plan_modes.set(self.key, false);
                let message = text::PLAN_APPROVED_NOTICE.to_owned();
                self.sink.emit(ThoughtEvent { message }.into()).await;
                Begun::Refused(Message::tool_result(call.id.clone(), text::PLAN_APPROVED))
            }
            (Ask::Plan, Some(Decision::Answer(text))) => {
                Begun::Refused(Message::tool_result(call.id.clone(), text))
            }
            (Ask::Plan, Some(Decision::Deny) | None) => {
                Begun::Refused(Message::tool_error(call.id.clone(), text::PLAN_DENIED))
            }
        }
    }

    /// A human denied the call.
    async fn denied(&mut self, call: &ToolCall, arguments: &str) -> Begun {
        let event = HitlDeniedEvent {
            tool: call.name.clone(),
            args: arguments.to_owned(),
        };
        self.sink.emit(event.into()).await;
        let result = text::approval_denied(&call.name);
        Begun::Refused(Message::tool_error(call.id.clone(), result))
    }

    /// A human gave the call's result, `text`, in place of the tool.
    async fn answered(&mut self, call: &ToolCall, arguments: &str, text: String) -> Begun {
        let correlation_id = random_id();
        self.announce(call, arguments, &correlation_id, false).await;
        let outcome = Ok(ToolOutput::text(text));
        let (mut result, answer) = self
            .conclude(call, arguments, correlation_id, outcome)
            .await;
        result.answered = true;
        Begun::Finished(result, answer)
    }

    async fn require_action(&mut self, id: Option<&str>, tool: &str, args: &str) {
        let action = ActionRequiredEvent {
            id: id.map(str::to_owned),
            tool: tool.to_owned(),
            args: args.to_owned(),
        };
        self.sink.emit(action.into()).await;
    }

    /// The approval gate with nothing to approve: fail closed and tell the
    /// model it was a configuration gap, not a refusal.
    async fn refuse_unconfirmed(&mut self, call: &ToolCall, arguments: &str) -> Message {
        if !self
            .inner
            .warned_unconfirmed
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            tracing::warn!(
                tool = %call.name,
                "agent: a tool requires confirmation but no approval handler is configured; denying every such call"
            );
        }
        self.report_unasked(call, arguments);
        let message = text::CONFIRMATION_NOTICE.to_owned();
        self.sink.emit(ThoughtEvent { message }.into()).await;
        self.require_action(Some(&call.id), &call.name, arguments)
            .await;
        Message::tool_error(call.id.clone(), text::confirmation_unconfigured(&call.name))
    }

    /// Takes the calls of `wave` that repeat an earlier gated call of the
    /// wave (same tool, same arguments once parsed) out of it: each is
    /// answered with a copy of the first one's result, so the human is
    /// asked once and the side effect happens once. `None`, at the cost of
    /// one scan, when there are none, and at no cost when nothing in the
    /// agent can gate a call.
    pub(super) fn fold_duplicates(
        &self,
        history: &[Message],
        answers: &mut Answers,
        wave: impl Iterator<Item = usize> + Clone,
        dispatch: &Dispatch<'a>,
    ) -> Option<Vec<usize>> {
        if !self.inner.may_gate {
            return None;
        }
        let request = answers.request;
        let gated = |&index: &usize| {
            call_at(history, request, index)
                .is_some_and(|c| is_gated(self.inner, &c.name, dispatch.arguments(index, c)))
        };
        // Fewer than two gated calls: nothing to fold.
        wave.clone().filter(gated).nth(1)?;
        let mut leaders: Vec<(CallKey<'_>, usize)> = Vec::new();
        let mut kept = Vec::new();
        for index in wave {
            let Some(call) = call_at(history, request, index).filter(|_| gated(&index)) else {
                kept.push(index);
                continue;
            };
            let key = CallKey::new(&call.name, dispatch.arguments(index, call));
            if let Some(&(_, leader)) = leaders.iter().find(|(k, _)| *k == key) {
                answers.follow(leader, index);
            } else {
                leaders.push((key, index));
                kept.push(index);
            }
        }
        Some(kept)
    }

    /// Resume: the session's last tool turn, finished with `decisions`.
    pub(super) async fn start_resume(
        &mut self,
        decisions: HashMap<String, Decision>,
    ) -> Result<Vec<Message>, AgentError> {
        let mut history = self.load().await?;
        let Some(request) = pending_turn(&history) else {
            return Err(AgentError::NothingToResume);
        };
        let open = awaiting_approval(self.inner, &self.lineage.owner, &history);
        if let Some(id) = decisions
            .keys()
            .find(|id| !open.iter().any(|a| a.id == **id))
        {
            return Err(AgentError::UnknownApproval { id: id.clone() });
        }
        self.decisions = decisions;
        let event = ContinuedEvent {
            continued_from_index: request,
        };
        self.sink.emit(event.into()).await;
        self.detector = LoopDetector::from_history(self.inner.loop_policy, &history);
        // Results a host delivered may sit out of call order; the turn's
        // results are placed by it.
        order_results(&mut history, request);
        let calls = history.get(request).map_or(0, |m| m.tool_calls.len());
        let mut answers = Answers::seeded(&history, request, calls);
        let mut dispatch = Dispatch::default();
        let finished = self
            .run_turn(&mut history, &mut answers, calls, &mut dispatch)
            .await;
        // The decisions answer this turn's calls only: a later turn that
        // reuses a call ID (some providers number calls per turn) is asked
        // again.
        self.decisions = HashMap::new();
        finished.map(|()| history)
    }

    /// Continue: the stored history, its interrupted calls answered.
    pub(super) async fn start_continue(&mut self) -> Result<Vec<Message>, AgentError> {
        let mut history = self.load().await?;
        if !can_continue(&history) {
            return Err(AgentError::NothingToContinue);
        }
        let event = ContinuedEvent {
            continued_from_index: history.len() - 1,
        };
        self.sink.emit(event.into()).await;
        patch_dangling_tool_calls(&mut history);
        self.detector = LoopDetector::from_history(self.inner.loop_policy, &history);
        self.save(&history).await?;
        Ok(history)
    }

    /// Regenerate: the history cut back to before its last user message,
    /// which then starts the turn again.
    pub(super) async fn start_regenerate(&mut self) -> Result<Vec<Message>, AgentError> {
        let mut history = self.load().await?;
        let Some(last) = history.iter().rposition(|m| m.role == Role::User) else {
            return Err(AgentError::NothingToRegenerate);
        };
        let user = turn_start(&history, last);
        // The answer it supersedes is in its own turn; Go names the last
        // assistant message anywhere, an older turn's when this one has
        // none.
        let previous = history
            .get(user + 1..)
            .and_then(|turn| turn.iter().rposition(|m| m.role == Role::Assistant))
            .map(|at| user + 1 + at);
        let truncated_at = safe_prefix_len(&history, user);
        let Some(input) = history.get(user).cloned() else {
            return Err(AgentError::NothingToRegenerate);
        };
        // Before anything changes: a rejected regenerate keeps the answer
        // (Go saves the cut first).
        self.before_run(RunKind::Regenerate, Some(&input)).await?;
        history.truncate(truncated_at);
        let event = RegeneratedEvent {
            previous_assistant_index: previous,
            truncated_at,
        };
        self.sink.emit(event.into()).await;
        // Past the hook, before compaction, as for any other start.
        self.load_memory().await;
        // The session is not new, whatever is left of it: no
        // `session_created` (Go announces one when the cut leaves only the
        // system prompt).
        self.open_turn(history, input, false).await
    }
}

/// Where the turn of the user message at `user` starts. A summary stored
/// partway through a turn is followed by a copy of the turn's message, so
/// requests still open with the task: then the turn starts at the
/// original, before the summary, and regenerating it drops the summary of
/// its superseded rounds too. A copy is told apart by its shape: a summary
/// right before it, and the last user message before the summary equal to
/// it with no final answer in between. A turn summarized twice has two
/// copies: the walk goes back to the first message.
fn turn_start(history: &[Message], mut user: usize) -> usize {
    while let Some(original) = original_of(history, user) {
        user = original;
    }
    user
}

/// The message the user message at `user` copies, if it is a copy.
fn original_of(history: &[Message], user: usize) -> Option<usize> {
    let record = user
        .checked_sub(1)
        .filter(|&r| history.get(r).is_some_and(Message::is_compaction))?;
    let task = history.get(user)?;
    let before = history.get(..record)?;
    let original = before.iter().rposition(|m| m.role == Role::User)?;
    let same = before
        .get(original)
        .is_some_and(|m| m.content == task.content && m.parts == task.parts);
    let answered = before
        .get(original + 1..)
        .unwrap_or_default()
        .iter()
        .any(|m| m.role == Role::Assistant && m.tool_calls.is_empty());
    (same && !answered).then_some(original)
}

/// The index of the session's last tool turn if one of its calls has no
/// result: the last message is that turn's assistant message or one of
/// the results after it.
fn pending_turn(history: &[Message]) -> Option<usize> {
    let request = history.iter().rposition(|m| m.role != Role::Tool)?;
    let turn = history
        .get(request)
        .filter(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())?;
    let results = history.get(request + 1..).unwrap_or_default();
    turn.tool_calls
        .iter()
        .any(|c| !answered(results, &c.id))
        .then_some(request)
}

fn answered(results: &[Message], id: &str) -> bool {
    results
        .iter()
        .any(|m| m.tool_call_id.as_deref() == Some(id))
}

/// The calls of the session's last tool turn that wait on an approval:
/// unanswered, stopped by the gate, one per distinct call of a wave. Each is
/// judged,
/// and reported, with its references resolved, as the gate saw it; a call
/// whose references name a call without a result waits on that call, not
/// on a human. (Go judges the stored text, so a call gated only by what a
/// reference brings in can never be resumed.)
pub(crate) fn awaiting_approval(
    inner: &Inner,
    session: &Arc<str>,
    history: &[Message],
) -> Vec<ApprovalRequest> {
    let Some(request) = pending_turn(history) else {
        return Vec::new();
    };
    let (Some(turn), Some(results)) = (history.get(request), history.get(request + 1..)) else {
        return Vec::new();
    };
    // In the waves the calls run in, folding repeats within each, so that
    // the calls listed are the ones the gate stops.
    let waves = chain::schedule(&turn.tool_calls)
        .unwrap_or_else(|_| vec![(0..turn.tool_calls.len()).collect()]);
    let mut out = Vec::new();
    for wave in waves {
        let mut seen: Vec<CallKey<'_>> = Vec::new();
        let calls = wave.into_iter().filter_map(|i| turn.tool_calls.get(i));
        for call in calls.filter(|c| !answered(results, &c.id)) {
            let Ok(arguments) = resolved(history, request, call) else {
                continue;
            };
            if !asks(inner, &call.name, &arguments) {
                continue;
            }
            let key = CallKey::new(&call.name, &arguments);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            out.push(
                ApprovalRequest::new(approval_key(call), call.name.clone(), arguments)
                    .with_session(Arc::clone(session)),
            );
        }
    }
    out
}

/// What a resume answers `call` by. A turn stored without approval IDs has
/// only the model's.
fn approval_key(call: &ToolCall) -> &str {
    call.approval_id.as_deref().unwrap_or(&call.id)
}

fn judged<'c>(call: &'c ToolCall, arguments: &'c str) -> JudgedCall<'c> {
    JudgedCall {
        id: &call.id,
        tool: &call.name,
        arguments,
    }
}

/// Whether a call of `tool` with `arguments` stops at the approval gate.
fn asks(inner: &Inner, tool: &str, arguments: &str) -> bool {
    let Some(found) = inner.tools.get(tool) else {
        return false;
    };
    match inner.gate.permission(tool, arguments) {
        Permission::Allow | Permission::Deny => false,
        Permission::Confirm => true,
        Permission::Prompt => found.descriptor().requires_confirmation,
    }
}

/// Whether a call of `tool` with `arguments` stops at the approval gate,
/// or would but for an allow rule: what makes identical calls share one
/// run. (Go folds only tools that require confirmation, so a call a
/// confirm rule gates is asked once per copy.)
fn is_gated(inner: &Inner, tool: &str, arguments: &str) -> bool {
    let Some(found) = inner.tools.get(tool) else {
        return false;
    };
    found.descriptor().requires_confirmation
        || inner.gate.permission(tool, arguments) == Permission::Confirm
}

/// A call as duplicates compare: the tool, and its arguments parsed, so
/// key order and spacing do not matter (`Value`'s equality ignores key
/// order, whatever order the map keeps) and integers compare exactly
/// (Go's key goes through `float64`). Text that is not JSON compares as
/// written.
#[derive(Debug, PartialEq)]
struct CallKey<'s> {
    tool: &'s str,
    arguments: Result<Value, String>,
}

impl<'s> CallKey<'s> {
    fn new(tool: &'s str, arguments: &str) -> Self {
        let arguments = serde_json::from_str(arguments).map_err(|_| arguments.to_owned());
        Self { tool, arguments }
    }
}

/// The `plan` argument of an `exit_plan_mode` call, or empty.
fn plan_text(arguments: &str) -> String {
    #[derive(Deserialize)]
    struct Args {
        #[serde(default)]
        plan: String,
    }
    serde_json::from_str::<Args>(arguments)
        .map(|a| a.plan)
        .unwrap_or_default()
}

/// Puts the results after the tool turn at `request` in call order;
/// results for no call of it go last.
fn order_results(history: &mut [Message], request: usize) {
    let Some((head, tail)) = history.split_at_mut_checked(request + 1) else {
        return;
    };
    let Some(turn) = head.last() else {
        return;
    };
    tail.sort_by_key(|m| {
        m.tool_call_id
            .as_deref()
            .and_then(|id| turn.tool_calls.iter().position(|c| c.id == id))
            .unwrap_or(usize::MAX)
    });
}

/// Whether the session has work left to continue: it ends on a user
/// message, a tool result, or tool calls without results.
fn can_continue(history: &[Message]) -> bool {
    history.last().is_some_and(|last| match last.role {
        Role::Assistant => !last.tool_calls.is_empty(),
        Role::User | Role::Tool => true,
        Role::System => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_keys_ignore_key_order_and_spacing() {
        let a = CallKey::new("t", r#"{"path":"a","force":true,"n":{"y":1,"x":[2, 3]}}"#);
        let b = CallKey::new(
            "t",
            r#"{ "n": {"x":[2,3], "y":1}, "force": true, "path": "a" }"#,
        );
        assert_eq!(a, b);
        assert_ne!(
            a,
            CallKey::new("u", r#"{"path":"a","force":true,"n":{"y":1,"x":[2,3]}}"#)
        );
        // Integers keep their precision; Go's float64 round trip does not.
        assert_ne!(
            CallKey::new("t", r#"{"id":9007199254740993}"#),
            CallKey::new("t", r#"{"id":9007199254740992}"#)
        );
        assert_eq!(CallKey::new("t", "not json"), CallKey::new("t", "not json"));
        // The tool and the text stay apart (a `tool:` prefix would not).
        assert_ne!(CallKey::new("a:b", "{}"), CallKey::new("a", "b:{}"));
    }

    #[test]
    fn a_pending_turn_has_an_unanswered_call() {
        let calls = Message::assistant_tool_calls(
            "",
            vec![ToolCall::new("a", "t", "{}"), ToolCall::new("b", "t", "{}")],
        );
        let mut history = vec![Message::user("u"), calls, Message::tool_result("a", "r")];
        assert_eq!(pending_turn(&history), Some(1));
        history.push(Message::tool_result("b", "r"));
        assert_eq!(pending_turn(&history), None);
        history.push(Message::assistant("done"));
        assert_eq!(pending_turn(&history), None);
    }

    #[test]
    fn results_are_put_in_call_order() {
        let calls = Message::assistant_tool_calls(
            "",
            vec![ToolCall::new("a", "t", "{}"), ToolCall::new("b", "t", "{}")],
        );
        let mut history = vec![
            calls,
            Message::tool_result("x", "r"),
            Message::tool_result("b", "r"),
            Message::tool_result("a", "r"),
        ];
        order_results(&mut history, 0);
        let ids: Vec<_> = history
            .iter()
            .filter_map(|m| m.tool_call_id.as_deref())
            .collect();
        assert_eq!(ids, ["a", "b", "x"]);
    }

    #[test]
    fn a_turn_summarized_partway_starts_at_its_original_message() {
        let calls =
            |id: &str| Message::assistant_tool_calls("", vec![ToolCall::new(id, "t", "{}")]);
        let mut record = Message::system("summary");
        record.compaction = Some(suada_core::Compaction::new(3));
        let pinned = vec![
            Message::user("task"),
            calls("a"),
            Message::tool_result("a", "r"),
            record.clone(),
            Message::user("task"),
            calls("b"),
        ];
        assert_eq!(turn_start(&pinned, 4), 0);
        // Summarized twice: back to the first message, past both copies.
        let mut twice = pinned.clone();
        twice.extend([
            Message::tool_result("b", "r"),
            twice[3].clone(),
            Message::user("task"),
        ]);
        assert_eq!(turn_start(&twice, 8), 0);
        // The same words again after an answered turn are a new turn.
        let resent = vec![
            Message::user("task"),
            Message::assistant("done"),
            record,
            Message::user("task"),
        ];
        assert_eq!(turn_start(&resent, 3), 3);
        assert_eq!(turn_start(&resent, 0), 0);
    }

    #[test]
    fn only_unfinished_sessions_continue() {
        assert!(!can_continue(&[]));
        assert!(!can_continue(&[Message::system("s")]));
        assert!(!can_continue(&[
            Message::user("u"),
            Message::assistant("a")
        ]));
        assert!(can_continue(&[Message::user("u")]));
    }

    #[test]
    fn the_plan_is_the_plan_argument() {
        assert_eq!(plan_text(r#"{"plan":"- a"}"#), "- a");
        assert_eq!(plan_text(r#"{"steps":[1]}"#), "");
        assert_eq!(plan_text("oops"), "");
    }
}
