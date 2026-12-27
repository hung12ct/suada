//! Questions waiting on a person. The agent asks through its approver and
//! plan approver; the chat streams of the session show what is open, and
//! `/api/approve` answers it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::Serialize;
use suada::agent::{ApprovalRequest, Decision, PlanProposal};
use tokio::sync::{oneshot, watch};

/// What a person is asked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct Question {
    /// What to answer it by; unique in this process.
    pub(crate) id: u64,
    /// The tool that wants to run, or `exit_plan_mode` for a plan.
    pub(crate) tool: String,
    /// The tool's arguments as JSON text, or the plan as markdown.
    pub(crate) detail: String,
    /// Whether [`detail`](Self::detail) is a plan.
    pub(crate) is_plan: bool,
    /// The worker that asks, if one does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) source: Option<Arc<str>>,
}

/// The open questions of a session, oldest first.
pub(crate) type Open = Arc<[Question]>;

/// The open questions of every session. Cloning shares them.
///
/// Watchers get the whole list each time it changes, not one message per
/// question: a worker's question can be open beside the agent's, and one
/// that timed out has to go from the page too.
#[derive(Debug, Clone, Default)]
pub(crate) struct Prompts(Arc<Mutex<State>>);

#[derive(Debug, Default)]
struct State {
    last_id: u64,
    sessions: HashMap<Arc<str>, Session>,
}

#[derive(Debug)]
struct Session {
    asked: Vec<(Question, oneshot::Sender<Decision>)>,
    open: watch::Sender<Open>,
}

impl Default for Session {
    fn default() -> Self {
        Self {
            asked: Vec::new(),
            open: watch::Sender::new(Arc::default()),
        }
    }
}

impl Session {
    fn publish(&self) {
        let open = self.asked.iter().map(|(q, _)| q.clone()).collect();
        self.open.send_replace(open);
    }

    fn remove(&mut self, id: u64) -> Option<oneshot::Sender<Decision>> {
        let at = self.asked.iter().position(|(q, _)| q.id == id)?;
        let (_, answer) = self.asked.remove(at);
        self.publish();
        Some(answer)
    }
}

impl Prompts {
    /// Asks whether a tool call may run.
    pub(crate) async fn ask_call(&self, request: ApprovalRequest) -> Decision {
        self.ask(request.session_key, |id| Question {
            id,
            tool: request.tool,
            detail: request.arguments,
            is_plan: false,
            source: request.source,
        })
        .await
    }

    /// Asks whether a plan stands.
    pub(crate) async fn ask_plan(&self, proposal: PlanProposal) -> Decision {
        self.ask(proposal.session_key, |id| Question {
            id,
            tool: "exit_plan_mode".to_owned(),
            detail: proposal.plan,
            is_plan: true,
            source: None,
        })
        .await
    }

    /// Follows the open questions of `session`, from before its run
    /// starts: those open already are not reported.
    pub(crate) fn watch(&self, session: &str) -> watch::Receiver<Open> {
        let mut state = self.lock();
        // Here rather than when a watcher leaves, which nothing reports.
        state
            .sessions
            .retain(|_, s| !s.asked.is_empty() || s.open.receiver_count() > 0);
        let entry = state.sessions.entry(session.into()).or_default();
        entry.open.subscribe()
    }

    /// Answers question `id` of `session`. `false` when it is not open:
    /// answered before, timed out, or another session's.
    pub(crate) fn answer(&self, session: &str, id: u64, decision: Decision) -> bool {
        let answer = self
            .lock()
            .sessions
            .get_mut(session)
            .and_then(|s| s.remove(id));
        answer.is_some_and(|answer| answer.send(decision).is_ok())
    }

    async fn ask(&self, session: Arc<str>, question: impl FnOnce(u64) -> Question) -> Decision {
        let (answer, answered) = oneshot::channel();
        let id = {
            let mut state = self.lock();
            state.last_id += 1;
            let id = state.last_id;
            let entry = state.sessions.entry(Arc::clone(&session)).or_default();
            entry.asked.push((question(id), answer));
            entry.publish();
            id
        };
        // The run drops this future when the prompt times out or the user
        // leaves: the question goes with it.
        let _withdraw = Withdraw {
            prompts: self,
            session,
            id,
        };
        answered.await.unwrap_or(Decision::Deny)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // No critical section can stop halfway.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct Withdraw<'a> {
    prompts: &'a Prompts,
    session: Arc<str>,
    id: u64,
}

impl Drop for Withdraw<'_> {
    fn drop(&mut self) {
        if let Some(session) = self.prompts.lock().sessions.get_mut(&self.session) {
            session.remove(self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use futures_util::FutureExt as _;

    use super::*;

    fn request(session: &str) -> ApprovalRequest {
        ApprovalRequest::new("c1", "send", "{}").with_session(session)
    }

    #[test]
    fn a_question_is_answered_once_and_only_by_its_session() {
        let prompts = Prompts::default();
        let watcher = prompts.watch("a");
        let mut asked = Box::pin(prompts.ask_call(request("a")));
        assert!(asked.as_mut().now_or_never().is_none());
        let id = watcher.borrow()[0].id;
        assert!(!prompts.answer("b", id, Decision::Approve));
        assert!(prompts.answer("a", id, Decision::Approve));
        assert!(!prompts.answer("a", id, Decision::Deny));
        assert_eq!(asked.now_or_never(), Some(Decision::Approve));
        assert!(watcher.borrow().is_empty());
    }

    #[test]
    fn a_dropped_question_is_withdrawn() {
        let prompts = Prompts::default();
        let watcher = prompts.watch("a");
        let mut asked = Box::pin(prompts.ask_call(request("a")));
        assert!(asked.as_mut().now_or_never().is_none());
        assert_eq!(watcher.borrow().len(), 1);
        drop(asked);
        assert!(watcher.borrow().is_empty());
    }

    #[test]
    fn sessions_nobody_watches_are_forgotten() {
        let prompts = Prompts::default();
        drop(prompts.watch("a"));
        let _b = prompts.watch("b");
        assert_eq!(prompts.lock().sessions.len(), 1);
    }
}
