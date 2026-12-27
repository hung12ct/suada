//! Human approval: [`Approver`] answers tool calls that need it,
//! [`PlanApprover`] answers the plan of a session in plan mode.

use std::future::Future;
use std::sync::Arc;

use suada_core::BoxFuture;

/// A human's answer to an approval request.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Decision {
    /// Go ahead.
    Approve,
    /// Do not.
    Deny,
    /// The call's result, in the person's words: the tool does not run. It
    /// makes a tool that asks the user something: register one that
    /// [requires confirmation](suada_tools::ToolDescriptor::requires_confirmation)
    /// and answer its calls with this. The
    /// [`ToolResultHook`](crate::ToolResultHook)s see the text as they do
    /// any result.
    ///
    /// On a [plan](PlanApprover), the text is what the model reads back;
    /// the plan is not approved, and plan mode stays on.
    Answer(String),
}

impl Decision {
    /// [`Approve`](Self::Approve) for `true`, [`Deny`](Self::Deny) for
    /// `false`: for answers that arrive as a yes or no.
    pub const fn from_approved(approved: bool) -> Self {
        if approved { Self::Approve } else { Self::Deny }
    }
}

/// A tool call waiting for approval.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ApprovalRequest {
    /// Names the call: from
    /// [`pending_approvals`](crate::Agent::pending_approvals), the key to
    /// answer it with in [`Agent::resume`](crate::Agent::resume); handed to
    /// an [`Approver`], the model's ID for it.
    pub id: String,
    /// The tool's name.
    pub tool: String,
    /// The arguments, as JSON text, with
    /// [`<output_of:>`](crate::AgentBuilder::tool_chaining_hint)
    /// references resolved.
    pub arguments: String,
    /// The worker chain asking, outermost first (`subagent:a>subagent:b`),
    /// when a [`SubAgent`](crate::SubAgent) or a background worker
    /// (`async:<name>`) asks, through its own approver or its caller's;
    /// `None` for a call of the agent the user talks to.
    pub source: Option<Arc<str>>,
    /// The session the user is on, a worker's caller's for a worker: where
    /// an approver that serves many users sends the question.
    pub session_key: Arc<str>,
}

impl ApprovalRequest {
    /// A request for call `id` of `tool` with `arguments` (JSON text): what
    /// the agent hands an [`Approver`], and what a host builds to test one.
    pub fn new(
        id: impl Into<String>,
        tool: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            tool: tool.into(),
            arguments: arguments.into(),
            source: None,
            session_key: Arc::default(),
        }
    }

    /// Sets the [`source`](Self::source).
    #[must_use]
    pub fn with_source(mut self, source: impl Into<Arc<str>>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Sets the [`session_key`](Self::session_key).
    #[must_use]
    pub fn with_session(mut self, key: impl Into<Arc<str>>) -> Self {
        self.session_key = key.into();
        self
    }
}

/// Answers tool calls that need approval while the run waits; see
/// [`AgentBuilder::approver`](crate::AgentBuilder::approver).
///
/// Implemented for closures returning a future:
///
/// ```
/// use suada_agent::{ApprovalRequest, Decision};
///
/// let approver = |request: ApprovalRequest| async move {
///     Decision::from_approved(request.tool != "drop_table")
/// };
/// # let _: &dyn suada_agent::Approver = &approver;
/// ```
pub trait Approver: Send + Sync {
    /// The decision on `request`. Dropping the future (the run was
    /// cancelled, or the approval timeout passed) withdraws the request.
    fn approve(&self, request: ApprovalRequest) -> BoxFuture<'_, Decision>;
}

impl<F, Fut> Approver for F
where
    F: Fn(ApprovalRequest) -> Fut + Send + Sync,
    Fut: Future<Output = Decision> + Send + 'static,
{
    fn approve(&self, request: ApprovalRequest) -> BoxFuture<'_, Decision> {
        Box::pin(self(request))
    }
}

impl<T: Approver + ?Sized> Approver for Arc<T> {
    fn approve(&self, request: ApprovalRequest) -> BoxFuture<'_, Decision> {
        (**self).approve(request)
    }
}

/// A plan the model proposed in plan mode.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanProposal {
    /// The plan text: the call's `plan` argument, or empty when it has
    /// none (a host's own `exit_plan_mode` tool with another schema).
    pub plan: String,
    /// The call's arguments as JSON text, for structured plans.
    pub arguments: String,
    /// The session whose plan it is.
    pub session_key: Arc<str>,
}

impl PlanProposal {
    /// A proposal of `plan`, from a call with `arguments` (JSON text).
    pub fn new(plan: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            plan: plan.into(),
            arguments: arguments.into(),
            session_key: Arc::default(),
        }
    }

    /// Sets the [`session_key`](Self::session_key).
    #[must_use]
    pub fn with_session(mut self, key: impl Into<Arc<str>>) -> Self {
        self.session_key = key.into();
        self
    }
}

/// Answers the plan a session in plan mode proposes; see
/// [`AgentBuilder::plan_approver`](crate::AgentBuilder::plan_approver).
/// Implemented for closures returning a future, like [`Approver`].
pub trait PlanApprover: Send + Sync {
    /// The decision on `proposal`. Dropping the future withdraws it.
    fn review(&self, proposal: PlanProposal) -> BoxFuture<'_, Decision>;
}

impl<F, Fut> PlanApprover for F
where
    F: Fn(PlanProposal) -> Fut + Send + Sync,
    Fut: Future<Output = Decision> + Send + 'static,
{
    fn review(&self, proposal: PlanProposal) -> BoxFuture<'_, Decision> {
        Box::pin(self(proposal))
    }
}

impl<T: PlanApprover + ?Sized> PlanApprover for Arc<T> {
    fn review(&self, proposal: PlanProposal) -> BoxFuture<'_, Decision> {
        (**self).review(proposal)
    }
}
