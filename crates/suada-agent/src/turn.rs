//! One run: load the session, alternate model calls and tool calls until a
//! final answer or the iteration cap, saving after every step.
//!
//! Each step is its own `async fn` on [`Turn`]; the loop in
//! [`Turn::iterate`] sequences them, and [`wave`] runs a turn's tool calls.
//! Cancellation is a drop: the history lives in the run's future and is
//! saved whole after each step, so any await point leaves the stored
//! session at the last completed step.

mod wave;

use std::num::NonZeroU32;

use suada_core::event::{
    ActionRequiredEvent, ContentEvent, DoneEvent, LimitExhaustedEvent, LimitKind,
    MaxItersReachedEvent, SessionCreatedEvent, ThoughtEvent, ToolCallReadyEvent, UsageEvent,
};
use suada_core::{
    Delta, GenerateRequest, LlmResult, Message, Role, ToolCall, ToolChoice,
    patch_dangling_tool_calls,
};

use crate::agent::Inner;
use crate::error::AgentError;
use crate::sink::Sink;
use crate::text;
use wave::Dispatch;

/// The state one run threads through its steps.
pub(crate) struct Turn<'a, S> {
    inner: &'a Inner,
    key: &'a str,
    sink: &'a mut S,
}

impl<'a, S: Sink> Turn<'a, S> {
    pub(crate) const fn new(inner: &'a Inner, key: &'a str, sink: &'a mut S) -> Self {
        Self { inner, key, sink }
    }

    /// Runs `input` to a final answer.
    pub(crate) async fn run(&mut self, input: Message) -> Result<(), AgentError> {
        let mut history = self.start(input).await?;
        self.iterate(&mut history).await
    }

    /// Loads the session, repairs an interrupted tool turn, appends `input`
    /// and saves.
    async fn start(&mut self, input: Message) -> Result<Vec<Message>, AgentError> {
        let mut history = self
            .inner
            .sessions
            .history(self.key)
            .await
            .map_err(AgentError::LoadHistory)?;
        if is_fresh(&history) {
            let session_key = self.key.to_owned();
            self.sink
                .emit(SessionCreatedEvent { session_key }.into())
                .await;
        }
        history.push(input);
        patch_dangling_tool_calls(&mut history);
        self.save(&history).await?;
        Ok(history)
    }

    /// Alternates model and tool calls until an answer or a cap. Once the
    /// run's tool calls reach the per-run cap, the next call is the last:
    /// the model must answer from what it has, without tools.
    async fn iterate(&mut self, history: &mut Vec<Message>) -> Result<(), AgentError> {
        let limit = self.inner.max_iters.get();
        let mut tool_calls: u32 = 0;
        // The per-run cap, once the run's tool calls have reached it.
        let mut spent: Option<u32> = None;
        for iteration in 0..limit {
            let choice = if spent.is_some() {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            };
            let mut dispatch = Dispatch::default();
            let reply = self
                .call_model(history, iteration, choice, &mut dispatch)
                .await?;
            if let Some(cap) = spent {
                return self
                    .finish_without_tools(history, reply, tool_calls, cap)
                    .await;
            }
            if reply.tool_calls.is_empty() {
                return self.finish(history, reply).await;
            }
            let ran = self.run_tools(history, reply, &mut dispatch).await?;
            tool_calls = tool_calls.saturating_add(u32::try_from(ran).unwrap_or(u32::MAX));
            spent = self
                .tool_budget_spent(tool_calls, iteration + 1 < limit)
                .await;
        }
        if let Some(cap) = spent {
            // The cap and the last iteration came together: no call is
            // left to answer in.
            return Err(AgentError::ToolCallsExhausted {
                used: tool_calls,
                limit: cap,
            });
        }
        self.sink.emit(MaxItersReachedEvent { limit }.into()).await;
        let used = u64::from(limit);
        let cap = LimitExhaustedEvent::new(LimitKind::MaxIters, used, used);
        self.sink.emit(cap.into()).await;
        Err(AgentError::MaxIterations { limit })
    }

    /// The per-run cap if the run's tool calls have reached it. Checked
    /// after a turn's wave, so the turn that crosses it runs whole.
    /// Announces the cap, and the closing call when one is left.
    async fn tool_budget_spent(&mut self, used: u32, call_left: bool) -> Option<u32> {
        let limit = self.inner.limits.per_run.map(NonZeroU32::get)?;
        if used < limit {
            return None;
        }
        let cap = LimitExhaustedEvent::new(
            LimitKind::MaxToolCallsPerSession,
            u64::from(limit),
            u64::from(used),
        );
        self.sink.emit(cap.into()).await;
        if call_left {
            let message = text::TOOL_BUDGET_NOTICE.to_owned();
            self.sink.emit(ThoughtEvent { message }.into()).await;
        }
        Some(limit)
    }

    /// Accepts the answer of the closing call only if it is one: text, and
    /// no tool call. A provider that ignored the no-tools request, or an
    /// empty reply, ends the run instead of storing something that is not
    /// an answer (the calls could not run, and would leave the turn open).
    async fn finish_without_tools(
        &mut self,
        history: &mut Vec<Message>,
        reply: LlmResult,
        used: u32,
        limit: u32,
    ) -> Result<(), AgentError> {
        if !reply.tool_calls.is_empty() || reply.content.trim().is_empty() {
            tracing::warn!(
                tool_calls = reply.tool_calls.len(),
                "agent: the closing call after the tool-call cap gave no usable answer"
            );
            return Err(AgentError::ToolCallsExhausted { used, limit });
        }
        self.finish(history, reply).await
    }

    /// One model call. Near the iteration cap the request carries the
    /// soft-landing hint, and a call that may not use tools carries the
    /// tool-budget hint; hints ride on `history` only for the call and are
    /// never saved.
    async fn call_model(
        &mut self,
        history: &mut Vec<Message>,
        iteration: u32,
        choice: ToolChoice,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<LlmResult, AgentError> {
        let landing_from = self
            .inner
            .max_iters
            .get()
            .saturating_sub(text::SOFT_LANDING_MARGIN);
        // Announced when the landing starts. Go announces at `MaxIters-2`
        // only, so a cap of 1 sends the hint unannounced.
        if iteration == landing_from {
            let message = text::SOFT_LANDING_NOTICE.to_owned();
            self.sink.emit(ThoughtEvent { message }.into()).await;
        }
        let landing = iteration >= landing_from
            && !history
                .iter()
                .any(|m| m.role == Role::System && text::is_soft_landing(&m.content));
        let hints = history.len();
        if landing {
            history.push(Message::system(text::SOFT_LANDING_HINT));
        }
        if choice == ToolChoice::None {
            history.push(Message::system(text::TOOL_BUDGET_HINT));
        }
        let reply = self.stream_reply(history, choice, dispatch).await;
        history.truncate(hints);
        reply
    }

    /// Streams one response, forwarding text and thoughts as they arrive
    /// and announcing each tool call as it completes (starting it early
    /// when speculation is on). Calls the request forbade are kept for the
    /// caller to reject, never announced or started. Usage is reported even
    /// when the call fails: those tokens were billed.
    async fn stream_reply(
        &mut self,
        messages: &[Message],
        choice: ToolChoice,
        dispatch: &mut Dispatch<'a>,
    ) -> Result<LlmResult, AgentError> {
        let inner = self.inner;
        let req = GenerateRequest::new(messages)
            .with_tools(inner.tools.specs())
            .with_tool_choice(choice);
        let mut stream = inner.llm.stream(&req);
        let mut reply = LlmResult::default();
        let mut failure = None;
        while let Some(item) = dispatch.next_delta(&mut stream).await {
            match item {
                Ok(Delta::Text(text)) => {
                    reply.content.push_str(&text);
                    self.sink.emit(ContentEvent { text }.into()).await;
                }
                Ok(Delta::Thought(message)) => {
                    self.sink.emit(ThoughtEvent { message }.into()).await;
                }
                Ok(Delta::ToolCall(call)) if choice == ToolChoice::None => {
                    reply.tool_calls.push(call);
                }
                Ok(Delta::ToolCall(call)) => {
                    let ready = ToolCallReadyEvent {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        args: call.arguments.clone(),
                    };
                    self.sink.emit(ready.into()).await;
                    self.speculate(dispatch, reply.tool_calls.len(), &call);
                    reply.tool_calls.push(call);
                }
                Ok(delta) => reply.extend([delta]),
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            }
        }
        drop(stream);
        let usage = reply.usage;
        if usage.total_tokens > 0 || usage.cost_usd > 0.0 {
            self.sink.emit(UsageEvent { usage }.into()).await;
        }
        match failure {
            Some(err) => Err(AgentError::Llm(err)),
            None => Ok(reply),
        }
    }

    /// Records the final answer and ends the run.
    async fn finish(
        &mut self,
        history: &mut Vec<Message>,
        reply: LlmResult,
    ) -> Result<(), AgentError> {
        history.push(reply.into_message());
        self.save(history).await?;
        self.sink.emit(DoneEvent {}.into()).await;
        Ok(())
    }

    /// The approval gate with nothing to approve: fail closed and tell the
    /// model it was a configuration gap, not a refusal.
    async fn refuse_unconfirmed(&mut self, call: &ToolCall) -> Message {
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
        let message = text::CONFIRMATION_NOTICE.to_owned();
        self.sink.emit(ThoughtEvent { message }.into()).await;
        let action = ActionRequiredEvent {
            id: Some(call.id.clone()),
            tool: call.name.clone(),
            args: call.arguments.clone(),
        };
        self.sink.emit(action.into()).await;
        Message::tool_error(call.id.clone(), text::confirmation_unconfigured(&call.name))
    }

    async fn save(&self, history: &[Message]) -> Result<(), AgentError> {
        self.inner
            .sessions
            .save_history(self.key, history)
            .await
            .map_err(AgentError::SaveHistory)
    }
}

/// A session never written to: empty, or only the system prompt a backend
/// seeds.
fn is_fresh(history: &[Message]) -> bool {
    match history {
        [] => true,
        [only] => only.role == Role::System,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_means_empty_or_system_only() {
        assert!(is_fresh(&[]));
        assert!(is_fresh(&[Message::system("s")]));
        assert!(!is_fresh(&[Message::user("u")]));
        assert!(!is_fresh(&[Message::system("s"), Message::user("u")]));
    }
}
