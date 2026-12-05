//! One run: load the session, alternate model calls and tool calls until a
//! final answer or the iteration cap, saving after every step.
//!
//! Each step is its own `async fn` on [`Turn`]; the loop in
//! [`Turn::iterate`] sequences them. Cancellation is a drop: the history
//! lives in the run's future and is saved whole after each step, so any
//! await point leaves the stored session at the last completed step.

use futures_util::StreamExt as _;
use serde_json::value::RawValue;
use suada_core::event::{
    ActionRequiredEvent, ContentEvent, DoneEvent, LimitExhaustedEvent, LimitKind,
    MaxItersReachedEvent, SessionCreatedEvent, ThoughtEvent, ToolCallEvent, UsageEvent,
};
use suada_core::{
    Delta, GenerateRequest, LlmResult, Message, Role, ToolCall, patch_dangling_tool_calls,
};
use suada_tools::{ToolCx, ToolError};

use crate::agent::Inner;
use crate::error::AgentError;
use crate::sink::Sink;
use crate::text;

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

    /// Alternates model and tool calls until an answer or the cap.
    async fn iterate(&mut self, history: &mut Vec<Message>) -> Result<(), AgentError> {
        let limit = self.inner.max_iters.get();
        for iteration in 0..limit {
            let reply = self.call_model(history, iteration).await?;
            if reply.tool_calls.is_empty() {
                return self.finish(history, reply).await;
            }
            self.run_tools(history, reply).await?;
        }
        self.sink.emit(MaxItersReachedEvent { limit }.into()).await;
        let used = u64::from(limit);
        let cap = LimitExhaustedEvent::new(LimitKind::MaxIters, used, used);
        self.sink.emit(cap.into()).await;
        Err(AgentError::MaxIterations { limit })
    }

    /// One model call. Near the cap, the request carries the soft-landing
    /// hint; it rides on `history` only for the call and is never saved.
    async fn call_model(
        &mut self,
        history: &mut Vec<Message>,
        iteration: u32,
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
        if landing {
            history.push(Message::system(text::SOFT_LANDING_HINT));
        }
        let reply = self.stream_reply(history).await;
        if landing {
            history.pop();
        }
        reply
    }

    /// Streams one response, forwarding text and thoughts as they arrive.
    /// Usage is reported even when the call fails: those tokens were billed.
    async fn stream_reply(&mut self, messages: &[Message]) -> Result<LlmResult, AgentError> {
        let inner = self.inner;
        let req = GenerateRequest::new(messages).with_tools(inner.tools.specs());
        let mut stream = inner.llm.stream(&req);
        let mut reply = LlmResult::default();
        let mut failure = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(Delta::Text(text)) => {
                    reply.content.push_str(&text);
                    self.sink.emit(ContentEvent { text }.into()).await;
                }
                Ok(Delta::Thought(message)) => {
                    self.sink.emit(ThoughtEvent { message }.into()).await;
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

    /// Records the model's tool request, saves it, then runs each call in
    /// order and saves after each result. Saving per call means a run cut
    /// off mid-turn keeps the results of the calls that did run: only the
    /// unfinished ones are later answered as interrupted, so the model is
    /// not invited to repeat side effects that already happened.
    async fn run_tools(
        &mut self,
        history: &mut Vec<Message>,
        reply: LlmResult,
    ) -> Result<(), AgentError> {
        let request = history.len();
        history.push(reply.into_message());
        self.save(history).await?;
        let mut next = 0;
        while let Some(call) = history.get(request).and_then(|m| m.tool_calls.get(next)) {
            let result = self.run_tool(call).await;
            history.push(result);
            self.save(history).await?;
            next += 1;
        }
        Ok(())
    }

    /// Runs one call and returns its result message. Every failure becomes
    /// an error result the model reads; none ends the run.
    async fn run_tool(&mut self, call: &ToolCall) -> Message {
        let Some(tool) = self.inner.tools.get(&call.name) else {
            let message = text::tool_not_found(&call.name);
            self.sink
                .emit(
                    ThoughtEvent {
                        message: message.clone(),
                    }
                    .into(),
                )
                .await;
            return Message::tool_error(call.id.clone(), message);
        };
        let descriptor = tool.descriptor();
        if descriptor.requires_confirmation {
            return self.refuse_unconfirmed(call).await;
        }

        let correlation_id = new_correlation_id();
        let announce = ToolCallEvent {
            id: correlation_id.clone(),
            name: call.name.clone(),
            args: call.arguments.clone(),
            reused: false,
        };
        self.sink.emit(announce.into()).await;

        let mut cx = ToolCx::new(correlation_id.as_str());
        if let Some(progress) = self.sink.progress(&call.name) {
            cx = cx.with_progress(progress);
        }
        let outcome = match parse_arguments(&call.arguments) {
            Ok(args) => tool.call(args, &cx).await,
            Err(err) => Err(err),
        };
        let mut result = match outcome {
            Ok(output) if descriptor.inline => {
                let text = format!("\n\n{}\n\n", output.text);
                self.sink.emit(ContentEvent { text }.into()).await;
                let mut msg = Message::tool_result(call.id.clone(), output.text);
                msg.is_inline_result = true;
                msg
            }
            Ok(output) => Message::tool_result(call.id.clone(), output.text),
            Err(err) => {
                Message::tool_error(call.id.clone(), text::tool_error_hint(&call.name, &err))
            }
        };
        result.correlation_id = Some(correlation_id);
        result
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

/// The arguments as a JSON value. Empty text means no arguments: some
/// providers stream `""` for a parameterless call. A parse error is shown
/// to the model in full, since it is the model's to fix.
fn parse_arguments(arguments: &str) -> Result<&RawValue, ToolError> {
    let text = if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    };
    serde_json::from_str(text)
        .map_err(|err| ToolError::user(format!("arguments are not valid JSON: {err}")))
}

/// A per-dispatch correlation ID: 16 hex digits, unique even when a
/// provider reuses call IDs.
fn new_correlation_id() -> String {
    format!("{:016x}", fastrand::u64(..))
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

    #[test]
    fn empty_arguments_read_as_an_empty_object() {
        assert_eq!(parse_arguments(" ").unwrap().get(), "{}");
        assert_eq!(parse_arguments(r#"{"a":1}"#).unwrap().get(), r#"{"a":1}"#);
        let err = parse_arguments("{oops").unwrap_err();
        assert_eq!(
            err.to_string(),
            "arguments are not valid JSON: key must be a string at line 1 column 2"
        );
    }

    #[test]
    fn correlation_ids_are_sixteen_hex_digits() {
        let id = new_correlation_id();
        assert_eq!(id.len(), 16);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    }
}
