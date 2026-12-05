//! Repairs for stored histories that providers would reject.

use crate::message::{Message, Role};

/// The result recorded for a tool call that never got one, because the run
/// that made it was cut off before the tool finished.
pub const INTERRUPTED_TOOL_RESULT: &str =
    "[System] Tool call cancelled due to system interruption.";

/// Answers every tool call that has no result, so providers accept the
/// history: each assistant tool call must be answered before the next user
/// or assistant message.
///
/// A missing result is added as an error ([`INTERRUPTED_TOOL_RESULT`]) after
/// the results the turn does have, in call order. Returns how many were
/// added; a history that needs nothing is left untouched and costs one scan.
///
/// The loop runs this on every history it loads. Call it yourself before
/// sending a stored history to a provider outside the loop (titling,
/// summaries).
///
/// ```
/// use suada_core::{Message, ToolCall, patch_dangling_tool_calls};
///
/// let mut history = vec![
///     Message::user("look up a"),
///     Message::assistant_tool_calls("", vec![ToolCall::new("c1", "lookup", "{}")]),
///     Message::user("never mind"),
/// ];
/// assert_eq!(patch_dangling_tool_calls(&mut history), 1);
/// assert_eq!(history[2].tool_call_id.as_deref(), Some("c1"));
/// ```
pub fn patch_dangling_tool_calls(history: &mut Vec<Message>) -> usize {
    let missing = unanswered_calls(history);
    if missing.is_empty() {
        return 0;
    }
    let added = missing.len();
    let old = std::mem::take(history);
    history.reserve_exact(old.len() + added);
    let mut missing = missing.into_iter().peekable();
    for (index, msg) in old.into_iter().enumerate() {
        while let Some((_, id)) = missing.next_if(|(at, _)| *at == index) {
            history.push(Message::tool_error(id, INTERRUPTED_TOOL_RESULT));
        }
        history.push(msg);
    }
    history.extend(missing.map(|(_, id)| Message::tool_error(id, INTERRUPTED_TOOL_RESULT)));
    added
}

/// Every unanswered call as `(index to insert its result at, call ID)`, in
/// history order. A turn's results are the tool messages between it and
/// the next user or assistant message.
fn unanswered_calls(history: &[Message]) -> Vec<(usize, String)> {
    let mut missing = Vec::new();
    let mut i = 0;
    while let Some(msg) = history.get(i) {
        i += 1;
        if msg.role != Role::Assistant || msg.tool_calls.is_empty() {
            continue;
        }
        let rest = history.get(i..).unwrap_or_default();
        let end = rest
            .iter()
            .position(|m| matches!(m.role, Role::User | Role::Assistant))
            .map_or(history.len(), |p| i + p);
        let results = history.get(i..end).unwrap_or_default();
        for (k, call) in msg.tool_calls.iter().enumerate() {
            // A provider may reuse an ID within a turn: the n-th call with
            // it is answered by the n-th result for it.
            let nth = msg.tool_calls.get(..k).map_or(0, |before| {
                before.iter().filter(|c| c.id == call.id).count()
            });
            let results_for = results
                .iter()
                .filter(|m| {
                    m.role == Role::Tool && m.tool_call_id.as_deref() == Some(call.id.as_str())
                })
                .count();
            if results_for <= nth {
                missing.push((end, call.id.clone()));
            }
        }
        i = end;
    }
    missing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::ToolCall;

    fn calls(ids: &[&str]) -> Message {
        Message::assistant_tool_calls(
            "",
            ids.iter().map(|id| ToolCall::new(*id, "t", "{}")).collect(),
        )
    }

    fn shape(history: &[Message]) -> Vec<String> {
        history
            .iter()
            .map(|m| match (m.role, &m.tool_call_id) {
                (Role::Tool, Some(id)) if m.content == INTERRUPTED_TOOL_RESULT => {
                    format!("patched:{id}")
                }
                (Role::Tool, Some(id)) => format!("tool:{id}"),
                (role, _) => role.to_string(),
            })
            .collect()
    }

    #[test]
    fn a_reused_id_needs_a_result_per_call() {
        let mut history = vec![
            Message::user("u"),
            calls(&["x", "x", "y"]),
            Message::tool_result("x", "r"),
            Message::tool_result("y", "r"),
        ];
        assert_eq!(patch_dangling_tool_calls(&mut history), 1);
        assert_eq!(
            shape(&history),
            ["user", "assistant", "tool:x", "tool:y", "patched:x"]
        );
    }

    #[test]
    fn healthy_history_is_untouched() {
        let mut history = vec![
            Message::user("u"),
            calls(&["a"]),
            Message::tool_result("a", "ok"),
            Message::assistant("done"),
        ];
        let before = history.clone();
        assert_eq!(patch_dangling_tool_calls(&mut history), 0);
        assert_eq!(history, before);
    }

    #[test]
    fn missing_results_follow_existing_ones_in_call_order() {
        let mut history = vec![
            Message::user("u"),
            calls(&["a", "b", "c"]),
            Message::tool_result("b", "ok"),
            Message::user("next"),
            calls(&["d"]),
        ];
        assert_eq!(patch_dangling_tool_calls(&mut history), 3);
        assert_eq!(
            shape(&history),
            [
                "user",
                "assistant",
                "tool:b",
                "patched:a",
                "patched:c",
                "user",
                "assistant",
                "patched:d"
            ]
        );
        assert!(
            history
                .iter()
                .filter(|m| m.role == Role::Tool)
                .all(|m| { m.content != INTERRUPTED_TOOL_RESULT || m.is_error })
        );
    }

    #[test]
    fn system_messages_inside_a_result_block_are_kept() {
        let mut history = vec![
            calls(&["a"]),
            Message::system("note"),
            Message::assistant("done"),
        ];
        assert_eq!(patch_dangling_tool_calls(&mut history), 1);
        assert_eq!(
            shape(&history),
            ["assistant", "system", "patched:a", "assistant"]
        );
    }
}
