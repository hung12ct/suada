//! Scripted model turns as `OpenAI` replies, and one call to the adapter
//! against a server that plays one.

#![expect(unreachable_pub, reason = "included by test crates as a module")]

use std::fmt::Write as _;
use std::sync::LazyLock;

use futures_util::StreamExt as _;
use serde_json::{Value, json};
use suada_core::{
    Delta, GenerateRequest, LlmError, LlmProvider as _, Message, TokenUsage, ToolSpec,
};
use suada_openai::{Api, OpenAi, RetryPolicy};
use tokio::runtime::Runtime;

use crate::http::{Captured, stub};

/// One model turn.
pub struct Scripted<'a> {
    pub text: &'a str,
    /// ID, name and arguments of each call.
    pub calls: Vec<(&'a str, &'a str, &'a str)>,
    pub usage: Option<TokenUsage>,
    /// Fails the turn: at once when there is no text, else after it.
    pub error: &'a str,
}

/// The HTTP reply that carries `turn`.
pub fn reply(api: Api, turn: &Scripted<'_>) -> Value {
    let error = json!({"message": turn.error, "type": "server_error", "code": null});
    if !turn.error.is_empty() && turn.text.is_empty() {
        let body = json!({"error": error}).to_string();
        return json!({"status": 500, "headers": {"content-type": "application/json"}, "body": body});
    }
    let mut events = match api {
        Api::ChatCompletions => chat_events(turn),
        _ => responses_events(turn),
    };
    if !turn.error.is_empty() {
        // Nothing but the text, then the failure.
        events.truncate(1);
        events.push(match api {
            Api::ChatCompletions => json!({"error": error}),
            _ => json!({"type": "error", "error": error}),
        });
    }
    let mut body = String::new();
    for event in &events {
        if let (Api::Responses, Some(kind)) = (api, event["type"].as_str()) {
            writeln!(body, "event: {kind}").unwrap();
        }
        write!(body, "data: {event}\n\n").unwrap();
    }
    if api == Api::ChatCompletions && turn.error.is_empty() {
        body.push_str("data: [DONE]\n\n");
    }
    json!({"status": 200, "headers": {"content-type": "text/event-stream"}, "body": body})
}

fn chat_events(turn: &Scripted<'_>) -> Vec<Value> {
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "usage": null,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    let mut events = Vec::new();
    if !turn.text.is_empty() {
        events.push(chunk(json!({"content": turn.text}), None));
    }
    for (i, (id, name, args)) in turn.calls.iter().enumerate() {
        let call = |piece: Value| chunk(json!({"tool_calls": [piece]}), None);
        events.push(call(json!({"index": i, "id": id, "type": "function",
                                "function": {"name": name, "arguments": ""}})));
        events.push(call(json!({"index": i, "function": {"arguments": args}})));
    }
    let finish = if turn.calls.is_empty() {
        "stop"
    } else {
        "tool_calls"
    };
    events.push(chunk(json!({}), Some(finish)));
    if let Some(u) = turn.usage {
        events.push(json!({"id": "chatcmpl-1", "choices": [], "usage": {
            "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens, "cost": u.cost_usd,
            "prompt_tokens_details": {"cached_tokens": u.cache_read_tokens,
                                      "cache_write_tokens": u.cache_write_tokens}}}));
    }
    events
}

fn responses_events(turn: &Scripted<'_>) -> Vec<Value> {
    let mut events = Vec::new();
    if !turn.text.is_empty() {
        events.push(json!({"type": "response.output_text.delta", "delta": turn.text}));
        events.push(
            json!({"type": "response.output_item.done", "item": {"type": "message",
            "id": "msg_1", "role": "assistant", "phase": "final_answer",
            "content": [{"type": "output_text", "text": turn.text, "annotations": []}]}}),
        );
    }
    for (id, name, args) in &turn.calls {
        let item = |status: &str, args: &str| {
            json!({"type": "function_call", "id": format!("fc_{id}"), "call_id": id,
                   "name": name, "arguments": args, "status": status})
        };
        events.push(json!({"type": "response.output_item.added", "item": item("in_progress", "")}));
        events.push(json!({"type": "response.function_call_arguments.delta", "delta": args}));
        events.push(json!({"type": "response.output_item.done", "item": item("completed", args)}));
    }
    let usage = turn.usage.map(|u| {
        json!({"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens,
               "total_tokens": u.total_tokens, "cost": u.cost_usd,
               "input_tokens_details": {"cached_tokens": u.cache_read_tokens,
                                        "cache_write_tokens": u.cache_write_tokens}})
    });
    events.push(json!({"type": "response.completed", "response": {
        "id": "resp_1", "status": "completed", "usage": usage}}));
    events
}

/// Where exchanges run: in real time, while the calling test's clock may be
/// paused.
static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
});

/// One client for every exchange: building one loads the system's
/// certificates.
static CLIENT: LazyLock<reqwest::Client> = LazyLock::new(reqwest::Client::new);

/// Sends `req` through the adapter to a server answering `reply`, and
/// returns what the adapter streamed, without its opening narration.
///
/// The wait blocks a thread on purpose: tokio does not advance a paused
/// clock while blocking work runs, so no timer of the test fires meanwhile.
pub async fn exchange(
    api: Api,
    reply: Value,
    req: &GenerateRequest<'_>,
) -> Vec<Result<Delta, LlmError>> {
    let messages: Vec<Message> = req.messages.to_vec();
    let tools: Vec<ToolSpec> = req.tools.to_vec();
    let output = req.structured_output.cloned();
    let (choice, budget) = (
        req.tool_choice == suada_core::ToolChoice::None,
        req.thinking_budget,
    );
    let call = async move {
        let (url, log) = stub(vec![reply]).await;
        let llm = OpenAi::builder()
            .api_key("test-key")
            .base_url(format!("{url}/v1"))
            .api(api)
            // The agent's retries are under test, not the adapter's.
            .retry(RetryPolicy::NONE)
            .http_client(CLIENT.clone())
            .build()
            .unwrap();
        let mut req = GenerateRequest::new(&messages).with_tools(&tools);
        if choice {
            req = req.with_tool_choice(suada_core::ToolChoice::None);
        }
        if let Some(output) = &output {
            req = req.with_structured_output(output);
        }
        req.thinking_budget = budget;
        let mut items: Vec<_> = llm.stream(&req).collect().await;
        let narration = items.remove(0).unwrap();
        assert_eq!(narration, Delta::Thought("Analyzing with OpenAI...".into()));
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 1, "one request per call");
        check_request(api, &log[0]);
        items
    };
    tokio::task::spawn_blocking(|| RUNTIME.block_on(call))
        .await
        .unwrap()
}

/// Panics on what the API answers with a 400: a tool call without a result
/// right after its turn, or a result without its call.
fn check_request(api: Api, sent: &Captured) {
    assert_eq!(sent.method, "POST");
    let key = ("authorization".to_owned(), "Bearer test-key".to_owned());
    assert!(sent.headers.contains(&key));
    let (path, list) = match api {
        Api::ChatCompletions => ("/v1/chat/completions", "messages"),
        _ => ("/v1/responses", "input"),
    };
    assert_eq!(sent.path, path);
    let mut open: Vec<&str> = Vec::new();
    for item in sent.body[list].as_array().unwrap() {
        let answers = match api {
            Api::ChatCompletions => item["tool_call_id"].as_str(),
            _ if item["type"] == "function_call_output" => item["call_id"].as_str(),
            _ => None,
        };
        if let Some(id) = answers {
            let at = open.iter().position(|o| *o == id);
            open.remove(at.unwrap_or_else(|| panic!("result {id} answers no call: {item}")));
            continue;
        }
        if item["type"] == "function_call" {
            open.push(item["call_id"].as_str().unwrap());
            continue;
        }
        assert!(open.is_empty(), "calls {open:?} unanswered before {item}");
        let calls = item["tool_calls"].as_array().into_iter().flatten();
        open.extend(calls.map(|c| c["id"].as_str().unwrap()));
    }
    assert!(open.is_empty(), "calls {open:?} never answered");
}
