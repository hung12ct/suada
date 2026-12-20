//! Phase 7 gate: an MCP server's tools are adapted, and their results read,
//! as by the Go reference; and a real server answers over stdio and HTTP.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_agent::{Agent, ApprovalRequest, Decision};
use suada_conformance::mcp_server::Calculator;
use suada_conformance::{fixtures_root, load_dir};
use suada_core::{Message, Role, SessionManager as _, ToolCall};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_mcp::rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use suada_mcp::{Client, Limits, Session};
use suada_tools::{Registry, Tool, ToolCx, ToolError, ToolErrorKind, ToolOutput};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader, DuplexStream};

// --- fixture ----------------------------------------------------------------

#[derive(Deserialize)]
struct Adapter {
    prefix: String,
    max_result_bytes: usize,
    max_definition_bytes: usize,
    listed: Value,
    tools: Vec<WantTool>,
    skipped: usize,
    calls: Vec<Call>,
}

#[derive(Deserialize)]
struct WantTool {
    name: String,
    description: String,
    parameters: Value,
    requires_confirmation: bool,
    label: String,
}

#[derive(Deserialize, Clone)]
struct Call {
    name: String,
    args: String,
    received: Option<Value>,
    result: Option<Value>,
    #[serde(default)]
    error_code: i64,
    #[serde(default)]
    error_text: String,
    #[serde(default)]
    want_text: String,
    #[serde(default)]
    want_rich: bool,
    want_error: Option<String>,
    want_class: Option<String>,
}

/// A server that lists `listed` and answers each call with the next of
/// `calls`, checking the arguments it gets.
fn scripted(listed: Value, calls: &[Call]) -> DuplexStream {
    let (client, server) = tokio::io::duplex(1 << 16);
    let mut calls: VecDeque<Call> = calls
        .iter()
        .filter(|c| c.received.is_some())
        .cloned()
        .collect();
    tokio::spawn(async move {
        let (read, mut write) = tokio::io::split(server);
        let mut lines = BufReader::new(read).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let message: Value = serde_json::from_str(&line).unwrap();
            let (key, body) = match message["method"].as_str() {
                Some("initialize") => (
                    "result",
                    json!({
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fixture", "version": "v1"},
                    }),
                ),
                Some("tools/list") => ("result", json!({"tools": listed})),
                Some("tools/call") => {
                    let call = calls.pop_front().unwrap();
                    assert_eq!(message["params"]["name"], "echo", "{}", call.name);
                    let received = call.received.as_ref().unwrap();
                    assert_eq!(&message["params"]["arguments"], received, "{}", call.name);
                    match call.result {
                        Some(result) => ("result", result),
                        None => (
                            "error",
                            json!({"code": call.error_code, "message": call.error_text}),
                        ),
                    }
                }
                _ => continue,
            };
            let reply = json!({"jsonrpc": "2.0", "id": message["id"], key: body});
            write
                .write_all(format!("{reply}\n").as_bytes())
                .await
                .unwrap();
        }
    });
    client
}

async fn call(tool: &dyn Tool, args: &str) -> Result<ToolOutput, ToolError> {
    let args = RawValue::from_string(args.to_owned()).unwrap();
    tool.call(&args, &ToolCx::new("c1")).await
}

#[tokio::test]
async fn tools_and_results_read_as_in_go() {
    let fixture = load_dir(&fixtures_root().join("mcp"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == "mcp.adapter")
        .unwrap_or_else(|| panic!("no mcp.adapter fixture; run the Go harness"));
    let want: Adapter = serde_json::from_value(fixture.payload).unwrap();
    assert!(want.calls.len() >= 12);

    let limits = Limits::default()
        .with_max_result_bytes(want.max_result_bytes)
        .with_max_definition_bytes(want.max_definition_bytes);
    let client = Client::new().with_prefix(want.prefix).with_limits(limits);
    let transport = scripted(want.listed, &want.calls);
    let listing = client.connect(transport).await.unwrap().tools().await;
    let listing = listing.unwrap();

    assert_eq!(listing.skipped.len(), want.skipped, "{listing:?}");
    assert_eq!(listing.tools.len(), want.tools.len(), "{listing:?}");
    for (got, want) in listing.tools.iter().zip(&want.tools) {
        let got = got.descriptor();
        assert_eq!(got.name, want.name);
        assert_eq!(got.description, want.description);
        assert_eq!(got.parameters.to_value(), want.parameters, "{}", want.name);
        assert_eq!(got.requires_confirmation, want.requires_confirmation);
        assert_eq!(got.display.label, want.label);
    }

    let echo = &listing.tools[0];
    for case in &want.calls {
        match (call(echo, &case.args).await, &case.want_error) {
            (Ok(got), None) => {
                assert_eq!(got.text, case.want_text, "{}", case.name);
                assert_eq!(got.structured.is_some(), case.want_rich, "{}", case.name);
            }
            (Err(got), Some(want)) => {
                // Go appends its error class to the text; Rust has a field.
                let want = want
                    .strip_prefix("mcptools: ")
                    .unwrap()
                    .trim_end_matches(": tools: user error")
                    .trim_end_matches(": tools: permanent error");
                assert_eq!(got.message(), format!("mcp: {want}"), "{}", case.name);
                let class = match got.kind() {
                    ToolErrorKind::User => "user",
                    ToolErrorKind::Permanent => "permanent",
                    _ => "other",
                };
                assert_eq!(Some(class), case.want_class.as_deref(), "{}", case.name);
            }
            (got, want) => panic!("{}: got {got:?}, want {want:?}", case.name),
        }
    }
}

// --- real server ------------------------------------------------------------

async fn over_stdio() -> Session {
    let command = tokio::process::Command::new(env!("CARGO_BIN_EXE_mcp-calculator"));
    let transport = TokioChildProcess::new(command).unwrap();
    Client::new()
        .with_prefix("calc_")
        .connect(transport)
        .await
        .unwrap()
}

async fn registry(session: &Session) -> Registry {
    let mut builder = Registry::builder();
    let skipped = session.register_into(&mut builder).await.unwrap();
    assert_eq!(skipped, []);
    builder.build().unwrap()
}

#[tokio::test]
async fn an_agent_calls_a_child_process_server_once_approved() {
    let session = over_stdio().await;
    let info = session.server_info().unwrap();
    assert_eq!(info.instructions.as_deref(), Some("Use add for sums."));
    for decision in [Decision::Approve, Decision::Deny] {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&asked);
        let llm = Arc::new(ScriptedProvider::new([
            Turn::tool_calls([ToolCall::new("call_1", "calc_add", r#"{"a":2,"b":40}"#)]),
            Turn::text("done"),
        ]));
        let sessions = Arc::new(InMemorySessions::new());
        let agent = Agent::builder(llm, sessions.clone())
            .tools(registry(&session).await)
            .approver(move |request: ApprovalRequest| {
                log.lock().unwrap().push(request.tool);
                async move { decision }
            })
            .build();
        agent.answer("s", Message::user("2 + 40?")).await.unwrap();
        assert_eq!(*asked.lock().unwrap(), ["calc_add"]);
        let history = sessions.history("s").await.unwrap();
        let result = history.iter().find(|m| m.role == Role::Tool).unwrap();
        assert_eq!(result.content == "42", decision == Decision::Approve);
        assert_eq!(result.is_error, decision == Decision::Deny);
    }
    session.close().await.unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn closing_ends_the_child_process() {
    let session = over_stdio().await;
    let pid = call(&**registry(&session).await.get("calc_pid").unwrap(), "{}")
        .await
        .unwrap()
        .text;
    let alive = |pid: &str| {
        let status = std::process::Command::new("kill")
            .args(["-0", pid])
            .stderr(std::process::Stdio::null())
            .status();
        status.unwrap().success()
    };
    assert!(alive(&pid));
    session.close().await.unwrap();
    assert!(!alive(&pid));
}

#[tokio::test]
async fn a_server_is_reached_over_http() {
    let service = StreamableHttpService::new(
        || Ok(Calculator),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp?key=s3cret", listener.local_addr().unwrap());
    let router = axum::Router::new().nest_service("/mcp", service);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });

    let transport = StreamableHttpClientTransport::from_uri(url);
    let session = Client::new().connect(transport).await.unwrap();
    let registry = registry(&session).await;
    let add = registry.get("add").unwrap();
    let sum = call(&**add, r#"{"a":1,"b":2}"#).await.unwrap();
    assert_eq!(sum.text, "3");
    let err = call(&**add, r#"{"a":"one"}"#).await.unwrap_err();
    assert!(err.message().contains("expected i64"), "{err}");

    server.abort();
    let _ = server.await;
    let err = call(&**add, r#"{"a":1,"b":2}"#).await.unwrap_err();
    assert_eq!(err.kind(), ToolErrorKind::Transient, "{err}");
    // The URL may hold a key: it is for the logs, not the model.
    assert_eq!(err.message(), "mcp: add: the server could not be reached");
}

/// An HTTP server with one tool, `t`, whose calls get `status` (with a
/// challenge, if `auth`), or an event stream that ends without an answer.
async fn failing_server(status: u16, auth: &'static str) -> String {
    use axum::body::{Body, to_bytes};
    use axum::extract::Request;
    use axum::response::Response;

    let reply = |status: u16, kind: &str, body: String| {
        Response::builder()
            .status(status)
            .header("content-type", kind)
            .body(Body::from(body))
            .unwrap()
    };
    let app = axum::Router::new().fallback(move |request: Request| async move {
        if request.method() != "POST" {
            return reply(405, "text/plain", String::new());
        }
        let body = to_bytes(request.into_body(), usize::MAX).await.unwrap();
        let message: Value = serde_json::from_slice(&body).unwrap();
        let result = match message["method"].as_str().unwrap() {
            "initialize" => json!({"protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}}, "serverInfo": {"name": "s", "version": "1"}}),
            "tools/list" => json!({"tools": [{"name": "t", "inputSchema": {}}]}),
            "tools/call" if status == 200 => {
                return reply(200, "text/event-stream", ": wait\n\n".to_owned());
            }
            "tools/call" => {
                let mut refusal = reply(status, "text/plain", "s3cret body".to_owned());
                if !auth.is_empty() {
                    let headers = refusal.headers_mut();
                    headers.insert("www-authenticate", auth.parse().unwrap());
                }
                return refusal;
            }
            _ => return reply(202, "text/plain", String::new()),
        };
        let answer = json!({"jsonrpc": "2.0", "id": message["id"], "result": result});
        reply(200, "application/json", answer.to_string())
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp?key=s3cret", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    url
}

#[tokio::test]
async fn an_http_failure_is_classified_by_its_status() {
    const LOST: &str = "the connection was lost before the answer; the call may have run";
    const MAYBE: &str = "the server answered HTTP 500; the call may have run";
    const AUTH: &str = "the server requires authorization";
    let scope = r#"Bearer error="insufficient_scope""#;
    for (status, auth, kind, why) in [
        (200, "", ToolErrorKind::Other, LOST),
        (
            400,
            "",
            ToolErrorKind::Other,
            "the server answered HTTP 400",
        ),
        (
            401,
            "",
            ToolErrorKind::Permanent,
            "the server answered HTTP 401",
        ),
        (401, "Bearer", ToolErrorKind::Permanent, AUTH),
        (
            403,
            "",
            ToolErrorKind::Permanent,
            "the server answered HTTP 403",
        ),
        (
            403,
            scope,
            ToolErrorKind::Permanent,
            "the server answered HTTP 403",
        ),
        (
            429,
            "",
            ToolErrorKind::Transient,
            "the server answered HTTP 429",
        ),
        (500, "", ToolErrorKind::Other, MAYBE),
        (
            503,
            "",
            ToolErrorKind::Transient,
            "the server answered HTTP 503",
        ),
    ] {
        let transport = StreamableHttpClientTransport::from_uri(failing_server(status, auth).await);
        let session = Client::new().connect(transport).await.unwrap();
        let registry = registry(&session).await;
        let err = call(&**registry.get("t").unwrap(), "{}").await.unwrap_err();
        assert_eq!(err.message(), format!("mcp: t: {why}"));
        assert_eq!(err.kind(), kind, "HTTP {status}");
        // One failed call does not end the session.
        assert!(!session.is_closed());
        session.tools().await.unwrap();
    }
}
