//! Sessions against a scripted server: one that pages badly, goes quiet,
//! dies, or answers with what no well-behaved SDK would send.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_core::event::{Event, EventKind};
use suada_mcp::rmcp::{model::ProtocolVersion, service::ClientLifecycleMode};
use suada_mcp::{Client, Error, Limits, Session, SkipReason};
use suada_tools::{EventSink, Registry, Tool, ToolCx, ToolError, ToolErrorKind, ToolOutput};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader, DuplexStream};
use tokio::sync::mpsc;

/// The server's end of a connection. It answers the handshake itself and
/// hands every other message to the script, which returns what to send.
struct Server {
    /// What the client sent after the handshake, as it arrived. Ends when
    /// the client hangs up.
    received: mpsc::UnboundedReceiver<Value>,
    /// Sends a message nobody asked for; dropped, the server hangs up.
    push: mpsc::Sender<Value>,
}

fn serve(mut script: impl FnMut(&Value) -> Vec<Value> + Send + 'static) -> (DuplexStream, Server) {
    let (client, server) = tokio::io::duplex(1 << 16);
    let (log, received) = mpsc::unbounded_channel();
    let (push, mut pushed) = mpsc::channel::<Value>(4);
    tokio::spawn(async move {
        let (read, mut write) = tokio::io::split(server);
        let mut lines = BufReader::new(read).lines();
        loop {
            let replies = tokio::select! {
                line = lines.next_line() => {
                    let Ok(Some(line)) = line else { return };
                    let message: Value = serde_json::from_str(&line).unwrap();
                    match message["method"].as_str() {
                        Some("initialize") => vec![answer(&message, &json!({
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {"listChanged": true}},
                            "serverInfo": {"name": "scripted", "version": "1"},
                        }))],
                        Some("server/discover") => vec![answer(&message, &json!({
                            "resultType": "complete",
                            "supportedVersions": ["2026-07-28"],
                            "capabilities": {"tools": {"listChanged": true}},
                            "ttlMs": 0,
                            "cacheScope": "private",
                        }))],
                        Some("notifications/initialized") => continue,
                        _ => {
                            let replies = script(&message);
                            let _ = log.send(message);
                            replies
                        }
                    }
                }
                message = pushed.recv() => match message {
                    Some(message) => vec![message],
                    None => return,
                },
            };
            for reply in replies {
                let line = format!("{reply}\n");
                if write.write_all(line.as_bytes()).await.is_err() {
                    return;
                }
            }
        }
    });
    (client, Server { received, push })
}

fn answer(request: &Value, result: &Value) -> Value {
    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
}

fn tool(name: &str) -> Value {
    json!({"name": name, "inputSchema": {"type": "object"}})
}

/// Lists `tools` and never answers a call.
fn lists(tools: Value) -> impl FnMut(&Value) -> Vec<Value> + Send {
    move |message| match message["method"].as_str() {
        Some("tools/list") => vec![answer(message, &json!({"tools": tools}))],
        _ => Vec::new(),
    }
}

/// Lists one tool, `t`, and answers calls with `reply`.
fn one_tool(
    mut reply: impl FnMut(&Value) -> Vec<Value> + Send,
) -> impl FnMut(&Value) -> Vec<Value> + Send {
    move |message| match message["method"].as_str() {
        Some("tools/list") => vec![answer(message, &json!({"tools": [tool("t")]}))],
        Some("tools/call") => reply(message),
        _ => Vec::new(),
    }
}

async fn first_tool(session: &Session) -> Arc<dyn Tool> {
    session.tools().await.unwrap().tools.remove(0)
}

async fn call(tool: &dyn Tool) -> Result<ToolOutput, ToolError> {
    let args = RawValue::from_string("{}".to_owned()).unwrap();
    tool.call(&args, &ToolCx::new("c1")).await
}

fn names(session_tools: &[Arc<dyn Tool>]) -> Vec<&str> {
    session_tools
        .iter()
        .map(|t| t.descriptor().name.as_str())
        .collect()
}

/// The next message of `method`, skipping others.
async fn next(server: &mut Server, method: &str) -> Value {
    loop {
        let message = server.received.recv().await.unwrap();
        if message["method"] == method {
            return message;
        }
    }
}

#[tokio::test]
async fn a_listing_follows_every_page() {
    let (transport, _server) = serve(|message| {
        let page = match message["params"]["cursor"].as_str() {
            None => json!({"tools": [tool("a")], "nextCursor": "2"}),
            // An empty cursor ends the list, as some servers mean it.
            Some("2") => json!({"tools": [tool("b")], "nextCursor": ""}),
            Some(other) => panic!("cursor {other:?}"),
        };
        vec![answer(message, &page)]
    });
    let session = Client::new().connect(transport).await.unwrap();
    let listing = session.tools().await.unwrap();
    assert_eq!(names(&listing.tools), ["a", "b"]);
    assert_eq!(listing.skipped, []);
}

#[tokio::test]
async fn a_server_that_pages_badly_is_refused() {
    for (page, limits, want) in [
        (
            json!({"tools": [tool("a")], "nextCursor": "same"}),
            Limits::default(),
            "mcp: listing tools: the server repeats a page cursor",
        ),
        (
            json!({"tools": [], "nextCursor": "more"}),
            Limits::default(),
            "mcp: listing tools: a page before the last is empty",
        ),
        (
            json!({"tools": [tool("a"), tool("b"), tool("c")]}),
            Limits::default().with_max_tools(2),
            "mcp: the server lists more than 2 tools",
        ),
        (
            json!({"tools": "none"}),
            Limits::default(),
            "mcp: listing tools: the answer is not a list of tools",
        ),
    ] {
        let (transport, _server) = serve(move |message| vec![answer(message, &page)]);
        let client = Client::new().with_limits(limits);
        let session = client.connect(transport).await.unwrap();
        assert_eq!(session.tools().await.unwrap_err().to_string(), want);
    }
}

#[tokio::test]
async fn a_malformed_tool_does_not_hide_the_others() {
    let (transport, _server) = serve(lists(json!([
        tool("a"),
        {"name": "bad_schema", "inputSchema": 3},
        {"inputSchema": {}},
        {"name": "b"},
        {"name": "c", "inputSchema": null, "title": "See", "icons": [{}],
            "annotations": {"readOnlyHint": "yes"}},
    ])));
    let session = Client::new().connect(transport).await.unwrap();
    let listing = session.tools().await.unwrap();
    assert_eq!(names(&listing.tools), ["a", "b", "c"]);
    assert_eq!(listing.tools[2].descriptor().display.label, "See");
    assert!(!listing.tools[2].descriptor().read_only);
    let skipped: Vec<_> = listing.skipped.iter().map(ToString::to_string).collect();
    assert_eq!(
        skipped,
        [
            r#"mcp: skipped tool "bad_schema": not a valid tool definition"#,
            r#"mcp: skipped tool "": not a valid tool definition"#,
        ]
    );
}

#[tokio::test]
async fn a_taken_name_is_skipped_and_a_prefix_avoids_it() {
    let mut registry = Registry::builder();
    for (prefix, skipped) in [("", 0), ("", 1), ("other_", 0)] {
        let (transport, _server) = serve(lists(json!([tool("search")])));
        let client = Client::new().with_prefix(prefix);
        let session = client.connect(transport).await.unwrap();
        let got = session.register_into(&mut registry).await.unwrap();
        assert_eq!(got.len(), skipped);
        for tool in got {
            assert_eq!(tool.reason, SkipReason::NameTaken("search".to_owned()));
        }
    }
    let registry = registry.build().unwrap();
    assert!(registry.get("search").is_some() && registry.get("other_search").is_some());
}

#[tokio::test]
async fn hints_set_read_only_but_never_lift_the_approval_gate() {
    let hinted = json!([{
        "name": "look", "inputSchema": {}, "annotations": {"readOnlyHint": true},
    }]);
    for required in [true, false] {
        let (transport, _server) = serve(lists(hinted.clone()));
        let client = Client::new().with_confirmation(required);
        let session = client.connect(transport).await.unwrap();
        let tool = first_tool(&session).await;
        assert_eq!(tool.descriptor().requires_confirmation, required);
        assert!(tool.descriptor().read_only);
    }
}

#[tokio::test]
async fn progress_reaches_the_call_it_belongs_to() {
    struct Collect(mpsc::UnboundedSender<String>);
    impl EventSink for Collect {
        fn offer(&self, ev: Event) {
            if let EventKind::ToolProgress(p) = ev.kind {
                let _ = self.0.send(format!("{}: {}", p.tool_call_id, p.message));
            }
        }

        fn push(&self, ev: Event) -> Option<u64> {
            self.offer(ev);
            None
        }

        fn poll_taken(&self, _: u64, _: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }
    let (transport, mut server) = serve(one_tool(|_| Vec::new()));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let (sink, mut lines) = mpsc::unbounded_channel();
    let cx = ToolCx::new("c1").with_events(Arc::new(Collect(sink)));
    let args = RawValue::from_string("{}".to_owned()).unwrap();

    let running = tool.call(&args, &cx);
    let script = async {
        let request = next(&mut server, "tools/call").await;
        let token = &request["params"]["_meta"]["progressToken"];
        for params in [
            json!({"progressToken": token, "progress": 1, "message": "reading"}),
            json!({"progressToken": token, "progress": 2, "total": 3}),
            json!({"progressToken": "another call's", "progress": 9}),
            // Overtaken on the way: a bar must not go back.
            json!({"progressToken": token, "progress": 1.5}),
            json!({"progressToken": token, "progress": 3}),
        ] {
            let method = "notifications/progress";
            let message = json!({"jsonrpc": "2.0", "method": method, "params": params});
            server.push.send(message).await.unwrap();
        }
        for want in ["c1: reading", "c1: 2/3", "c1: 3"] {
            assert_eq!(lines.recv().await.unwrap(), want);
        }
        let result = json!({"content": [{"type": "text", "text": "done"}]});
        server.push.send(answer(&request, &result)).await.unwrap();
    };
    let (out, ()) = tokio::join!(running, script);
    assert_eq!(out.unwrap().text, "done");
    assert!(lines.try_recv().is_err());
}

#[tokio::test]
async fn a_dropped_call_is_cancelled_on_the_server() {
    let (transport, mut server) = serve(one_tool(|_| Vec::new()));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let request = tokio::select! {
        request = next(&mut server, "tools/call") => request,
        _ = call(&tool) => panic!("the server never answers"),
    };
    let cancelled = next(&mut server, "notifications/cancelled").await;
    assert_eq!(cancelled["params"]["requestId"], request["id"]);
}

#[tokio::test]
async fn every_call_dropped_at_once_is_cancelled() {
    const CALLS: usize = 300; // more than a task's tokio budget (128)
    let (transport, mut server) = serve(one_tool(|_| Vec::new()));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let received = async {
        for _ in 0..CALLS {
            next(&mut server, "tools/call").await;
        }
    };
    tokio::select! {
        () = received => {}
        _ = futures_util::future::join_all((0..CALLS).map(|_| call(&tool))) => {
            panic!("the server never answers")
        }
    }
    for _ in 0..CALLS {
        next(&mut server, "notifications/cancelled").await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_silent_call_is_given_up_on_and_progress_restarts_the_wait() {
    let (transport, mut server) = serve(one_tool(|_| Vec::new()));
    let client = Client::new().with_call_timeout(Duration::from_secs(10));
    let session = client.connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let start = tokio::time::Instant::now();
    let script = async {
        let request = next(&mut server, "tools/call").await;
        tokio::time::sleep(Duration::from_secs(7)).await;
        let token = &request["params"]["_meta"]["progressToken"];
        let message = json!({"jsonrpc": "2.0", "method": "notifications/progress",
            "params": {"progressToken": token, "progress": 1}});
        server.push.send(message).await.unwrap();
        next(&mut server, "notifications/cancelled").await;
    };
    let (result, ()) = tokio::join!(call(&tool), script);
    let err = result.unwrap_err();
    assert_eq!(err.kind(), ToolErrorKind::Timeout);
    assert_eq!(err.message(), "mcp: t: no word from the server for 10s");
    // 7 s to the progress, then 10 s of silence.
    assert_eq!(start.elapsed().as_secs(), 17);
}

#[tokio::test]
async fn an_answered_call_is_not_cancelled() {
    let (transport, mut server) = serve(one_tool(|m| vec![answer(m, &json!({"content": []}))]));
    let session = Client::new().connect(transport).await.unwrap();
    call(&first_tool(&session).await).await.unwrap();
    session.close().await.unwrap();
    while let Some(message) = server.received.recv().await {
        assert_ne!(message["method"], "notifications/cancelled");
    }
}

#[tokio::test]
async fn closing_fails_calls_in_flight_and_every_later_use() {
    let (transport, mut server) = serve(one_tool(|_| Vec::new()));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let close = async {
        next(&mut server, "tools/call").await;
        session.close().await.unwrap();
    };
    let (in_flight, ()) = tokio::join!(call(&tool), close);
    for result in [in_flight, call(&tool).await] {
        let err = result.unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::Permanent);
        assert_eq!(err.message(), "mcp: t: session closed");
    }
    assert!(session.is_closed());
    assert!(matches!(session.tools().await, Err(Error::Closed)));
    assert!(matches!(session.tools_changed().await, Err(Error::Closed)));
    session.close().await.unwrap();
}

#[tokio::test]
async fn a_server_that_goes_away_ends_the_session() {
    let (transport, mut server) = serve(one_tool(|_| Vec::new()));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let dies = async {
        next(&mut server, "tools/call").await;
        drop(server);
    };
    let (result, ()) = tokio::join!(call(&tool), dies);
    // One lost answer and a lost server look the same to the call.
    let err = result.unwrap_err();
    assert_eq!(err.kind(), ToolErrorKind::Other);
    assert!(err.message().ends_with("the call may have run"), "{err}");
    session.closed().await;
    assert!(session.is_closed());
    let err = call(&tool).await.unwrap_err();
    assert_eq!(err.message(), "mcp: t: session closed");
}

#[tokio::test]
async fn the_connection_lives_as_long_as_a_tool_and_no_longer() {
    let (transport, mut server) = serve(one_tool(|m| vec![answer(m, &json!({"content": []}))]));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    drop(session);
    assert_eq!(call(&tool).await.unwrap().text, "[no content]");
    drop(tool);
    // The script ends when the client hangs up.
    while server.received.recv().await.is_some() {}
}

#[tokio::test]
async fn a_changed_tool_list_is_announced_once() {
    let (transport, server) = serve(lists(json!([])));
    let session = Client::new().connect(transport).await.unwrap();
    let changed = json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"});
    server.push.send(changed).await.unwrap();
    session.tools_changed().await.unwrap();
    drop(server);
    assert!(matches!(session.tools_changed().await, Err(Error::Closed)));
}

/// A notification on the stream that `listen` opened.
fn on_stream(listen: &Value, method: &str, mut params: Value) -> Value {
    params["_meta"] = json!({"io.modelcontextprotocol/subscriptionId": listen["id"]});
    json!({"jsonrpc": "2.0", "method": method, "params": params})
}

#[tokio::test(start_paused = true)]
async fn a_newer_server_is_asked_to_announce_changes() {
    const CHANGED: &str = "notifications/tools/list_changed";
    let (transport, mut server) = serve(|message| {
        if message["method"] != "subscriptions/listen" {
            return Vec::new();
        }
        let accepted = json!({"notifications": {"toolsListChanged": true}});
        let method = "notifications/subscriptions/acknowledged";
        vec![on_stream(message, method, accepted)]
    });
    let client = Client::new().with_lifecycle(ClientLifecycleMode::Discover {
        preferred_versions: vec![ProtocolVersion::V_2026_07_28],
    });
    let session = client.connect(transport).await.unwrap();
    // One may have been missed before the subscription.
    session.tools_changed().await.unwrap();
    let listen = next(&mut server, "subscriptions/listen").await;

    // Giving up on a wait keeps the subscription.
    let nothing = tokio::time::timeout(Duration::from_secs(5), session.tools_changed()).await;
    assert!(nothing.is_err());
    let changed = on_stream(&listen, CHANGED, json!({}));
    server.push.send(changed).await.unwrap();
    session.tools_changed().await.unwrap();

    // The server ends the stream: the next wait opens another.
    let end = json!({"resultType": "complete",
        "_meta": {"io.modelcontextprotocol/subscriptionId": listen["id"]}});
    server.push.send(answer(&listen, &end)).await.unwrap();
    session.tools_changed().await.unwrap();
    let again = next(&mut server, "subscriptions/listen").await;
    assert_ne!(again["id"], listen["id"]);

    drop(server);
    assert!(matches!(session.tools_changed().await, Err(Error::Closed)));
}

#[tokio::test(start_paused = true)]
async fn a_silent_server_is_given_up_on() {
    let client = Client::new().with_setup_timeout(Duration::from_secs(5));
    let (transport, _silent) = tokio::io::duplex(1 << 16);
    let err = client.connect(transport).await.unwrap_err();
    assert_eq!(err.to_string(), "mcp: handshake took longer than 5s");

    let (transport, mut server) = serve(|_| Vec::new());
    let session = client.connect(transport).await.unwrap();
    let err = session.tools().await.unwrap_err();
    assert_eq!(err.to_string(), "mcp: listing tools took longer than 5s");
    next(&mut server, "notifications/cancelled").await;
}

#[tokio::test]
async fn the_servers_error_text_is_bounded() {
    let (transport, _server) = serve(one_tool(|m| {
        let error = json!({"code": -32000, "message": "y".repeat(100), "data": "secret"});
        vec![json!({"jsonrpc": "2.0", "id": m["id"], "error": error})]
    }));
    let client = Client::new().with_limits(Limits::default().with_max_result_bytes(10));
    let session = client.connect(transport).await.unwrap();
    let err = call(&first_tool(&session).await).await.unwrap_err();
    assert_eq!(
        err.message(),
        "mcp: t: yyyyyyyyyy\n[truncated: 90 bytes omitted]"
    );
}

#[tokio::test]
async fn an_answer_that_is_no_tool_result_is_an_error() {
    let replies = Arc::new(Mutex::new(vec![
        json!({"weather": "fine"}),
        json!({"content": [{"type": "text", "text": "a"}, {"type": "hologram"}]}),
        json!({}),
    ]));
    let (transport, _server) = serve(one_tool(move |m| {
        vec![answer(m, &replies.lock().unwrap().remove(0))]
    }));
    let session = Client::new().connect(transport).await.unwrap();
    let tool = first_tool(&session).await;
    let err = call(&tool).await.unwrap_err();
    assert_eq!(
        err.message(),
        "mcp: t: the server's answer is not a tool result"
    );
    assert_eq!(call(&tool).await.unwrap().text, "a\n[unsupported content]");
    assert_eq!(call(&tool).await.unwrap().text, "[no content]");
}
