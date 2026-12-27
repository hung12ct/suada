//! What the routes do.

mod common;

use std::pin::pin;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use common::*;
use serde_json::{Value, json};
use suada_demo::traces::Traces;
use tower::ServiceExt as _;

#[tokio::test]
async fn a_report_is_saved_once_its_own_session_approves() {
    let app = app(&Traces::default());
    let mut alice = Chat::start(&app, ALICE, "compare and save a report", false).await;
    let question = alice.question().await;
    assert_eq!(question["tool"], "save_report");

    // A second session gets its own question, and cannot answer this one.
    let mut bob = Chat::start(&app, BOB, "save a report", false).await;
    let bobs = bob.question().await;
    assert_ne!(bobs["id"], question["id"]);
    assert_eq!(
        answer(&app, BOB, &question, true).await,
        StatusCode::NOT_FOUND
    );

    assert_eq!(
        answer(&app, ALICE, &question, true).await,
        StatusCode::NO_CONTENT
    );
    let events = alice.rest().await;
    let ran = |e: &Value| e["type"] == "tool_call" && e["payload"]["name"] == "save_report";
    assert!(events.iter().any(ran));
    assert!(text(&events).starts_with("## Async Rust in production"));
    assert_eq!(events.last().unwrap()["type"], "done");
    assert_eq!(
        answer(&app, ALICE, &question, true).await,
        StatusCode::NOT_FOUND
    );

    assert_eq!(
        answer(&app, BOB, &bobs, false).await,
        StatusCode::NO_CONTENT
    );
    let events = bob.rest().await;
    assert!(!events.iter().any(ran));
    assert!(text(&events).starts_with("Not saved"));
}

#[tokio::test]
async fn an_approved_plan_becomes_tasks_that_are_worked_off() {
    let app = app(&Traces::default());
    let mut chat = Chat::start(&app, ALICE, "compare runtimes", true).await;
    let plan = chat.question().await;
    assert_eq!(plan["is_plan"], true);
    assert!(plan["detail"].as_str().unwrap().starts_with("- Search"));
    assert_eq!(
        answer(&app, ALICE, &plan, true).await,
        StatusCode::NO_CONTENT
    );
    let events = chat.rest().await;
    assert_eq!(events.last().unwrap()["type"], "done");
    let tasks = get(&app, &format!("/api/tasks?session_id={ALICE}")).await;
    let states: Vec<&Value> = tasks
        .as_array()
        .unwrap()
        .iter()
        .map(|t| &t["status"])
        .collect();
    assert_eq!(states, ["completed"; 3]);
}

#[tokio::test]
async fn a_refused_plan_runs_nothing() {
    let app = app(&Traces::default());
    let mut chat = Chat::start(&app, ALICE, "compare runtimes", true).await;
    let plan = chat.question().await;
    answer(&app, ALICE, &plan, false).await;
    let events = chat.rest().await;
    assert!(!events.iter().any(|e| e["type"] == "tool_call"));
    assert!(text(&events).starts_with("Tell me what to change"));
}

#[tokio::test]
async fn a_second_chat_cannot_switch_plan_mode_under_the_first() {
    let app = app(&Traces::default());
    let mut chat = Chat::start(&app, ALICE, "compare runtimes", true).await;
    let plan = chat.question().await;
    let second = json!({ "session_id": ALICE, "message": "hello", "plan_mode": false });
    let refused = post(&app, "/api/chat", &second).await;
    assert_eq!(refused.status(), StatusCode::CONFLICT);
    answer(&app, ALICE, &plan, false).await;
    let events = chat.rest().await;
    assert!(!events.iter().any(|e| e["type"] == "tool_call"));
    // The session is free once the first chat is over.
    let next = post(&app, "/api/chat", &second).await;
    assert_eq!(next.status(), StatusCode::OK);
}

#[tokio::test]
async fn leaving_withdraws_the_question_and_frees_the_session() {
    let app = app(&Traces::default());
    let mut chat = Chat::start(&app, ALICE, "save a report", false).await;
    let question = chat.question().await;
    drop(chat);
    assert_eq!(
        answer(&app, ALICE, &question, true).await,
        StatusCode::NOT_FOUND
    );
    // Would wait for the first run if it still held the session.
    let events = Chat::start(&app, ALICE, "hello", false).await.rest().await;
    assert!(text(&events).contains("scripted model"));
}

#[tokio::test]
async fn notes_and_history_stay_with_their_session() {
    let app = app(&Traces::default());
    let said = "Remember that I prefer metric units";
    Chat::start(&app, ALICE, said, false).await.rest().await;
    let notes = get(&app, &format!("/api/memory?session_id={ALICE}")).await;
    assert_eq!(
        notes,
        json!([{ "key": "user.fact", "value": "I prefer metric units" }])
    );
    let history = get(&app, &format!("/api/history?session_id={ALICE}")).await;
    assert_eq!(
        history[0],
        json!({ "role": "user", "text": said, "aside": false })
    );
    assert_eq!(history.as_array().unwrap().len(), 2);
    for path in ["memory", "history"] {
        let of_bob = get(&app, &format!("/api/{path}?session_id={BOB}")).await;
        assert_eq!(of_bob, json!([]), "{path}");
    }
}

#[tokio::test]
async fn an_empty_message_is_refused_before_the_model() {
    let app = app(&Traces::default());
    let events = Chat::start(&app, ALICE, "  ", false).await.rest().await;
    let last = events.last().unwrap();
    assert_eq!(last["type"], "error");
    let message = last["payload"]["message"].as_str().unwrap();
    assert!(message.contains("the message is empty"), "{message}");
}

#[tokio::test]
async fn other_sites_and_other_names_for_this_machine_are_refused() {
    let app = app(&Traces::default());
    let status = |host: &'static str, origin: Option<&'static str>| {
        let mut request = Request::builder()
            .uri("/api/info")
            .header(header::HOST, host);
        if let Some(origin) = origin {
            request = request.header(header::ORIGIN, origin);
        }
        let sent = app.clone().oneshot(request.body(Body::empty()).unwrap());
        async { sent.await.unwrap().status() }
    };
    for (host, origin) in [
        ("localhost:8888", None),
        ("127.0.0.1:8888", None),
        ("[::1]:8888", None),
        ("localhost:8888", Some("http://localhost:8888")),
    ] {
        let got = pin!(status(host, origin)).await;
        assert_eq!(got, StatusCode::OK, "{host} {origin:?}");
    }
    for (host, origin) in [
        ("evil.example", None),
        ("localhost.evil.example:8888", None),
        ("localhost:8888", Some("https://evil.example")),
        ("localhost:8888", Some("http://localhost:3000")),
        ("localhost:8888", Some("null")),
    ] {
        let got = pin!(status(host, origin)).await;
        assert_eq!(got, StatusCode::FORBIDDEN, "{host} {origin:?}");
    }
}

#[tokio::test]
async fn a_malformed_session_is_refused() {
    let app = app(&Traces::default());
    for id in ["short", "../../etc/passwd", "a%20b%20c%20d"] {
        let request = request("GET", &format!("/api/memory?session_id={id}"))
            .body(Body::empty())
            .unwrap();
        let status = app.clone().oneshot(request).await.unwrap().status();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{id}");
    }
}
