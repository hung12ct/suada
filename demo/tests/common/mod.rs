//! The API as the page uses it, on the scripted model.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers outside #[test] functions"
)]

use std::time::Duration;

use axum::Router;
use axum::body::{Body, BodyDataStream};
use axum::http::{Request, StatusCode, header};
use futures_util::StreamExt as _;
use http_body_util::BodyExt as _;
use serde_json::{Value, json};
use suada_demo::agent::Cockpit;
use suada_demo::model::Model;
use suada_demo::server::router;
use suada_demo::traces::Traces;
use tower::ServiceExt as _;

pub(crate) const ALICE: &str = "alice-0001";
pub(crate) const BOB: &str = "bob-000002";

pub(crate) fn app(traces: &Traces) -> Router {
    router(Cockpit::new(Model::offline(Duration::ZERO), traces.clone()).unwrap())
}

pub(crate) fn request(method: &str, path: &str) -> axum::http::request::Builder {
    Request::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, "localhost:8888")
}

pub(crate) async fn get(app: &Router, path: &str) -> Value {
    let request = request("GET", path).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{path}");
    let body = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&body).unwrap()
}

pub(crate) async fn post(app: &Router, path: &str, body: &Value) -> axum::response::Response {
    let request = request("POST", path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    app.clone().oneshot(request).await.unwrap()
}

/// The events of one chat, read as they come.
pub(crate) struct Chat(BodyDataStream);

impl Chat {
    pub(crate) async fn start(app: &Router, session: &str, message: &str, plan_mode: bool) -> Self {
        let body = json!({ "session_id": session, "message": message, "plan_mode": plan_mode });
        let response = post(app, "/api/chat", &body).await;
        assert_eq!(response.status(), StatusCode::OK);
        Self(response.into_body().into_data_stream())
    }

    pub(crate) async fn next(&mut self) -> Option<Value> {
        let next = tokio::time::timeout(Duration::from_secs(10), self.0.next());
        let frame = next.await.expect("the chat stalled")?.unwrap();
        let text = std::str::from_utf8(&frame).unwrap();
        Some(serde_json::from_str(text.strip_prefix("data: ").unwrap()).unwrap())
    }

    /// The questions, once there are some.
    pub(crate) async fn question(&mut self) -> Value {
        while let Some(event) = self.next().await {
            if event["type"] == "prompts" && event["payload"][0].is_object() {
                return event["payload"][0].clone();
            }
        }
        panic!("the chat ended without a question");
    }

    pub(crate) async fn rest(mut self) -> Vec<Value> {
        let mut events = Vec::new();
        while let Some(event) = self.next().await {
            events.push(event);
        }
        events
    }
}

pub(crate) async fn answer(
    app: &Router,
    session: &str,
    question: &Value,
    approved: bool,
) -> StatusCode {
    let body = json!({ "session_id": session, "id": question["id"], "approved": approved });
    post(app, "/api/approve", &body).await.status()
}

/// The answer's text: what was said after the last tool call.
pub(crate) fn text(events: &[Value]) -> String {
    let own = || events.iter().filter(|e| e["source"].is_null());
    own()
        .filter(|e| e["type"] == "content")
        .filter_map(|e| e["payload"]["text"].as_str())
        .collect()
}
