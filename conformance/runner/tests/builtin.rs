//! Phase 12 gate: `http_request` sends what Go's sends and shows the model
//! the same answer; `web_search` asks Tavily the same and lists the sources
//! as Go does. Where suada departs on purpose is tested in the crate.
#![expect(clippy::unwrap_used, reason = "helpers of tests")]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse as _, Response};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;
use suada_builtin_tools::{Egress, HttpRequest, Tavily, WebSearch};
use suada_conformance::{fixtures_root, load_dir};
use suada_tools::{Tool, ToolCx, ToolError};

#[derive(Debug, Deserialize)]
struct Payload {
    http_request: Vec<RequestCase>,
    web_search: Vec<SearchCase>,
}

#[derive(Debug, Deserialize)]
struct RequestCase {
    name: String,
    args: String,
    max_bytes: Option<usize>,
    got: Vec<Got>,
    answer: Option<Value>,
    failed: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Got {
    method: String,
    uri: String,
    content_type: String,
    x_key: String,
    body: String,
}

#[derive(Debug, Deserialize)]
struct SearchCase {
    name: String,
    args: String,
    response: String,
    request: Value,
    result: String,
}

fn payload() -> Payload {
    let fixtures = load_dir(&fixtures_root().join("tools")).unwrap();
    let builtin = fixtures.into_iter().find(|f| f.name == "builtin").unwrap();
    serde_json::from_value(builtin.payload).unwrap()
}

async fn listen(app: Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });
    addr
}

async fn call(tool: &impl Tool, args: &str) -> Result<String, ToolError> {
    let args = RawValue::from_string(args.to_owned()).unwrap();
    let out = tool.call(&args, &ToolCx::default()).await?;
    Ok(out.text)
}

/// The harness's server.
fn answer(uri: &Uri) -> Response {
    let headers = [("content-type", "application/json"), ("x-id", "7")];
    match uri.path() {
        "/moved" => (StatusCode::FOUND, headers, [("location", "/items")]).into_response(),
        "/missing" => (StatusCode::NOT_FOUND, headers, r#"{"error":1}"#).into_response(),
        _ => (headers, r#"{"ok":true}"#).into_response(),
    }
}

#[tokio::test]
async fn requests_and_their_answers_are_gos() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&log);
    let app = Router::new().fallback(
        move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
            let header = |name: &str| {
                let value = headers.get(name).map(|value| value.to_str().unwrap());
                value.unwrap_or_default().to_owned()
            };
            kept.lock().unwrap().push(Got {
                method: method.to_string(),
                uri: uri.to_string(),
                content_type: header("content-type"),
                x_key: header("x-key"),
                body: String::from_utf8(body.to_vec()).unwrap(),
            });
            let response = answer(&uri);
            async move { response }
        },
    );
    let server = format!("http://{}", listen(app).await);
    let cases = payload().http_request;
    assert!(cases.len() >= 11);
    for case in cases {
        let mut tool = HttpRequest::new(Egress::only(["127.0.0.1"]).unwrap()).unwrap();
        if let Some(max) = case.max_bytes {
            // Go counts the bytes read, not what they take in the answer.
            let body = case.answer.as_ref().map(|want| want["body"].to_string());
            tool = tool.with_max_bytes(body.map_or(max, |json| json.len() - 2));
        }
        let result = call(&tool, &case.args.replace("{server}", &server)).await;
        let got = std::mem::take(&mut *log.lock().unwrap());
        assert_eq!(got, case.got, "{}", case.name);
        assert_eq!(result.is_err(), case.failed, "{}: {result:?}", case.name);
        let (Ok(shown), Some(mut want)) = (result, case.answer) else {
            continue;
        };
        let shown = shown.replace(&server, "{server}");
        // Go spells names its own way: `X-Id`.
        let names: BTreeMap<String, Value> =
            serde_json::from_value(want["headers"].take()).unwrap();
        want["headers"] = names
            .into_iter()
            .map(|(name, value)| (name.to_ascii_lowercase(), value))
            .collect();
        let shown: Value = serde_json::from_str(&shown).unwrap();
        assert_eq!(shown, want, "{}", case.name);
    }
}

#[tokio::test]
async fn searches_and_their_sources_are_gos() {
    let cases = payload().web_search;
    assert!(cases.len() >= 3);
    for case in cases {
        let asked = Arc::new(Mutex::new(None));
        let kept = Arc::clone(&asked);
        let response = case.response.clone();
        let app = Router::new().fallback(move |body: Bytes| {
            *kept.lock().unwrap() = Some(body);
            async move { response }
        });
        let base_url = format!("http://{}", listen(app).await);
        let tavily = Tavily::new("key").unwrap().with_base_url(base_url);
        let shown = call(&WebSearch::new(tavily).unwrap(), &case.args).await;
        // Go leaves blank lines at the end.
        assert_eq!(shown.unwrap(), case.result.trim_end(), "{}", case.name);
        let asked = asked.lock().unwrap().take().unwrap();
        let asked: Value = serde_json::from_slice(&asked).unwrap();
        assert_eq!(asked, case.request, "{}", case.name);
    }
}
