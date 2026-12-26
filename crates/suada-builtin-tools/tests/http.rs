//! The tools that make requests, against a server on this machine.
#![cfg(all(feature = "http-request", feature = "read-url", feature = "web-search"))]
#![expect(clippy::unwrap_used, reason = "helpers of tests")]

use std::io::Write as _;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse as _, Response};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_builtin_tools::{
    Egress, HttpRequest, ReadUrl, SearchBackend as _, SearchQuery, SearchTopic, Tavily, TimeRange,
};
use suada_tools::{Tool, ToolCx, ToolError, ToolErrorKind};

/// A request as the server got it.
#[derive(Debug, Clone)]
struct Got {
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: String,
}

/// Refuses connections: a port only the system may listen on, and does not.
const NOBODY: &str = "127.0.0.1:1";

type Log = Arc<Mutex<Vec<Got>>>;

/// A server giving each request to `answer`, and what it was asked.
async fn serve(
    answer: impl Fn(&Got) -> Response + Clone + Send + Sync + 'static,
) -> (SocketAddr, Log) {
    let log = Log::default();
    let kept = Arc::clone(&log);
    let app = Router::new().fallback(
        move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
            let got = Got {
                method,
                uri,
                headers,
                body: String::from_utf8(body.into()).unwrap(),
            };
            let response = answer(&got);
            kept.lock().unwrap().push(got);
            async move { response }
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });
    (addr, log)
}

fn redirect(status: StatusCode, to: &str) -> Response {
    (status, [(header::LOCATION, to.to_owned())]).into_response()
}

fn local() -> Egress {
    Egress::only(["127.0.0.1"]).unwrap()
}

async fn call(tool: &impl Tool, args: Value) -> Result<String, ToolError> {
    let args = RawValue::from_string(args.to_string()).unwrap();
    let out = tool.call(&args, &ToolCx::default()).await?;
    Ok(out.text)
}

async fn request(tool: &HttpRequest, args: Value) -> Value {
    serde_json::from_str(&call(tool, args).await.unwrap()).unwrap()
}

#[tokio::test]
async fn a_request_is_sent_as_asked_and_its_answer_shown() {
    let (addr, log) = serve(|_| {
        (
            StatusCode::CREATED,
            [("x-id", "7"), ("content-type", "application/json")],
            r#"{"ok":true}"#,
        )
            .into_response()
    })
    .await;
    let tool = HttpRequest::new(local()).unwrap();
    assert!(tool.descriptor().requires_confirmation && !tool.descriptor().read_only);
    let args = json!({
        "url": format!("http://{addr}/items?a=1"),
        "method": "post",
        "headers": {"X-Key": "k"},
        "body": "{\"n\":1}",
    });
    let answer = request(&tool, args).await;
    assert_eq!(
        answer,
        json!({
            "status": 201,
            "final_url": format!("http://{addr}/items?a=1"),
            "headers": {"content-type": "application/json", "x-id": "7"},
            "body": "{\"ok\":true}",
            "truncated": false,
        })
    );
    let got = log.lock().unwrap()[0].clone();
    assert_eq!((got.method, got.body.as_str()), (Method::POST, "{\"n\":1}"));
    assert_eq!(got.uri, "/items?a=1");
    assert_eq!(got.headers["x-key"], "k");
    assert_eq!(got.headers["content-type"], "application/json");
}

#[tokio::test]
async fn a_redirect_leaves_neither_the_site_nor_the_list() {
    let (other, reached) = serve(|_| "other".into_response()).await;
    let (addr, _) = serve(move |got| match got.uri.path() {
        "/near" => redirect(StatusCode::FOUND, "/end"),
        "/loop" => redirect(StatusCode::FOUND, "/loop"),
        "/port" => redirect(StatusCode::TEMPORARY_REDIRECT, &format!("http://{other}/")),
        "/name" => redirect(
            StatusCode::FOUND,
            &format!("http://localhost:{}/", other.port()),
        ),
        _ => "end".into_response(),
    })
    .await;
    let url = |path: &str| format!("http://{addr}{path}");
    let tool = HttpRequest::new(local()).unwrap();

    let near = request(&tool, json!({"url": url("/near")})).await;
    assert_eq!(near["body"], "end");
    assert_eq!(near["final_url"], url("/end"));

    // The person approved one site: another is for the model to ask for.
    let args =
        json!({"url": url("/port"), "method": "POST", "body": "x", "headers": {"X-Key": "k"}});
    let port = request(&tool, args).await;
    assert_eq!(port["status"], 307);
    assert_eq!(port["headers"]["location"], format!("http://{other}/"));

    let args = json!({"url": url("/port"), "headers": {"X-Key": "k"}});
    assert_eq!(request(&tool, args).await["status"], 307, "nor is a GET");

    let err = call(&tool, json!({"url": url("/loop")})).await.unwrap_err();
    assert_eq!(err.message(), "http_request: too many redirects");

    let page = ReadUrl::new(local()).unwrap();
    let err = call(&page, json!({"url": url("/name")})).await.unwrap_err();
    assert_eq!(err.kind(), ToolErrorKind::User);
    assert!(
        err.message().contains("not one this tool may call"),
        "{err}"
    );
    assert!(reached.lock().unwrap().is_empty());

    let text = call(&page, json!({"url": url("/port")})).await.unwrap();
    assert!(
        text.starts_with(&format!("Source URL: http://{other}/\n")),
        "{text}"
    );
    let headers = reached.lock().unwrap()[0].headers.clone();
    assert!(!headers.contains_key("referer"));
}

#[tokio::test]
async fn a_name_for_a_private_address_is_refused_before_connecting() {
    let (addr, reached) = serve(|_| "private".into_response()).await;
    let args = json!({"url": format!("http://localhost:{}/", addr.port())});
    let request = HttpRequest::new(Egress::public()).unwrap();
    let page = ReadUrl::new(Egress::public()).unwrap();
    for result in [
        call(&request, args.clone()).await,
        call(&page, args.clone()).await,
        call(&page, json!({"url": format!("http://{addr}/")})).await,
    ] {
        let err = result.unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::User);
        assert!(
            err.message().contains("not on the public internet"),
            "{err}"
        );
    }
    assert!(reached.lock().unwrap().is_empty());

    let named = Egress::only(["localhost"]).unwrap();
    let tool = HttpRequest::new(named).unwrap();
    assert_eq!(
        request_body(&tool, args).await,
        "private",
        "named, so meant"
    );
}

async fn request_body(tool: &HttpRequest, args: Value) -> Value {
    request(tool, args).await["body"].take()
}

#[tokio::test]
async fn a_body_is_cut_at_the_limit_and_binary_is_not_shown() {
    let (addr, _) = serve(|got| match got.uri.path() {
        "/text" => "xin chào".into_response(),
        "/error" => (StatusCode::NOT_FOUND, "no such item").into_response(),
        "/zeros" => Bytes::from_static(&[0; 5]).into_response(),
        _ => Bytes::from_static(b"\x89PNG\r\n\x1a\n").into_response(),
    })
    .await;
    let url = |path: &str| json!({"url": format!("http://{addr}{path}")});
    let tool = HttpRequest::new(local()).unwrap();
    let cut = request(&tool.clone().with_max_bytes(7), url("/text")).await;
    assert_eq!(
        (&cut["body"], &cut["truncated"]),
        (&json!("xin ch"), &json!(true))
    );
    let whole = request(&tool.clone().with_max_bytes(9), url("/text")).await;
    assert_eq!(
        (&whole["body"], &whole["truncated"]),
        (&json!("xin chào"), &json!(false))
    );
    let error = request(&tool, url("/error")).await;
    assert_eq!(
        (&error["status"], &error["body"]),
        (&json!(404), &json!("no such item"))
    );
    assert_eq!(
        request_body(&tool, url("/png")).await,
        "[8 bytes that are not text]"
    );
    assert_eq!(
        request_body(&tool, url("/zeros")).await,
        "[5 bytes that are not text]"
    );

    let page = ReadUrl::new(local()).unwrap();
    let err = call(&page, url("/error")).await.unwrap_err();
    assert_eq!(
        err.message(),
        "read_url: the server answered with status 404"
    );
}

#[tokio::test]
async fn a_request_that_changes_something_is_sent_once() {
    let (addr, log) = serve(|got| match got.uri.path() {
        "/items/1" => redirect(StatusCode::FOUND, "/items"),
        "/loop" => redirect(StatusCode::PERMANENT_REDIRECT, "/loop"),
        _ => "done".into_response(),
    })
    .await;
    let tool = HttpRequest::new(local()).unwrap();
    for (method, path, status) in [
        ("DELETE", "/items/1", 302),
        ("PUT", "/items/1", 302),
        ("POST", "/items/1", 302),
        ("POST", "/loop", 308),
    ] {
        let args = json!({"url": format!("http://{addr}{path}"), "method": method});
        let answer = request(&tool, args).await;
        assert_eq!(answer["status"], status);
        assert!(answer["headers"]["location"].is_string());
        let sent: Vec<_> = log.lock().unwrap().drain(..).collect();
        assert_eq!(sent.len(), 1, "{method} {path}: {sent:?}");
    }
    let args = json!({"url": format!("http://{addr}/items/1"), "method": "HEAD"});
    assert_eq!(request(&tool, args).await["status"], 200, "a HEAD goes on");
}

#[tokio::test]
async fn a_redirect_loop_ends_at_ten() {
    let (addr, log) = serve(|_| redirect(StatusCode::FOUND, "/again")).await;
    let args = json!({"url": format!("http://{addr}/")});
    let request = HttpRequest::new(local()).unwrap();
    let page = ReadUrl::new(local()).unwrap();
    for result in [call(&request, args.clone()).await, call(&page, args).await] {
        let err = result.unwrap_err();
        assert!(err.message().ends_with("too many redirects"), "{err}");
    }
    // Of each tool, the first request and ten more.
    assert_eq!(log.lock().unwrap().len(), 2 * 11);
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

#[tokio::test]
async fn compressed_bodies_are_read_and_cut_by_their_real_size() {
    let (addr, log) = serve(|got| {
        let mut body = match got.uri.path() {
            // 50 MB in some 50 KB.
            "/bomb" => gzip(&vec![b'a'; 50_000_000]),
            _ => gzip("<p>xin chào".as_bytes()),
        };
        match got.uri.path() {
            "/damaged" => body.truncate(body.len() - 4),
            "/padded" => body.extend([0; 512]),
            "/members" => body.extend(gzip(b"!")),
            _ => {}
        }
        let headers = [("content-encoding", "gzip"), ("content-type", "text/html")];
        if got.method == Method::HEAD {
            body.clear();
        }
        (headers, body).into_response()
    })
    .await;
    let url = |path: &str| json!({"url": format!("http://{addr}{path}")});
    let tool = HttpRequest::new(local()).unwrap().with_max_bytes(12);
    let page = ReadUrl::new(local()).unwrap();
    // 12 bytes: `à` takes two.
    assert_eq!(request_body(&tool, url("/")).await, "<p>xin chào");
    assert!(call(&page, url("/")).await.unwrap().ends_with("\nxin chào"));
    assert_eq!(log.lock().unwrap()[0].headers["accept-encoding"], "gzip");

    let bomb = request(&tool, url("/bomb")).await;
    assert_eq!(bomb["body"], "a".repeat(12));
    assert_eq!(bomb["truncated"], true);
    let whole = HttpRequest::new(local()).unwrap();
    assert_eq!(request_body(&whole, url("/padded")).await, "<p>xin chào");
    assert_eq!(request_body(&whole, url("/members")).await, "<p>xin chào!");
    let answer = request(&whole, url("/damaged")).await;
    assert_eq!(answer["status"], 200);
    assert_eq!(answer["body"], "[the compressed body is damaged]");
    let err = call(&page, url("/damaged")).await.unwrap_err();
    assert_eq!(err.message(), "read_url: the compressed body is damaged");
    let mut head = url("/");
    head["method"] = json!("HEAD");
    assert_eq!(request_body(&tool, head).await, "");
}

/// `suada-agent` drops results over 50 000 characters.
#[tokio::test]
async fn no_answer_is_too_long_for_the_agent() {
    let (addr, _) = serve(|got| {
        let part = match got.uri.path() {
            "/quotes" => "\"0\",",
            "/controls" => "\u{1}",
            _ => "a",
        };
        let header = |c: &str| header::HeaderValue::from_str(&c.repeat(3000)).unwrap();
        let headers = [
            (header::LOCATION, header("\"")),
            (header::ETAG, header("\"")),
            (header::CONTENT_TYPE, header("a")),
        ];
        (headers, part.repeat(50_000)).into_response()
    })
    .await;
    let tool = HttpRequest::new(local()).unwrap();
    for path in ["quotes", "controls", "plain"] {
        let url = format!("http://{addr}/{path}?{}", "q".repeat(5000));
        let text = call(&tool, json!({"url": url})).await.unwrap();
        assert!(
            (40_000..50_000).contains(&text.len()),
            "{path}: {}",
            text.len()
        );
        assert!(text.ends_with("\"truncated\":true}"), "{path}");
    }
}

/// A proxy set in the environment would see each request in place of its
/// host, unchecked. The environment is the process's, so this test runs
/// itself in another one.
#[tokio::test]
async fn a_proxy_in_the_environment_is_not_used() {
    const NAME: &str = "a_proxy_in_the_environment_is_not_used";
    if std::env::var_os("SUADA_TEST_BEHIND_PROXY").is_some() {
        let (addr, _) = serve(|_| "direct".into_response()).await;
        let args = json!({"url": format!("http://{addr}/")});
        let tool = HttpRequest::new(local()).unwrap();
        assert_eq!(request_body(&tool, args.clone()).await, "direct");
        // The proxy is one that reqwest does use when let.
        let plain = reqwest::Client::new().get(args["url"].as_str().unwrap());
        assert!(plain.send().await.is_err());
        return;
    }
    let proxy = format!("http://{NOBODY}");
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", NAME])
        .env("SUADA_TEST_BEHIND_PROXY", "1")
        .env("HTTP_PROXY", &proxy)
        .env("http_proxy", &proxy)
        .env_remove("NO_PROXY")
        .env_remove("no_proxy")
        .output()
        .unwrap();
    let output = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success(), "{output}");
    assert!(output.contains("1 passed"), "{output}");
}

#[tokio::test]
async fn a_name_that_does_not_resolve_is_said_to_be_the_problem() {
    // Longer than a name's part may be, so no server is asked.
    let args = json!({"url": format!("http://{}.test/", "a".repeat(64))});
    let tool = HttpRequest::new(Egress::public()).unwrap();
    let err = call(&tool, args).await.unwrap_err();
    assert!(err.message().contains("could not be resolved"), "{err}");
}

#[tokio::test]
async fn a_server_that_goes_quiet_ends_the_call_in_time() {
    let (addr, _) = serve(|_| {
        // Headers, then a body that never comes.
        Response::new(Body::from_stream(futures_util::stream::pending::<
            Result<Bytes, std::io::Error>,
        >()))
    })
    .await;
    let args = json!({"url": format!("http://{addr}/")});
    let limit = Duration::from_millis(100);
    let request = HttpRequest::new(local()).unwrap().with_timeout(limit);
    let page = ReadUrl::new(local()).unwrap().with_timeout(limit);
    let started = std::time::Instant::now();
    for result in [call(&request, args.clone()).await, call(&page, args).await] {
        assert_eq!(result.unwrap_err().kind(), ToolErrorKind::Timeout);
    }
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn a_host_that_is_down_is_transient_and_its_url_is_not_logged() {
    let tool = HttpRequest::new(local()).unwrap();
    let args = json!({"url": format!("http://{NOBODY}/?token=secret")});
    let err = call(&tool, args).await.unwrap_err();
    assert_eq!(err.kind(), ToolErrorKind::Transient);
    assert!(!format!("{err:?}").contains("secret"), "{err:?}");
}

#[tokio::test]
async fn a_page_is_read_as_text() {
    let html = "<title>T</title><script>x</script><p>One<p>Two";
    let (addr, log) = serve(move |_| ([("content-type", "text/html")], html).into_response()).await;
    let page = ReadUrl::new(local()).unwrap();
    assert!(page.descriptor().read_only && !page.descriptor().requires_confirmation);
    let args = json!({"url": format!("http://{addr}/")});
    let text = call(&page, args.clone()).await.unwrap();
    assert_eq!(
        text,
        format!("Source URL: http://{addr}/\nTitle: T\n\nContent:\nOne\nTwo")
    );
    call(&page.with_user_agent("mine/1"), args).await.unwrap();
    let agents: Vec<_> = log
        .lock()
        .unwrap()
        .iter()
        .map(|got| got.headers["user-agent"].to_str().unwrap().to_owned())
        .collect();
    assert!(agents[0].contains("suada/"), "{agents:?}");
    assert_eq!(agents[1], "mine/1");
}

#[tokio::test]
async fn tavily_is_asked_with_the_key_in_a_header() {
    let (addr, log) = serve(|got| {
        let status = match got.uri.path() {
            "/ok/search" => 200,
            path => path[1..4].parse().unwrap(),
        };
        let body = r#"{"answer":"","results":[
            {"title":"T","url":"https://t","content":"c","score":0.9,"published_date":null},
            {"url":"https://u"},{"title":"no url"},{"url":null}]}"#;
        let location = [(header::LOCATION, "/ok/search")];
        (StatusCode::from_u16(status).unwrap(), location, body).into_response()
    })
    .await;
    let tavily = Tavily::new(" tvly-secret ").unwrap();
    assert!(!format!("{tavily:?}").contains("secret"));
    let mut query = SearchQuery::new("rust");
    query.topic = SearchTopic::News;
    query.within = Some(TimeRange::Week);
    query.max_results = 100;

    let ok = tavily.clone().with_base_url(format!("http://{addr}/ok/"));
    let found = ok.search(&query).await.unwrap();
    assert_eq!(found.answer, None);
    let urls: Vec<_> = found.hits.iter().map(|hit| hit.url.as_str()).collect();
    assert_eq!(urls, ["https://t", "https://u"]);
    let got = log.lock().unwrap()[0].clone();
    assert_eq!(got.headers["authorization"], "Bearer tvly-secret");
    let body: Value = serde_json::from_str(&got.body).unwrap();
    assert_eq!(
        body,
        json!({
            "query": "rust", "search_depth": "basic", "include_answer": true,
            "max_results": 20, "topic": "news", "time_range": "week",
        })
    );

    for (status, kind) in [
        (400, ToolErrorKind::User),
        (401, ToolErrorKind::Permanent),
        (429, ToolErrorKind::Transient),
        (432, ToolErrorKind::Permanent),
        (500, ToolErrorKind::Transient),
        (302, ToolErrorKind::Permanent),
    ] {
        let backend = tavily
            .clone()
            .with_base_url(format!("http://{addr}/{status}"));
        assert_eq!(
            backend.search(&query).await.unwrap_err().kind(),
            kind,
            "{status}"
        );
    }
    for key in ["", "  ", "a\nb"] {
        assert!(Tavily::new(key).is_err());
    }
}
