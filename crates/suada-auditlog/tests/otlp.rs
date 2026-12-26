//! [`OtlpSink`] against a collector in this process, over both protocols:
//! what arrives, that it verifies, and that a record the collector did not
//! store is an error.
#![cfg(all(feature = "http", feature = "grpc"))]
#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

use std::collections::VecDeque;
use std::io::Read as _;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::IntoResponse as _;
use opentelemetry_proto::tonic::collector::logs::v1::logs_service_server::{
    LogsService, LogsServiceServer,
};
use opentelemetry_proto::tonic::collector::logs::v1::{
    ExportLogsPartialSuccess, ExportLogsServiceRequest, ExportLogsServiceResponse,
};
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use opentelemetry_proto::tonic::logs::v1::LogRecord;
use prost::Message as _;
use suada_auditlog::{Actor, AuditLog, Custom, Error, Event, OtlpError, OtlpProtocol, OtlpSink};
use tokio::io::AsyncReadExt as _;
use tokio::net::{TcpListener, TcpStream};
use tonic::codec::CompressionEncoding;
use tonic::{Request, Response, Status};

/// How a collector answers; the last one repeats.
#[derive(Debug, Clone, Copy)]
enum Answer {
    Store,
    /// Takes the request, rejects one record.
    RejectOne,
    Overloaded,
    Refuse,
    /// 200, but not from a collector.
    LoginPage,
}

#[derive(Default)]
struct State {
    answers: VecDeque<Answer>,
    requests: Vec<ExportLogsServiceRequest>,
    token: Vec<Option<String>>,
}

#[derive(Clone, Default)]
struct Collector(Arc<Mutex<State>>);

impl Collector {
    fn take(&self, request: ExportLogsServiceRequest, token: Option<String>) -> Answer {
        let mut state = self.0.lock().unwrap();
        state.requests.push(request);
        state.token.push(token);
        if state.answers.len() > 1 {
            state.answers.pop_front().unwrap()
        } else {
            state.answers[0]
        }
    }

    fn records(&self) -> Vec<LogRecord> {
        let state = self.0.lock().unwrap();
        let scopes = state
            .requests
            .iter()
            .flat_map(|r| &r.resource_logs[0].scope_logs);
        scopes.flat_map(|s| s.log_records.clone()).collect()
    }

    fn requests(&self) -> usize {
        self.0.lock().unwrap().requests.len()
    }
}

fn response(rejected: i64) -> ExportLogsServiceResponse {
    ExportLogsServiceResponse {
        partial_success: Some(ExportLogsPartialSuccess {
            rejected_log_records: rejected,
            error_message: "too old".into(),
        }),
    }
}

#[tonic::async_trait]
impl LogsService for Collector {
    async fn export(
        &self,
        request: Request<ExportLogsServiceRequest>,
    ) -> Result<Response<ExportLogsServiceResponse>, Status> {
        let token = request.metadata().get("authorization");
        let token = token.map(|v| v.to_str().unwrap().to_owned());
        match self.take(request.into_inner(), token) {
            Answer::Store => Ok(Response::new(ExportLogsServiceResponse::default())),
            Answer::RejectOne => Ok(Response::new(response(1))),
            Answer::Overloaded => Err(Status::unavailable("busy")),
            Answer::Refuse | Answer::LoginPage => Err(Status::permission_denied("no")),
        }
    }
}

/// A collector that gives `answers`, and its URL.
async fn collector(protocol: OtlpProtocol, answers: &[Answer]) -> (Collector, String) {
    let collector = Collector::default();
    collector.0.lock().unwrap().answers = answers.iter().copied().collect();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let state = collector.clone();
    if protocol == OtlpProtocol::Grpc {
        let service = LogsServiceServer::new(state).accept_compressed(CompressionEncoding::Gzip);
        // As a grpc-go server, the usual collector, does: an answer to a
        // compressed request is compressed, whatever the client says it
        // can read.
        let service = service.send_compressed(CompressionEncoding::Gzip);
        let router = tonic::service::Routes::new(service).into_axum_router();
        let router = router.layer(axum::middleware::map_request(
            async |mut request: axum::extract::Request| {
                let headers = request.headers_mut();
                if let Some(encoding) = headers.get("grpc-encoding").cloned() {
                    headers.insert("grpc-accept-encoding", encoding);
                } else {
                    headers.remove("grpc-accept-encoding");
                }
                request
            },
        ));
        tokio::spawn(async move { axum::serve(listener, router).await });
        return (collector, url);
    }
    let app = Router::new().fallback(move |uri: Uri, headers: HeaderMap, body: Bytes| {
        assert_eq!(uri.path(), "/v1/logs");
        let mut raw = Vec::new();
        if headers.contains_key("content-encoding") {
            flate2::read::GzDecoder::new(&body[..])
                .read_to_end(&mut raw)
                .unwrap();
        } else {
            raw = body.to_vec();
        }
        let token = headers.get("authorization");
        let token = token.map(|v| v.to_str().unwrap().to_owned());
        let request = ExportLogsServiceRequest::decode(&raw[..]).unwrap();
        let answer = match state.take(request, token) {
            Answer::Store => StatusCode::OK.into_response(),
            Answer::RejectOne => response(1).encode_to_vec().into_response(),
            Answer::Overloaded => {
                (StatusCode::SERVICE_UNAVAILABLE, [("retry-after", "0")]).into_response()
            }
            Answer::Refuse => (StatusCode::FORBIDDEN, "no").into_response(),
            Answer::LoginPage => "<html>Sign in</html>".into_response(),
        };
        async { answer }
    });
    tokio::spawn(async move { axum::serve(listener, app).await });
    (collector, url)
}

fn event() -> Event {
    Event::new(Actor::tenant("acme").with_actor("alice"), Custom::new("x"))
}

const PROTOCOLS: [OtlpProtocol; 2] = [OtlpProtocol::Http, OtlpProtocol::Grpc];

/// Records one event with a collector that gives `answers`.
async fn record(protocol: OtlpProtocol, answers: &[Answer]) -> (Collector, Result<(), Error>) {
    let (collector, url) = collector(protocol, answers).await;
    let sink = OtlpSink::builder(url)
        .protocol(protocol)
        .service_name("bot")
        .header("Authorization", "Bearer t")
        .gzip(true)
        .build()
        .unwrap();
    let log = AuditLog::builder(sink).build().unwrap();
    let result = log.record(&event()).await;
    log.close().await.unwrap();
    (collector, result)
}

#[tokio::test]
async fn a_record_arrives_with_its_identity() {
    for protocol in PROTOCOLS {
        let (collector, result) = record(protocol, &[Answer::Store]).await;
        result.unwrap();
        let records = collector.records();
        assert_eq!(records.len(), 1);
        let attribute = |key: &str| {
            let found = records[0].attributes.iter().find(|kv| kv.key == key);
            found.and_then(|kv| kv.value.clone()?.value)
        };
        let text = |s: &str| Some(Value::StringValue(s.to_owned()));
        assert_eq!(attribute("event.name"), text("suada.audit.Custom.v1"));
        assert_eq!(attribute("suada.audit.tenant_id"), text("acme"));
        assert_eq!(attribute("suada.audit.sequence"), Some(Value::IntValue(1)));
        assert_eq!(attribute("suada.audit.signature"), None);
        let Some(Value::StringValue(body)) = records[0].body.clone().unwrap().value else {
            panic!("the body is text");
        };
        assert!(body.contains(r#""actor_id":"alice""#), "{body}");
        let state = collector.0.lock().unwrap();
        assert_eq!(state.token, [Some("Bearer t".to_owned())]);
        let resource = state.requests[0].resource_logs[0].resource.clone().unwrap();
        assert_eq!(resource.attributes[0].key, "service.name");
    }
}

#[tokio::test]
async fn an_overloaded_collector_is_tried_again_with_the_same_record() {
    for protocol in PROTOCOLS {
        let answers = [Answer::Overloaded, Answer::Overloaded, Answer::Store];
        let (collector, result) = record(protocol, &answers).await;
        result.unwrap();
        let records = collector.records();
        assert_eq!(records.len(), 3);
        assert_eq!(records[0].attributes, records[2].attributes);

        let (collector, result) = record(protocol, &[Answer::Overloaded]).await;
        result.unwrap_err();
        assert_eq!(collector.requests(), 3, "{protocol:?} gives up");
    }
}

#[tokio::test]
async fn a_record_not_stored_is_an_error() {
    let failed = |result: Result<(), Error>| match result {
        Err(Error::Write(err)) => err,
        other => panic!("{other:?}"),
    };
    for protocol in PROTOCOLS {
        let (_, result) = record(protocol, &[Answer::RejectOne]).await;
        let err = failed(result);
        let err = err.downcast_ref::<OtlpError>().unwrap();
        assert!(
            matches!(err, OtlpError::Rejected { rejected: 1, message } if message == "too old"),
            "{err}"
        );
        let (collector, result) = record(protocol, &[Answer::Refuse]).await;
        let err = failed(result);
        let err = err.downcast_ref::<OtlpError>().unwrap();
        assert!(matches!(err, OtlpError::Refused { .. }), "{err}");
        assert_eq!(collector.requests(), 1, "a refusal is final");
    }
    let (_, result) = record(OtlpProtocol::Http, &[Answer::LoginPage]).await;
    failed(result);
}

#[tokio::test]
async fn nobody_listening_is_an_error() {
    // Bound and dropped: nothing listens there.
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", free.local_addr().unwrap());
    drop(free);
    for protocol in PROTOCOLS {
        let sink = OtlpSink::builder(&url).protocol(protocol).build().unwrap();
        let log = AuditLog::builder(sink).build().unwrap();
        let Err(Error::Write(err)) = log.record(&event()).await else {
            panic!("recorded with nobody there");
        };
        assert!(
            matches!(err.downcast_ref(), Some(OtlpError::Transport(_))),
            "{err}"
        );
    }
}

#[test]
fn unusable_settings_are_refused_when_built() {
    let build = |sink: suada_auditlog::OtlpSinkBuilder| sink.build().unwrap_err().to_string();
    let https = || OtlpSink::builder("https://c");
    assert!(build(OtlpSink::builder("c:4318")).contains("endpoint"));
    assert!(build(OtlpSink::builder("https://u:hush@c")).contains("use a header"));
    assert!(build(OtlpSink::builder("http://c").ca_certificate("x")).contains("https://"));
    assert!(build(https().ca_certificate("x")).contains("ca_certificate"));
    assert!(build(https().client_identity("x", "y")).contains("client_identity"));
    assert!(build(https().header("a b", "x")).contains("header"));
    assert!(build(https().protocol(OtlpProtocol::Grpc)).contains("runtime"));
    let shown = OtlpSink::builder("https://u:hush@c?t=hush").header("authorization", "hush");
    let shown = format!("{shown:?}");
    for odd in [
        "u:hush@c:4318",
        "https://u:hu?sh@c",
        "https://hush:hu#sh@c",
        "https://c/in?user=me@corp.com&token=hush",
    ] {
        let shown = format!("{:?}", OtlpSink::builder(odd));
        assert!(!shown.contains("hu"), "{shown}");
    }
    assert!(!shown.contains("hush"), "{shown}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_connection_that_went_dead_is_left_for_a_new_one() {
    for protocol in PROTOCOLS {
        let (collector, url) = collector(protocol, &[Answer::Store]).await;
        let upstream = url.trim_start_matches("http://").to_owned();
        let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", proxy.local_addr().unwrap());
        // Once cut, the first connection stays open and carries nothing.
        let (cut, is_cut) = tokio::sync::watch::channel(false);
        tokio::spawn(async move {
            let mut first = true;
            while let Ok((mut near, _)) = proxy.accept().await {
                let mut far = TcpStream::connect(&upstream).await.unwrap();
                let mut cut = is_cut.clone();
                let dies = std::mem::take(&mut first);
                tokio::spawn(async move {
                    let severed = async { cut.wait_for(|cut| *cut && dies).await.is_ok() };
                    tokio::select! {
                        _ = tokio::io::copy_bidirectional(&mut near, &mut far) => {}
                        _ = severed => {}
                    }
                    if dies {
                        // Holds both ends open.
                        std::future::pending::<()>().await;
                    }
                });
            }
        });
        let sink = OtlpSink::builder(url)
            .protocol(protocol)
            .timeout(Duration::from_millis(300))
            .build()
            .unwrap();
        let log = AuditLog::builder(sink).build().unwrap();
        log.record(&event()).await.unwrap();
        cut.send(true).unwrap();
        log.record(&event()).await.unwrap();
        assert_eq!(collector.requests(), 2, "{protocol:?}");
    }
}

#[tokio::test]
async fn http_never_offers_the_protocol_that_keeps_dead_connections() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("https://{}", listener.local_addr().unwrap());
    let sink = OtlpSink::builder(url).protocol(OtlpProtocol::Http);
    let log = AuditLog::builder(sink.build().unwrap()).build().unwrap();
    log.offer(&event()).unwrap();
    let (mut client, _) = listener.accept().await.unwrap();
    // The first message of TLS names in the clear what may be spoken inside.
    let mut head = [0; 5];
    client.read_exact(&mut head).await.unwrap();
    assert_eq!(head[0], 0x16, "a handshake");
    let mut hello = vec![0; usize::from(u16::from_be_bytes([head[3], head[4]]))];
    client.read_exact(&mut hello).await.unwrap();
    assert!(!hello.windows(3).any(|w| w == b"\x02h2"));
}
