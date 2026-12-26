//! [`Telemetry`] against a collector in this process: what an agent's run
//! puts on the wire over OTLP (HTTP and gRPC), and that nothing is lost at shutdown.
#![cfg(all(feature = "http", feature = "grpc"))]
#![expect(clippy::unwrap_used)] // clippy's test exemption skips helpers.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Bytes;
use axum::http::Uri;
use opentelemetry_proto::tonic::collector::metrics::v1::metrics_service_server::{
    MetricsService, MetricsServiceServer,
};
use opentelemetry_proto::tonic::collector::metrics::v1::{
    ExportMetricsServiceRequest, ExportMetricsServiceResponse,
};
use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::{
    TraceService, TraceServiceServer,
};
use opentelemetry_proto::tonic::collector::trace::v1::{
    ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use prost::Message as _;
use suada_agent::Agent;
use suada_core::{Message, TokenUsage};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_telemetry::{Protocol, Telemetry};
use tonic::{Request, Response, Status};
use tracing_subscriber::layer::SubscriberExt as _;

/// A collector that speaks gRPC, whose traces go to the same place.
#[tonic::async_trait]
impl TraceService for Kept {
    async fn export(
        &self,
        request: Request<ExportTraceServiceRequest>,
    ) -> Result<Response<ExportTraceServiceResponse>, Status> {
        let body = request.into_inner().encode_to_vec().into();
        self.0.lock().unwrap().push(("/v1/traces".to_owned(), body));
        Ok(Response::new(ExportTraceServiceResponse::default()))
    }
}

#[tonic::async_trait]
impl MetricsService for Kept {
    async fn export(
        &self,
        _: Request<ExportMetricsServiceRequest>,
    ) -> Result<Response<ExportMetricsServiceResponse>, Status> {
        Ok(Response::new(ExportMetricsServiceResponse::default()))
    }
}

#[derive(Clone)]
struct Kept(Requests);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn spans_reach_a_grpc_collector() {
    let requests = Requests::default();
    let kept = Kept(Arc::clone(&requests));
    let mut routes = tonic::service::Routes::builder();
    routes.add_service(TraceServiceServer::new(kept.clone()));
    routes.add_service(MetricsServiceServer::new(kept));
    let app = routes.routes().into_axum_router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });

    let telemetry = Telemetry::builder()
        .endpoint(url)
        .protocol(Protocol::Grpc)
        .build()
        .unwrap();
    let subscriber = tracing_subscriber::registry().with(telemetry.layer());
    tracing::subscriber::with_default(subscriber, || {
        tracing::info_span!("work").in_scope(|| {});
    });
    telemetry.shutdown().await.unwrap();
    let body = requests.lock().unwrap()[0].1.clone();
    let traces = ExportTraceServiceRequest::decode(body).unwrap();
    assert_eq!(
        traces.resource_spans[0].scope_spans[0].spans[0].name,
        "work"
    );
}

type Requests = Arc<Mutex<Vec<(String, Bytes)>>>;

/// A collector that keeps what it is sent, and its base URL.
async fn collector() -> (String, Requests) {
    let requests = Requests::default();
    let kept = Arc::clone(&requests);
    let app = Router::new().fallback(move |uri: Uri, body: Bytes| {
        kept.lock().unwrap().push((uri.path().to_owned(), body));
        async {}
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    (url, requests)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_reaches_the_collector_by_shutdown() {
    let (url, requests) = collector().await;
    let telemetry = Telemetry::builder()
        .service_name("support-bot")
        .resource_attribute("service.version", "1.2.3")
        .endpoint(url)
        .protocol(Protocol::Http)
        .build()
        .unwrap();
    assert!(telemetry.is_enabled());
    let subscriber = tracing_subscriber::registry().with(telemetry.layer());
    let guard = tracing::subscriber::set_default(subscriber);
    let llm = ScriptedProvider::new([Turn::text("Hello!").with_usage(TokenUsage::new(10, 2))])
        .with_target("anthropic", "big");
    let agent = Agent::builder(Arc::new(llm), Arc::new(InMemorySessions::new())).build();
    // On this thread, where the subscriber is.
    futures_executor::block_on(agent.answer("s1", Message::user("hi"))).unwrap();
    tracing::debug_span!("too_fine").in_scope(|| {});
    drop(guard);
    telemetry.shutdown().await.unwrap();

    let requests = requests.lock().unwrap();
    let body = |path: &str| &requests.iter().find(|(p, _)| p == path).unwrap().1;
    let traces = ExportTraceServiceRequest::decode(body("/v1/traces").clone()).unwrap();
    let resource = &traces.resource_spans[0];
    let about = format!("{:?}", resource.resource);
    assert!(
        about.contains("support-bot") && about.contains("1.2.3"),
        "{about}"
    );
    let spans = &resource.scope_spans[0].spans;
    let mut names: Vec<&str> = spans.iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["chat big", "invoke_agent"]);

    let metrics = ExportMetricsServiceRequest::decode(body("/v1/metrics").clone()).unwrap();
    let metrics = &metrics.resource_metrics[0].scope_metrics[0].metrics;
    assert!(
        metrics
            .iter()
            .any(|m| m.name == "gen_ai.invoke_agent.duration")
    );
}

#[tokio::test]
async fn an_unreachable_collector_is_reported_at_shutdown_only() {
    // Bound and dropped: nothing listens there.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let telemetry = Telemetry::builder()
        .endpoint(format!("http://127.0.0.1:{port}"))
        .protocol(Protocol::Http)
        .build()
        .unwrap();
    let subscriber = tracing_subscriber::registry().with(telemetry.layer());
    tracing::subscriber::with_default(subscriber, || {
        tracing::info_span!("work").in_scope(|| {});
    });
    assert!(telemetry.shutdown().await.is_err());
}

#[tokio::test]
async fn a_quiet_collector_does_not_hold_the_program_up() {
    // Accepts, by its backlog, and never answers.
    let quiet = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    for protocol in [Protocol::Http, Protocol::Grpc] {
        let telemetry = Telemetry::builder()
            .endpoint(format!("http://{}", quiet.local_addr().unwrap()))
            .protocol(protocol)
            .build()
            .unwrap();
        let subscriber = tracing_subscriber::registry().with(telemetry.layer());
        tracing::subscriber::with_default(subscriber, || {
            tracing::info_span!("work").in_scope(|| {});
        });
        let start = Instant::now();
        let limit = Duration::from_millis(200);
        let result = telemetry.shutdown_within(limit).await;
        assert!(result.is_err(), "{protocol}: lost in silence");
        // Both signals side by side, not one after the other for longer.
        assert!(start.elapsed() < Duration::from_secs(2), "{protocol}");
    }
}
