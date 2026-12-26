//! [`OtlpSink`]: records as OpenTelemetry logs, to a collector.

mod env;
#[cfg(feature = "grpc")]
mod grpc;
#[cfg(feature = "http")]
mod http;

use std::fmt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use opentelemetry_proto::tonic::collector::logs::v1::{
    ExportLogsServiceRequest, ExportLogsServiceResponse,
};
use opentelemetry_proto::tonic::common::v1::{
    AnyValue, InstrumentationScope, KeyValue, any_value::Value,
};
use opentelemetry_proto::tonic::logs::v1::{LogRecord, ResourceLogs, ScopeLogs, SeverityNumber};
use opentelemetry_proto::tonic::resource::v1::Resource;
use suada_core::BoxFuture;

use crate::error::{Error, SinkError};
use crate::event::SCHEMA_VERSION;
use crate::record::Record;
use crate::sink::Sink;

/// The instrumentation scope of every record.
pub(crate) const SCOPE: &str = "suada-auditlog";

const ATTEMPT_TIMEOUT: Duration = Duration::from_secs(10);
const ATTEMPTS: u32 = 3;
const FIRST_BACKOFF: Duration = Duration::from_millis(100);
/// The longest wait a collector may ask for: later records wait as long.
#[cfg(feature = "http")]
const MAX_BACKOFF: Duration = Duration::from_secs(10);

/// How records travel to the collector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OtlpProtocol {
    /// Protobuf over HTTP, usually on port 4318 (feature `http`).
    Http,
    /// gRPC, usually on port 4317 (feature `grpc`).
    Grpc,
}

impl OtlpProtocol {
    const DEFAULT: Self = if cfg!(feature = "http") {
        Self::Http
    } else {
        Self::Grpc
    };
}

/// Why a collector did not store records; found with
/// [`SinkError::downcast_ref`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OtlpError {
    /// The collector could not be reached, or its answer not read.
    #[error("otlp: reaching the collector")]
    Transport(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// No answer within the [`timeout`](OtlpSinkBuilder::timeout).
    #[error("otlp: no answer from the collector in time")]
    Timeout,
    /// The collector refused the request.
    #[error("otlp: collector answered {status}")]
    Refused {
        /// The HTTP status, or the gRPC code.
        status: String,
        /// The start of what it said. Not in the error's text: it may quote
        /// a record.
        message: String,
    },
    /// The collector took the request, but not every record in it. Which
    /// ones it does not say.
    #[error("otlp: collector rejected {rejected} records")]
    Rejected {
        /// How many.
        rejected: i64,
        /// The start of why. Not in the error's text: it may quote a record.
        message: String,
    },
}

/// Sends records to an OpenTelemetry collector as log records: the event's
/// JSON as the body, its name, tenant, number and signature as attributes.
///
/// A collector that is down or overloaded is tried three times, ten seconds
/// each unless [set](OtlpSinkBuilder::timeout), as it asks or with a doubling
/// wait. A record it takes the request for but rejects is an error.
///
/// ```no_run
/// use suada_auditlog::{AuditLog, OtlpSink, SigningKey};
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sink = OtlpSink::builder("https://collector.internal:4318")
///     .service_name("support-bot")
///     .header("authorization", "Bearer ...")
///     .build()?;
/// let key = SigningKey::new(std::env::var("AUDIT_KEY")?)?;
/// let log = AuditLog::builder(sink).signing_key(key).build()?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct OtlpSink {
    transport: Transport,
    resource: Resource,
    timeout: Duration,
}

#[derive(Debug)]
enum Transport {
    #[cfg(feature = "http")]
    Http(http::Http),
    #[cfg(feature = "grpc")]
    Grpc(Box<grpc::Grpc>),
}

/// An attempt that failed.
struct Failure {
    error: OtlpError,
    retry: Retry,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Retry {
    Never,
    /// When the backoff says.
    Backoff,
    /// When the collector says.
    #[cfg(feature = "http")]
    After(Duration),
}

impl OtlpSink {
    /// Starts configuring a sink for the collector at `endpoint`, such as
    /// `https://collector.internal:4318`. Over HTTP, `/v1/logs` is added to
    /// it.
    pub fn builder(endpoint: impl Into<String>) -> OtlpSinkBuilder {
        OtlpSinkBuilder {
            endpoint: endpoint.into(),
            protocol: None,
            headers: Vec::new(),
            gzip: false,
            tls: Tls::default(),
            resource: Vec::new(),
            timeout: ATTEMPT_TIMEOUT,
        }
    }

    fn request(&self, records: &[Record]) -> ExportLogsServiceRequest {
        let observed = nanos(SystemTime::now());
        ExportLogsServiceRequest {
            resource_logs: vec![ResourceLogs {
                resource: Some(self.resource.clone()),
                scope_logs: vec![ScopeLogs {
                    scope: Some(InstrumentationScope {
                        name: SCOPE.to_owned(),
                        version: SCHEMA_VERSION.to_owned(),
                        ..InstrumentationScope::default()
                    }),
                    log_records: records.iter().map(|r| log_record(r, observed)).collect(),
                    schema_url: String::new(),
                }],
                schema_url: String::new(),
            }],
        }
    }

    async fn export(&self, request: ExportLogsServiceRequest) -> Result<(), OtlpError> {
        match &self.transport {
            #[cfg(feature = "http")]
            Transport::Http(http) => {
                // Once, not per attempt.
                let body = http.encode(request).await?;
                self.attempts(|| http.export(body.clone()), || {}).await
            }
            #[cfg(feature = "grpc")]
            Transport::Grpc(grpc) => {
                let export = || grpc.export(&request);
                self.attempts(export, || grpc.reconnect()).await
            }
        }
    }

    /// Makes up to three attempts with `export`, calling `silent` after one
    /// that got no answer.
    async fn attempts<F>(&self, export: impl Fn() -> F, silent: impl Fn()) -> Result<(), OtlpError>
    where
        F: Future<Output = Result<ExportLogsServiceResponse, Failure>>,
    {
        let mut backoff = FIRST_BACKOFF;
        let mut attempt = 1;
        loop {
            let failure = match tokio::time::timeout(self.timeout, export()).await {
                Ok(Ok(response)) => return check(response),
                Ok(Err(failure)) => failure,
                Err(_) => {
                    silent();
                    Failure {
                        error: OtlpError::Timeout,
                        retry: Retry::Backoff,
                    }
                }
            };
            let wait = match failure.retry {
                Retry::Never => return Err(failure.error),
                Retry::Backoff => backoff,
                #[cfg(feature = "http")]
                Retry::After(wait) => wait.min(MAX_BACKOFF),
            };
            if attempt == ATTEMPTS {
                return Err(failure.error);
            }
            tokio::time::sleep(wait).await;
            attempt += 1;
            backoff *= 2;
        }
    }
}

impl Sink for OtlpSink {
    fn write<'a>(&'a self, records: &'a [Record]) -> BoxFuture<'a, Result<(), SinkError>> {
        Box::pin(async move {
            let request = self.request(records);
            self.export(request).await.map_err(SinkError::new)
        })
    }
}

/// A partial success is a failure here: some record was not stored.
fn check(response: ExportLogsServiceResponse) -> Result<(), OtlpError> {
    match response.partial_success {
        Some(partial) if partial.rejected_log_records > 0 => Err(OtlpError::Rejected {
            rejected: partial.rejected_log_records,
            message: excerpt(&partial.error_message),
        }),
        _ => Ok(()),
    }
}

/// The start of what a collector said: enough to tell what is wrong.
fn excerpt(text: &str) -> String {
    crate::event::clip(text.trim(), 256)
}

fn nanos(at: SystemTime) -> u64 {
    let since = at.duration_since(UNIX_EPOCH).unwrap_or_default();
    u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
}

fn log_record(record: &Record, observed: u64) -> LogRecord {
    let mut attributes = vec![
        text("event.name", &record.event_name),
        text("cloudevents.event_id", &record.event_id),
        text("cloudevents.event_type", &record.event_name),
        text("suada.audit.tenant_id", &record.tenant_id),
        text("suada.audit.stream", &record.stream),
        attribute(
            "suada.audit.sequence",
            Value::IntValue(i64::try_from(record.sequence).unwrap_or(i64::MAX)),
        ),
    ];
    if let Some(signature) = &record.signature {
        attributes.push(text("suada.audit.signature", signature));
    }
    let mut out = LogRecord {
        time_unix_nano: record.time.map_or(0, nanos),
        observed_time_unix_nano: observed,
        severity_number: SeverityNumber::Info.into(),
        severity_text: "INFO".to_owned(),
        body: Some(AnyValue {
            value: Some(Value::StringValue(record.body.clone())),
        }),
        attributes,
        event_name: record.event_name.clone(),
        ..LogRecord::default()
    };
    if let Some(trace) = record.trace {
        out.trace_id = trace.trace_id.to_be_bytes().to_vec();
        out.span_id = trace.span_id.to_be_bytes().to_vec();
        out.flags = trace.flags.into();
    }
    out
}

fn attribute(key: &str, value: Value) -> KeyValue {
    KeyValue {
        key: key.to_owned(),
        value: Some(AnyValue { value: Some(value) }),
        ..KeyValue::default()
    }
}

fn text(key: &str, value: &str) -> KeyValue {
    attribute(key, Value::StringValue(value.to_owned()))
}

/// PEM files to use in place of the platform's trust and no identity.
#[derive(Clone, Default)]
struct Tls {
    ca: Option<Vec<u8>>,
    /// Certificate, private key.
    identity: Option<(Vec<u8>, Vec<u8>)>,
}

impl Tls {
    const fn is_set(&self) -> bool {
        self.ca.is_some() || self.identity.is_some()
    }
}

/// Configures an [`OtlpSink`].
#[derive(Clone)]
#[must_use = "call `build`"]
pub struct OtlpSinkBuilder {
    endpoint: String,
    protocol: Option<OtlpProtocol>,
    headers: Vec<(String, String)>,
    gzip: bool,
    tls: Tls,
    resource: Vec<(String, String)>,
    timeout: Duration,
}

impl fmt::Debug for OtlpSinkBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: header values and the private key are secrets.
        let headers: Vec<&str> = self.headers.iter().map(|(name, _)| &**name).collect();
        f.debug_struct("OtlpSinkBuilder")
            .field("endpoint", &shown(&self.endpoint))
            .field("protocol", &self.protocol)
            .field("headers", &headers)
            .field("gzip", &self.gzip)
            .field("tls", &self.tls.is_set())
            .field("resource", &self.resource)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl OtlpSinkBuilder {
    /// How to talk to the collector: HTTP unless set, where that feature
    /// is on.
    pub const fn protocol(mut self, protocol: OtlpProtocol) -> Self {
        self.protocol = Some(protocol);
        self
    }

    /// Names the program (`service.name`).
    pub fn service_name(self, name: impl Into<String>) -> Self {
        self.resource_attribute("service.name", name)
    }

    /// Describes the program, once per write:
    /// `deployment.environment.name`, `service.instance.id`.
    pub fn resource_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.resource.push((key.into(), value.into()));
        self
    }

    /// Sends a header with every request, such as a token.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// How long one attempt may take; ten seconds by default.
    pub const fn timeout(mut self, limit: Duration) -> Self {
        self.timeout = limit;
        self
    }

    /// Compresses requests. Off by default.
    pub const fn gzip(mut self, yes: bool) -> Self {
        self.gzip = yes;
        self
    }

    /// Trusts only the certificate authorities in `pem`, in place of the
    /// platform's.
    pub fn ca_certificate(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.tls.ca = Some(pem.into());
        self
    }

    /// Presents a client certificate (mutual TLS), both in PEM.
    pub fn client_identity(
        mut self,
        certificate: impl Into<Vec<u8>>,
        private_key: impl Into<Vec<u8>>,
    ) -> Self {
        self.tls.identity = Some((certificate.into(), private_key.into()));
        self
    }

    /// The sink. It connects on the first write: a collector that is down
    /// is not an error here. Over gRPC it must be called in a tokio
    /// runtime.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for a setting that cannot be used.
    pub fn build(self) -> Result<OtlpSink, Error> {
        let secure = self.endpoint.starts_with("https://");
        if !secure && !self.endpoint.starts_with("http://") {
            return Err(config("endpoint", "needs http:// or https://"));
        }
        let authority = self.endpoint.split('/').nth(2).unwrap_or_default();
        if authority.contains('@') {
            // It would end up in logs, where the endpoint may be shown.
            return Err(config("endpoint", "holds credentials: use a header"));
        }
        if self.tls.is_set() && !secure {
            // It would be sent in the clear, whatever was intended.
            return Err(config("endpoint", "needs https:// to use certificates"));
        }
        let transport = match self.protocol.unwrap_or(OtlpProtocol::DEFAULT) {
            #[cfg(feature = "http")]
            OtlpProtocol::Http => Transport::Http(http::Http::new(&self)?),
            #[cfg(feature = "grpc")]
            OtlpProtocol::Grpc => Transport::Grpc(Box::new(grpc::Grpc::new(&self, secure)?)),
            #[cfg(not(all(feature = "http", feature = "grpc")))]
            _ => return Err(config("protocol", "needs a cargo feature that is off")),
        };
        let attributes = self.resource.iter().map(|(k, v)| text(k, v)).collect();
        Ok(OtlpSink {
            transport,
            resource: Resource {
                attributes,
                ..Resource::default()
            },
            timeout: self.timeout,
        })
    }
}

/// `endpoint` without what may be secret: credentials and the query. After
/// a `?` or `#`, an `@` may be of a password as well as of the query: then
/// nothing past the scheme is shown.
fn shown(endpoint: &str) -> String {
    let (scheme, rest) = match endpoint.split_once("://") {
        Some((scheme, rest)) => (format!("{scheme}://"), rest),
        None => (String::new(), endpoint),
    };
    let (base, query) = rest.split_at(rest.find(['?', '#']).unwrap_or(rest.len()));
    if query.contains('@') {
        return format!("{scheme}…");
    }
    let host = base.rsplit_once('@').map_or(base, |(_, host)| host);
    format!("{scheme}{host}")
}

fn config(name: &str, reason: impl fmt::Display) -> Error {
    Error::Config {
        name: name.to_owned(),
        reason: reason.to_string(),
    }
}
