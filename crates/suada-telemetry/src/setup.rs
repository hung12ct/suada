//! [`Telemetry`]: traces and metrics to an OTLP collector.

use std::sync::mpsc;
use std::time::Duration;
use std::{fmt, thread};

use opentelemetry::metrics::MeterProvider as _;
use opentelemetry::propagation::TextMapCompositePropagator;
use opentelemetry::trace::{Status, TracerProvider as _};
use opentelemetry::{KeyValue, global};
use opentelemetry_otlp::{ExporterBuildError, MetricExporter, SpanExporter, WithExportConfig as _};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::{OTelSdkError, OTelSdkResult};
use opentelemetry_sdk::metrics::SdkMeterProvider;
use opentelemetry_sdk::propagation::{BaggagePropagator, TraceContextPropagator};
use opentelemetry_sdk::trace::{self, SdkTracerProvider, SpanData};
use tokio::sync::oneshot;
use tracing::level_filters::LevelFilter;
use tracing::{Metadata, Subscriber};
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::Layer;
use tracing_subscriber::registry::LookupSpan;

use crate::{BaggageAttributes, MetricsLayer, SCOPE, trace_layer};

/// Telemetry could not be set up, or not flushed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A setting is not one this crate knows.
    #[error("telemetry: {name}: unsupported value {value:?}, want {want}")]
    Unsupported {
        /// The variable or builder method.
        name: String,
        /// What it was set to.
        value: String,
        /// The values it takes.
        want: &'static str,
    },
    /// The exporter's protocol needs a cargo feature that is off.
    #[error("telemetry: OTLP over {protocol} needs the {feature:?} feature")]
    MissingFeature {
        /// The protocol asked for.
        protocol: Protocol,
        /// The feature of `suada-telemetry` it needs.
        feature: &'static str,
    },
    /// The endpoint is not a URL. Without a scheme every export would fail
    /// later, and in silence.
    #[error("telemetry: {name}: endpoint {value:?} needs http:// or https://")]
    InvalidEndpoint {
        /// The variable or builder method.
        name: String,
        /// What it was set to, without credentials.
        value: String,
    },
    /// The exporter could not be built.
    #[error("telemetry: building the exporter")]
    Exporter(#[from] ExporterBuildError),
    /// What was still buffered could not be exported.
    #[error("telemetry: flushing {signal}")]
    Shutdown {
        /// `traces` or `metrics`.
        signal: &'static str,
        /// Why.
        source: OTelSdkError,
    },
}

/// How telemetry travels to the collector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Protocol {
    /// Protobuf over HTTP, usually on port 4318 (feature `http`).
    Http,
    /// gRPC, usually on port 4317 (feature `grpc`).
    Grpc,
}

impl Protocol {
    /// HTTP where it is built in: it passes more proxies.
    const DEFAULT: Self = if cfg!(feature = "http") {
        Self::Http
    } else {
        Self::Grpc
    };
}

impl fmt::Display for Protocol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Http => "http/protobuf",
            Self::Grpc => "grpc",
        })
    }
}

/// Traces and metrics of the process on their way to an OTLP collector.
///
/// Built from the standard variables, which [`TelemetryBuilder`] overrides.
/// Each signal is off, and costs nothing, unless an endpoint is set for it
/// (`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`,
/// `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`), so an unconfigured program never
/// dials a default collector. `OTEL_SDK_DISABLED=true` turns both off, and
/// `OTEL_TRACES_EXPORTER=none` or `OTEL_METRICS_EXPORTER=none` one.
/// `OTEL_EXPORTER_OTLP_PROTOCOL` picks `http/protobuf` (the default, where
/// the `http` feature is on) or `grpc`; the exporters read their headers,
/// timeout and compression, and the SDK its batching, sampling and
/// resource attributes, from their own variables.
///
/// Call [`shutdown`](Self::shutdown) before the program ends: it sends what
/// is still buffered.
#[must_use = "install its `layer`, and `shutdown` it at the end"]
pub struct Telemetry {
    traces: Option<SdkTracerProvider>,
    metrics: Option<SdkMeterProvider>,
}

impl fmt::Debug for Telemetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the exporters hold headers and the endpoint.
        f.debug_struct("Telemetry")
            .field("traces", &self.traces.is_some())
            .field("metrics", &self.metrics.is_some())
            .finish()
    }
}

impl Telemetry {
    /// Starts configuring.
    pub fn builder() -> TelemetryBuilder {
        TelemetryBuilder::default()
    }

    /// Whether anything is exported.
    pub const fn is_enabled(&self) -> bool {
        self.traces.is_some() || self.metrics.is_some()
    }

    /// The tracer provider, when traces are exported.
    pub const fn tracer_provider(&self) -> Option<&SdkTracerProvider> {
        self.traces.as_ref()
    }

    /// The meter provider, when metrics are exported.
    pub const fn meter_provider(&self) -> Option<&SdkMeterProvider> {
        self.metrics.as_ref()
    }

    /// The layer to add to the program's [`tracing_subscriber`] registry.
    /// It exports the program's own spans of level `INFO` and above along
    /// with the agent's, but not those of the HTTP stack underneath, which
    /// the export itself would keep producing. Without an endpoint it does
    /// nothing.
    pub fn layer<S>(&self) -> impl Layer<S> + use<S>
    where
        S: Subscriber + for<'a> LookupSpan<'a> + Send + Sync,
    {
        // Disabled layers are there all the same, behind a filter that lets
        // nothing through: a layer that is `None` says it wants no span at
        // all, and would silence the other one, or the program's own.
        let traces_on = self.traces.is_some();
        let traces = self.traces.clone().unwrap_or_else(|| {
            let nowhere = SdkTracerProvider::builder();
            nowhere.with_sampler(trace::Sampler::AlwaysOff).build()
        });
        let exported = filter_fn(move |meta| {
            traces_on && *meta.level() <= LevelFilter::INFO && !is_transport(meta)
        });
        let metrics_on = self.metrics.is_some();
        let metrics = self
            .metrics
            .clone()
            .unwrap_or_else(|| SdkMeterProvider::builder().build());
        // Without the filter the layer would ask for every span of every
        // level in the program, to ignore them.
        let agents = filter_fn(move |meta| {
            metrics_on && meta.is_span() && meta.target().starts_with("suada_agent")
        });
        // No level hints: right on top of a registry, some ways to compose
        // layers take the hint of one for all, and other layers would lose
        // their finer spans.
        Layer::and_then(
            trace_layer(traces.tracer(SCOPE)).with_filter(exported),
            MetricsLayer::new(&metrics.meter(SCOPE)).with_filter(agents),
        )
    }

    /// Makes the enabled providers the process-wide ones, for libraries
    /// that look there, and the W3C trace context and baggage the
    /// process-wide propagators, with which to read them from an inbound
    /// request's headers. Disabled ones leave the globals as they are.
    pub fn install_global(&self) {
        if let Some(traces) = &self.traces {
            global::set_tracer_provider(traces.clone());
            global::set_text_map_propagator(TextMapCompositePropagator::new(vec![
                Box::new(TraceContextPropagator::new()),
                Box::new(BaggagePropagator::new()),
            ]));
        }
        if let Some(metrics) = &self.metrics {
            global::set_meter_provider(metrics.clone());
        }
    }

    /// Sends what is still buffered and stops exporting, in ten seconds at
    /// most; the layer then does nothing. Spans that are still open are
    /// lost.
    ///
    /// Dropping `Telemetry` without it leaves the flush to whoever drops
    /// the last layer, on whatever thread that is, for up to seconds.
    ///
    /// # Errors
    ///
    /// As [`shutdown_within`](Self::shutdown_within).
    pub async fn shutdown(self) -> Result<(), Error> {
        self.shutdown_within(SHUTDOWN).await
    }

    /// [`shutdown`](Self::shutdown), giving up after `limit`.
    ///
    /// # Errors
    ///
    /// [`Error::Shutdown`] for the first signal that could not be flushed
    /// in time; the other one was flushed all the same, if it could.
    pub async fn shutdown_within(self, limit: Duration) -> Result<(), Error> {
        let Self { traces, metrics } = self;
        // Side by side: a quiet collector holds up both. The SDK's shutdown
        // drops the result of its own last export, so flush first.
        let traces = traces.map(|p| {
            flush("traces", limit, move || {
                p.force_flush().and(p.shutdown_with_timeout(limit))
            })
        });
        let metrics = metrics.map(|p| {
            flush("metrics", limit, move || {
                p.force_flush().and(p.shutdown_with_timeout(limit))
            })
        });
        // Both threads are at work already.
        let traces = match traces {
            Some(flushed) => flushed.await,
            None => Ok(()),
        };
        let metrics = match metrics {
            Some(flushed) => flushed.await,
            None => Ok(()),
        };
        traces.and(metrics)
    }
}

const SHUTDOWN: Duration = Duration::from_secs(10);

/// Runs `work`, which blocks its thread, and waits for it up to `limit`.
/// On threads of its own: a runtime would wait for a blocking task of its
/// pool before it ends, however late that is.
fn flush(
    signal: &'static str,
    limit: Duration,
    work: impl FnOnce() -> OTelSdkResult + Send + 'static,
) -> impl Future<Output = Result<(), Error>> {
    let (answer, wait) = oneshot::channel();
    let watch = move || {
        let (done, finished) = mpsc::channel();
        let result = thread::Builder::new()
            .name(format!("suada-flush-{signal}"))
            .spawn(move || {
                let _ = done.send(work());
            })
            .map_err(|err| OTelSdkError::InternalFailure(err.to_string()))
            .and_then(|_| match finished.recv_timeout(limit) {
                Ok(result) => result,
                Err(mpsc::RecvTimeoutError::Timeout) => Err(OTelSdkError::Timeout(limit)),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    Err(OTelSdkError::InternalFailure("the flush panicked".into()))
                }
            });
        let _ = answer.send(result);
    };
    let started = thread::Builder::new().spawn(watch);
    async move {
        let result = match started {
            Ok(_) => wait.await.unwrap_or(Err(OTelSdkError::Timeout(limit))),
            Err(err) => Err(OTelSdkError::InternalFailure(err.to_string())),
        };
        result.map_err(|source| Error::Shutdown { signal, source })
    }
}

/// Keeps a logged error from failing an agent's span. The layer sets the
/// status of a span to error when an `ERROR` event is logged in it, but the
/// agent's spans say themselves how their work ended: a tool that logs an
/// error, recovers and answers has not failed.
#[derive(Debug)]
struct OwnStatus(SpanExporter);

impl OwnStatus {
    fn correct(span: &mut SpanData) {
        let has = |key: &str| span.attributes.iter().any(|kv| kv.key.as_str() == key);
        if span.status == Status::error("") && has("suada.outcome") && !has("error.type") {
            span.status = Status::Unset;
        }
    }
}

impl trace::SpanExporter for OwnStatus {
    async fn export(&self, mut batch: Vec<SpanData>) -> OTelSdkResult {
        batch.iter_mut().for_each(Self::correct);
        self.0.export(batch).await
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        self.0.shutdown_with_timeout(timeout)
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.0.force_flush()
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.0.set_resource(resource);
    }
}

/// Whether a span is of the stack that carries the export.
fn is_transport(meta: &Metadata<'_>) -> bool {
    let root = meta.target().split("::").next().unwrap_or_default();
    matches!(
        root,
        "h2" | "hyper"
            | "hyper_util"
            | "opentelemetry_otlp"
            | "reqwest"
            | "rustls"
            | "tonic"
            | "tower"
    )
}

/// Configures [`Telemetry`]. What is set here beats the environment.
#[derive(Clone, Default)]
#[must_use = "call `build`"]
pub struct TelemetryBuilder {
    service_name: Option<String>,
    endpoint: Option<String>,
    protocol: Option<Protocol>,
    attributes: Vec<KeyValue>,
    baggage_keys: Vec<String>,
}

impl fmt::Debug for TelemetryBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the endpoint may hold a secret.
        f.debug_struct("TelemetryBuilder")
            .field("service_name", &self.service_name)
            .field("endpoint", &self.endpoint.as_deref().map(shown))
            .field("protocol", &self.protocol)
            .field("attributes", &self.attributes)
            .field("baggage_keys", &self.baggage_keys)
            .finish()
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

impl TelemetryBuilder {
    /// Names the program (`service.name`); otherwise `OTEL_SERVICE_NAME`
    /// does.
    pub fn service_name(mut self, name: impl Into<String>) -> Self {
        self.service_name = Some(name.into());
        self
    }

    /// The collector's address for both signals, such as
    /// `http://localhost:4318`: over HTTP each signal's path is added to
    /// it.
    pub fn endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = Some(url.into());
        self
    }

    /// How to talk to the collector.
    pub const fn protocol(mut self, protocol: Protocol) -> Self {
        self.protocol = Some(protocol);
        self
    }

    /// Adds an attribute of the program itself, exported once per batch:
    /// `deployment.environment.name`, `service.version`.
    pub fn resource_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes
            .push(KeyValue::new(key.into(), value.into()));
        self
    }

    /// Copies the W3C baggage members named `keys` onto every span; see
    /// [`BaggageAttributes`].
    pub fn baggage_keys(mut self, keys: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.baggage_keys = keys.into_iter().map(Into::into).collect();
        self
    }

    /// Resolves the settings and starts the exporters. Over gRPC it must
    /// be called in a tokio runtime.
    ///
    /// # Errors
    ///
    /// A setting that is not supported, or an exporter that cannot be
    /// built. An unreachable collector is not one: exports fail in the
    /// background, and the program carries on.
    pub fn build(self) -> Result<Telemetry, Error> {
        // Lossy: a value that is not Unicode is refused as unsupported
        // further on, not taken for unset.
        self.build_with(&|name| Some(std::env::var_os(name)?.to_string_lossy().into_owned()))
    }

    fn build_with(self, env: Env<'_>) -> Result<Telemetry, Error> {
        let traces = self.plan(env, Signal::Traces)?;
        let metrics = self.plan(env, Signal::Metrics)?;
        let mut resource = Resource::builder().with_attributes(self.attributes);
        if let Some(name) = self.service_name {
            resource = resource.with_service_name(name);
        }
        let resource = resource.build();
        // Both exporters before either provider, whose drop would block.
        let traces = traces.map(Plan::span_exporter).transpose()?;
        let metrics = metrics.map(Plan::metric_exporter).transpose()?;
        Ok(Telemetry {
            traces: traces.map(|exporter| {
                let mut provider = SdkTracerProvider::builder().with_resource(resource.clone());
                if !self.baggage_keys.is_empty() {
                    let baggage = BaggageAttributes::new(self.baggage_keys);
                    provider = provider.with_span_processor(baggage);
                }
                provider.with_batch_exporter(OwnStatus(exporter)).build()
            }),
            metrics: metrics.map(|exporter| {
                SdkMeterProvider::builder()
                    .with_resource(resource)
                    .with_periodic_exporter(exporter)
                    .build()
            }),
        })
    }

    /// Where and how `signal` is exported; `None` when it is off.
    fn plan(&self, env: Env<'_>, signal: Signal) -> Result<Option<Plan>, Error> {
        let var = |name: &str| {
            env(name)
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };
        if var("OTEL_SDK_DISABLED").is_some_and(|v| v.eq_ignore_ascii_case("true")) {
            return Ok(None);
        }
        let signal_name = signal.as_str();
        // The first one set, with the name to blame for it.
        let own = |what: &str| format!("OTEL_EXPORTER_OTLP_{signal_name}_{what}");
        let set = |what: &str| {
            [own(what), format!("OTEL_EXPORTER_OTLP_{what}")]
                .into_iter()
                .find_map(|name| var(&name).map(|value| (name, value)))
        };
        // First of all: what is exported nowhere may be set to anything,
        // for some other program's sake.
        let (endpoint, mut url) = match (&self.endpoint, set("ENDPOINT")) {
            (Some(url), _) => ("endpoint".to_owned(), url.clone()),
            (None, Some(found)) => found,
            (None, None) => return Ok(None),
        };
        let exporter = format!("OTEL_{signal_name}_EXPORTER");
        match var(&exporter).as_deref() {
            None | Some("otlp") => {}
            Some("none") => return Ok(None),
            Some(other) => {
                return Err(Error::Unsupported {
                    name: exporter,
                    value: other.to_owned(),
                    want: "otlp or none",
                });
            }
        }
        let protocol = match (self.protocol, set("PROTOCOL")) {
            (Some(protocol), _) => protocol,
            (None, None) => Protocol::DEFAULT,
            (None, Some((name, value))) => match value.as_str() {
                "http/protobuf" => Protocol::Http,
                "grpc" => Protocol::Grpc,
                _ => {
                    return Err(Error::Unsupported {
                        name,
                        value,
                        want: "http/protobuf or grpc",
                    });
                }
            },
        };
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err(Error::InvalidEndpoint {
                name: endpoint,
                value: shown(&url),
            });
        }
        // A signal's own variable is a whole URL, any other a base.
        if protocol == Protocol::Http && endpoint != own("ENDPOINT") {
            let (base, query) = url.split_at(url.find(['?', '#']).unwrap_or(url.len()));
            url = format!("{}{}{query}", base.trim_end_matches('/'), signal.path());
        }
        Ok(Some(Plan { protocol, url }))
    }
}

/// Reads an environment variable; injected, so tests need not change the
/// process's.
type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

#[derive(Debug, Clone, Copy)]
enum Signal {
    Traces,
    Metrics,
}

impl Signal {
    /// As the variables spell it.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Traces => "TRACES",
            Self::Metrics => "METRICS",
        }
    }

    const fn path(self) -> &'static str {
        match self {
            Self::Traces => "/v1/traces",
            Self::Metrics => "/v1/metrics",
        }
    }
}

/// One signal's destination.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    protocol: Protocol,
    url: String,
}

impl Plan {
    /// `err` without the endpoint's secrets: it may quote the endpoint.
    #[cfg(any(feature = "http", feature = "grpc"))]
    fn unusable(&self, err: ExporterBuildError) -> Error {
        let clean = |text: String| text.replace(&*self.url, &shown(&self.url));
        Error::Exporter(match err {
            ExporterBuildError::InvalidConfiguration(text) => {
                ExporterBuildError::InvalidConfiguration(clean(text))
            }
            ExporterBuildError::InternalFailure(text) => {
                ExporterBuildError::InternalFailure(clean(text))
            }
        })
    }

    fn span_exporter(self) -> Result<SpanExporter, Error> {
        match self.protocol {
            #[cfg(feature = "http")]
            Protocol::Http => Ok(SpanExporter::builder()
                .with_http()
                .with_protocol(opentelemetry_otlp::Protocol::HttpBinary)
                .with_endpoint(&*self.url)
                .build()
                .map_err(|err| self.unusable(err))?),
            #[cfg(feature = "grpc")]
            Protocol::Grpc => Ok(SpanExporter::builder()
                .with_tonic()
                .with_protocol(opentelemetry_otlp::Protocol::Grpc)
                .with_endpoint(&*self.url)
                .build()
                .map_err(|err| self.unusable(err))?),
            #[cfg(not(all(feature = "http", feature = "grpc")))]
            off => Err(off.missing()),
        }
    }

    fn metric_exporter(self) -> Result<MetricExporter, Error> {
        match self.protocol {
            #[cfg(feature = "http")]
            Protocol::Http => Ok(MetricExporter::builder()
                .with_http()
                .with_protocol(opentelemetry_otlp::Protocol::HttpBinary)
                .with_endpoint(&*self.url)
                .build()
                .map_err(|err| self.unusable(err))?),
            #[cfg(feature = "grpc")]
            Protocol::Grpc => Ok(MetricExporter::builder()
                .with_tonic()
                .with_protocol(opentelemetry_otlp::Protocol::Grpc)
                .with_endpoint(&*self.url)
                .build()
                .map_err(|err| self.unusable(err))?),
            #[cfg(not(all(feature = "http", feature = "grpc")))]
            off => Err(off.missing()),
        }
    }
}

#[cfg(not(all(feature = "http", feature = "grpc")))]
impl Protocol {
    const fn missing(self) -> Error {
        Error::MissingFeature {
            protocol: self,
            feature: match self {
                Self::Http => "http",
                Self::Grpc => "grpc",
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use opentelemetry::trace::{Span as _, Tracer as _};
    use opentelemetry_sdk::metrics::InMemoryMetricExporter;
    use opentelemetry_sdk::trace::InMemorySpanExporter;
    use tracing::span::{Attributes, Id};
    use tracing::subscriber::with_default;
    use tracing_subscriber::layer::{Context, SubscriberExt as _};
    use tracing_subscriber::reload;

    use super::*;

    fn plan(builder: &TelemetryBuilder, env: &[(&str, &str)]) -> Result<Option<Plan>, Error> {
        let env = |name: &str| {
            env.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| (*v).to_owned())
        };
        builder.plan(&env, Signal::Traces)
    }

    fn url(env: &[(&str, &str)]) -> Option<String> {
        plan(&TelemetryBuilder::default(), env)
            .unwrap()
            .map(|p| p.url)
    }

    const ENDPOINT: (&str, &str) = ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://c:4318/");

    #[test]
    fn nothing_is_exported_without_an_endpoint_or_when_turned_off() {
        assert_eq!(url(&[]), None);
        assert_eq!(url(&[("OTEL_EXPORTER_OTLP_ENDPOINT", " ")]), None);
        assert_eq!(url(&[ENDPOINT, ("OTEL_SDK_DISABLED", "TRUE")]), None);
        assert_eq!(url(&[ENDPOINT, ("OTEL_TRACES_EXPORTER", "none")]), None);
        assert!(url(&[ENDPOINT, ("OTEL_METRICS_EXPORTER", "none")]).is_some());
    }

    #[test]
    fn a_base_url_gets_the_signal_s_path_and_a_signal_s_own_does_not() {
        let http = ("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf");
        assert_eq!(url(&[ENDPOINT, http]).unwrap(), "http://c:4318/v1/traces");
        let query = ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://c/in/?k=1");
        assert_eq!(url(&[query, http]).unwrap(), "http://c/in/v1/traces?k=1");
        let own = ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://t/custom");
        assert_eq!(url(&[ENDPOINT, http, own]).unwrap(), "http://t/custom");
        let grpc = ("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc");
        assert_eq!(url(&[ENDPOINT, http, grpc]).unwrap(), "http://c:4318/");
    }

    #[test]
    fn the_builder_beats_the_environment() {
        let builder = Telemetry::builder()
            .endpoint("https://mine")
            .protocol(Protocol::Http);
        let env = [ENDPOINT, ("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")];
        let plan = plan(&builder, &env).unwrap().unwrap();
        assert_eq!(plan.protocol, Protocol::Http);
        assert_eq!(plan.url, "https://mine/v1/traces");
    }

    #[test]
    fn settings_that_would_fail_in_silence_are_refused() {
        // Exported nowhere, a setting for some other program is no error.
        let other = ("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json");
        assert_eq!(url(&[other, ("OTEL_TRACES_EXPORTER", "console")]), None);
        let fails = |env| {
            plan(&TelemetryBuilder::default(), env)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            fails(&[("OTEL_EXPORTER_OTLP_ENDPOINT", "localhost:4317")]),
            "telemetry: OTEL_EXPORTER_OTLP_ENDPOINT: endpoint \"localhost:4317\" needs http:// or https://"
        );
        let secret = fails(&[("OTEL_EXPORTER_OTLP_ENDPOINT", "u:hush@c?t=hush")]);
        assert!(!secret.contains("hush"), "{secret}");
        for (url, safe) in [
            ("https://u:hush@c/x?t=1", "https://c/x"),
            ("u:hush@c:4318", "c:4318"),
            ("https://u:hu#sh@c/x", "https://…"),
            ("https://c/in?user=me@corp.com&token=hush", "https://…"),
        ] {
            assert_eq!(shown(url), safe);
        }
        #[cfg(feature = "grpc")]
        {
            let builder = Telemetry::builder().endpoint("http://u:hush@ c d");
            let error = builder.protocol(Protocol::Grpc).build().unwrap_err();
            assert!(!format!("{error:?}").contains("hush"), "{error:?}");
        }
        let builder = Telemetry::builder().endpoint("https://u:hush@c/x?t=hush");
        let printed = format!("{builder:?}");
        assert!(printed.contains("https://c/x") && !printed.contains("hush"));
        assert!(fails(&[ENDPOINT, ("OTEL_TRACES_EXPORTER", "zipkin")]).contains("zipkin"));
        let json = ("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json");
        assert!(fails(&[ENDPOINT, json]).contains("http/json"));
    }

    /// Another layer of the program's: counts every span.
    #[derive(Clone, Default)]
    struct Counted(Arc<AtomicUsize>);

    impl<S: Subscriber> Layer<S> for Counted {
        fn on_new_span(&self, _: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn each_signal_works_alone_and_beside_any_layer() {
        for (traces, metrics) in [(true, true), (true, false), (false, true), (false, false)] {
            for other in [
                "none", "before", "after", "around", "inside", "boxed", "listed", "reload",
            ] {
                let exported = InMemorySpanExporter::default();
                let measured = InMemoryMetricExporter::default();
                let telemetry = Telemetry {
                    traces: traces.then(|| {
                        let provider = SdkTracerProvider::builder();
                        provider.with_simple_exporter(exported.clone()).build()
                    }),
                    metrics: metrics.then(|| {
                        let provider = SdkMeterProvider::builder();
                        provider.with_periodic_exporter(measured.clone()).build()
                    }),
                };
                let work = || {
                    tracing::info_span!(target: "suada_agent", "agent.run").in_scope(|| {});
                    tracing::trace_span!("fine").in_scope(|| {});
                    // Another crate's, by its name; not measured.
                    tracing::debug_span!(target: "suada_agent_x", "agent.run").in_scope(|| {});
                };
                let counted = Counted::default();
                let all = tracing_subscriber::registry();
                let mine = counted.clone();
                match other {
                    "none" => with_default(all.with(telemetry.layer()), work),
                    "before" => with_default(all.with(mine).with(telemetry.layer()), work),
                    "after" => with_default(all.with(telemetry.layer()).with(mine), work),
                    "around" => with_default(all.with(mine.and_then(telemetry.layer())), work),
                    "inside" => with_default(all.with(telemetry.layer().and_then(mine)), work),
                    "boxed" => with_default(all.with(telemetry.layer().boxed()).with(mine), work),
                    "listed" => {
                        let both = vec![telemetry.layer().boxed(), mine.boxed()];
                        with_default(all.with(both), work);
                    }
                    _ => {
                        let (layer, _handle) = reload::Layer::new(telemetry.layer());
                        with_default(all.with(layer).with(mine), work);
                    }
                }
                if let Some(meter) = &telemetry.metrics {
                    meter.force_flush().unwrap();
                }
                let case = (traces, metrics, other);
                let spans = exported.get_finished_spans().unwrap().len();
                assert_eq!(spans, usize::from(traces), "{case:?}");
                let points = !measured.get_finished_metrics().unwrap().is_empty();
                assert_eq!(points, metrics, "{case:?}");
                let expected = if other == "none" { 0 } else { 3 };
                assert_eq!(counted.0.load(Ordering::SeqCst), expected, "{case:?}");
            }
        }
    }

    #[test]
    fn a_logged_error_does_not_fail_work_that_succeeded() {
        let correct = |status: Status, attributes: &[(&'static str, &'static str)]| {
            let exporter = InMemorySpanExporter::default();
            let provider = SdkTracerProvider::builder()
                .with_simple_exporter(exporter.clone())
                .build();
            let mut span = provider.tracer("test").start("work");
            span.set_status(status);
            span.set_attributes(attributes.iter().map(|(k, v)| KeyValue::new(*k, *v)));
            span.end();
            let mut span = exporter.get_finished_spans().unwrap().remove(0);
            OwnStatus::correct(&mut span);
            span.status
        };
        let logged = || Status::error("");
        assert_eq!(correct(logged(), &[("suada.outcome", "ok")]), Status::Unset);
        let failed = [("suada.outcome", "error"), ("error.type", "user")];
        assert_eq!(correct(logged(), &failed), logged());
        // Not an agent's span: the layer's rule stands.
        assert_eq!(correct(logged(), &[]), logged());
    }

    #[test]
    fn public_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<Telemetry>();
        check::<TelemetryBuilder>();
        check::<Error>();
        check::<MetricsLayer>();
    }
}
