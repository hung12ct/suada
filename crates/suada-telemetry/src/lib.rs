//! OpenTelemetry for `suada` agents.
//!
//! An agent already describes its work as [`tracing`] spans whose fields
//! are the OpenTelemetry `GenAI` attributes (see the `suada-agent` crate).
//! This crate gets them out of the process:
//!
//! - [`Telemetry`] (features `http`, `grpc`) sends traces and metrics to an
//!   OTLP collector, configured by the standard `OTEL_*` variables, and
//!   stays off when none names one;
//! - [`trace_layer`] and [`MetricsLayer`] are its two halves, for a program
//!   that sets up OpenTelemetry itself;
//! - [`BaggageAttributes`] copies chosen W3C baggage onto every span.
//!
#![cfg_attr(feature = "http", doc = "```")]
#![cfg_attr(not(feature = "http"), doc = "```ignore")]
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use suada_telemetry::Telemetry;
//! use tracing_subscriber::layer::SubscriberExt as _;
//! use tracing_subscriber::util::SubscriberInitExt as _;
//!
//! // Exports once OTEL_EXPORTER_OTLP_ENDPOINT is set.
//! let telemetry = Telemetry::builder().service_name("support-bot").build()?;
//! tracing_subscriber::registry().with(telemetry.layer()).init();
//!
//! // ... run agents ...
//!
//! telemetry.shutdown().await?;
//! # Ok(())
//! # }
//! ```
//!
//! What is said (prompts, replies, tool arguments and results) is not
//! exported unless the agent is built with `capture_content`.

mod baggage;
mod metrics;
#[cfg(any(feature = "http", feature = "grpc"))]
mod setup;

use opentelemetry::trace::Tracer;
use tracing::Subscriber;
use tracing_opentelemetry::OpenTelemetryLayer;
use tracing_subscriber::registry::LookupSpan;

pub use baggage::BaggageAttributes;
pub use metrics::MetricsLayer;
#[cfg(any(feature = "http", feature = "grpc"))]
pub use setup::{Error, Protocol, Telemetry, TelemetryBuilder};

/// The instrumentation scope of what [`Telemetry`] exports.
pub const SCOPE: &str = "suada";

/// The [`tracing_opentelemetry`] layer that exports spans through `tracer`,
/// without the attributes that would drown an agent's own: source
/// location, thread, and busy and idle time.
pub fn trace_layer<S, T>(tracer: T) -> OpenTelemetryLayer<S, T>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    T: Tracer + 'static,
    T::Span: Send + Sync,
{
    OpenTelemetryLayer::new(tracer)
        .with_location(false)
        .with_threads(false)
        .with_target(false)
        .with_tracked_inactivity(false)
}
