//! [`BaggageAttributes`]: chosen baggage members as span attributes.

use std::time::Duration;

use opentelemetry::baggage::BaggageExt as _;
use opentelemetry::trace::Span as _;
use opentelemetry::{Context, Key, KeyValue};
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::trace::{Span, SpanData, SpanProcessor};

/// Copies listed W3C baggage members onto every span started under them,
/// so what an upstream service said of a request (`tenant.id`) can be
/// searched by on all of its spans.
///
/// Only listed keys are copied: inbound baggage is whatever the caller
/// sent. An attribute the span was started with is never replaced.
/// [`TelemetryBuilder::baggage_keys`](crate::TelemetryBuilder::baggage_keys)
/// installs it; add it to a tracer provider of your own before the
/// exporting processor.
#[derive(Debug, Clone)]
pub struct BaggageAttributes {
    keys: Box<[Key]>,
}

impl BaggageAttributes {
    /// Copies the members named `keys`.
    pub fn new(keys: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            keys: keys.into_iter().map(|k| Key::from(k.into())).collect(),
        }
    }
}

impl SpanProcessor for BaggageAttributes {
    fn on_start(&self, span: &mut Span, cx: &Context) {
        let baggage = cx.baggage();
        if baggage.is_empty() {
            return;
        }
        let members: Vec<KeyValue> = self
            .keys
            .iter()
            .filter_map(|key| Some(KeyValue::new(key.clone(), baggage.get(key)?.clone())))
            .collect();
        if members.is_empty() {
            return;
        }
        // The only way the SDK offers to read a span; it copies it, which
        // only spans with something to add pay for.
        let own = span.exported_data().map(|data| data.attributes);
        for member in members {
            let taken = own.iter().flatten().any(|kv| kv.key == member.key);
            if !taken {
                span.set_attribute(member);
            }
        }
    }

    fn on_end(&self, _: SpanData) {}

    fn force_flush(&self) -> OTelSdkResult {
        Ok(())
    }

    fn shutdown_with_timeout(&self, _: Duration) -> OTelSdkResult {
        Ok(())
    }
}
