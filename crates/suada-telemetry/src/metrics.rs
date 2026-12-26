//! [`MetricsLayer`]: `GenAI` metrics read from the agent's spans.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use opentelemetry::metrics::{Counter, Histogram, Meter};
use opentelemetry::{KeyValue, StringValue};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Metadata, Subscriber};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::{LookupSpan, SpanRef};

/// The buckets the conventions advise for calls.
const CALL_SECONDS: [f64; 12] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
/// The buckets the conventions advise for whole runs; also right for the
/// time a person takes.
const RUN_SECONDS: [f64; 18] = [
    0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0,
    21600.0, 43200.0, 86400.0,
];
const TOKENS: [f64; 14] = [
    1.0,
    4.0,
    16.0,
    64.0,
    256.0,
    1024.0,
    4096.0,
    16384.0,
    65536.0,
    262_144.0,
    1_048_576.0,
    4_194_304.0,
    16_777_216.0,
    67_108_864.0,
];
const CALLS: [f64; 8] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];

/// A [`tracing_subscriber`] layer that measures the agent's spans as they
/// close, under the OpenTelemetry `GenAI` metric names. It reads the
/// `agent.*` spans only, so it works with any exporter, and whether or not
/// the traces are exported or sampled.
///
/// | Metric | Kind | Attributes besides the agent's name |
/// |---|---|---|
/// | `gen_ai.client.inference.duration` | histogram, s | provider, model, error |
/// | `gen_ai.client.inference.operation.input_tokens`, `…output_tokens` | histogram | provider, model, error |
/// | `gen_ai.client.inference.usage.input_tokens`, `…output_tokens`, `…cache_read.input_tokens`, `…cache_write.input_tokens` | counter | provider, model, error, modality (`unknown`) |
/// | `gen_ai.execute_tool.duration` | histogram, s | tool, error |
/// | `gen_ai.invoke_agent.duration` | histogram, s | outcome, error, root |
/// | `gen_ai.invoke_agent.inference_calls`, `…tool_calls` | histogram | |
/// | `suada.cost` | counter, USD | provider, model, error |
/// | `suada.approval.duration` | histogram, s | tool, outcome |
///
/// Each attempt at a model call is measured apart, but
/// `inference_calls` counts a call and its retries once. Work dropped midway has
/// the error (a run: the outcome) `cancelled`. No session key is an
/// attribute: it would make a time series per session.
///
/// ```
/// use opentelemetry::metrics::MeterProvider as _;
/// use suada_telemetry::MetricsLayer;
/// use tracing_subscriber::layer::SubscriberExt as _;
///
/// let provider = opentelemetry_sdk::metrics::SdkMeterProvider::builder().build();
/// let layer = MetricsLayer::new(&provider.meter("my-app"));
/// let subscriber = tracing_subscriber::registry().with(layer);
/// # drop(subscriber);
/// ```
#[derive(Debug, Clone)]
pub struct MetricsLayer {
    /// Tells apart what several layers of one registry keep on a span.
    id: u64,
    inference_duration: Histogram<f64>,
    input_tokens: Histogram<u64>,
    output_tokens: Histogram<u64>,
    /// In the order of [`Usage`].
    usage: [Counter<u64>; 4],
    cost: Counter<f64>,
    tool_duration: Histogram<f64>,
    run_duration: Histogram<f64>,
    run_inference_calls: Histogram<u64>,
    run_tool_calls: Histogram<u64>,
    approval_duration: Histogram<f64>,
}

impl MetricsLayer {
    /// A layer recording into instruments of `meter`.
    pub fn new(meter: &Meter) -> Self {
        let seconds = |name, about, buckets: &[f64]| {
            meter
                .f64_histogram(name)
                .with_unit("s")
                .with_description(about)
                .with_boundaries(buckets.to_vec())
                .build()
        };
        let counts = |name, unit, about, buckets: &[f64]| {
            meter
                .u64_histogram(name)
                .with_unit(unit)
                .with_description(about)
                .with_boundaries(buckets.to_vec())
                .build()
        };
        let tokens = |name, about| {
            meter
                .u64_counter(name)
                .with_unit("{token}")
                .with_description(about)
                .build()
        };
        Self {
            id: next_id(),
            inference_duration: seconds(
                "gen_ai.client.inference.duration",
                "Duration of model calls.",
                &CALL_SECONDS,
            ),
            input_tokens: counts(
                "gen_ai.client.inference.operation.input_tokens",
                "{token}",
                "Input tokens per model call.",
                &TOKENS,
            ),
            output_tokens: counts(
                "gen_ai.client.inference.operation.output_tokens",
                "{token}",
                "Output tokens per model call.",
                &TOKENS,
            ),
            usage: [
                tokens(
                    "gen_ai.client.inference.usage.input_tokens",
                    "Input tokens used, cached ones included.",
                ),
                tokens(
                    "gen_ai.client.inference.usage.output_tokens",
                    "Output tokens used.",
                ),
                tokens(
                    "gen_ai.client.inference.usage.cache_read.input_tokens",
                    "Input tokens read from the provider's cache.",
                ),
                tokens(
                    "gen_ai.client.inference.usage.cache_write.input_tokens",
                    "Input tokens written to the provider's cache.",
                ),
            ],
            cost: meter
                .f64_counter("suada.cost")
                .with_unit("USD")
                .with_description("Dollars billed by providers, or estimated.")
                .build(),
            tool_duration: seconds(
                "gen_ai.execute_tool.duration",
                "Duration of tool calls.",
                &CALL_SECONDS,
            ),
            run_duration: seconds(
                "gen_ai.invoke_agent.duration",
                "Duration of agent runs.",
                &RUN_SECONDS,
            ),
            run_inference_calls: counts(
                "gen_ai.invoke_agent.inference_calls",
                "{inference_call}",
                "Model calls per run.",
                &CALLS,
            ),
            run_tool_calls: counts(
                "gen_ai.invoke_agent.tool_calls",
                "{tool_call}",
                "Tool calls per run.",
                &CALLS,
            ),
            approval_duration: seconds(
                "suada.approval.duration",
                "Time people took to answer approval prompts.",
                &RUN_SECONDS,
            ),
        }
    }

    fn measure_call(&self, seconds: f64, seen: &mut Seen) {
        seen.or_cancelled();
        let mut attributes = seen.take([
            "gen_ai.operation.name",
            "gen_ai.provider.name",
            "gen_ai.request.model",
            "gen_ai.agent.name",
            "error.type",
        ]);
        self.inference_duration.record(seconds, &attributes);
        let Usage { tokens, usd } = seen.usage;
        for (histogram, tokens) in [&self.input_tokens, &self.output_tokens]
            .into_iter()
            .zip(tokens)
        {
            // Zero too, when none were reported: the conventions want one
            // sample per call.
            histogram.record(tokens, &attributes);
        }
        if usd > 0.0 {
            self.cost.add(usd, &attributes);
        }
        attributes.push(KeyValue::new("gen_ai.token.modality", "unknown"));
        for (counter, tokens) in self.usage.iter().zip(tokens) {
            if tokens > 0 {
                counter.add(tokens, &attributes);
            }
        }
    }

    fn measure_run(&self, seconds: f64, seen: &mut Seen) {
        let outcome = seen.outcome();
        let mut attributes = seen.take(["gen_ai.operation.name", "gen_ai.agent.name"]);
        self.run_inference_calls
            .record(seen.inference_calls, &attributes);
        self.run_tool_calls.record(seen.tool_calls, &attributes);
        attributes.push(KeyValue::new("suada.outcome", outcome));
        attributes.extend(seen.take(["error.type"]));
        if seen.root {
            attributes.push(KeyValue::new("gen_ai.agent.invocation.root", true));
        }
        self.run_duration.record(seconds, &attributes);
    }
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What each layer has seen of a span, in its extensions.
#[derive(Debug, Default)]
struct Kept(Vec<(u64, Seen)>);

impl Kept {
    fn of(&mut self, layer: u64) -> Option<&mut Seen> {
        let (_, seen) = self.0.iter_mut().find(|(id, _)| *id == layer)?;
        Some(seen)
    }
}

/// The spans that are measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Run,
    Call,
    Tool,
    Approval,
}

impl Kind {
    fn of(metadata: &Metadata<'_>) -> Option<Self> {
        if !metadata.target().starts_with("suada_agent") {
            return None;
        }
        match metadata.name() {
            "agent.run" => Some(Self::Run),
            "agent.llm_call" => Some(Self::Call),
            "agent.tool_call" => Some(Self::Tool),
            "agent.approval" => Some(Self::Approval),
            _ => None,
        }
    }
}

/// What a measured span has said so far.
#[derive(Debug)]
struct Seen {
    kind: Kind,
    started: Instant,
    /// The text fields metrics carry, in the order they came.
    labels: Vec<(&'static str, StringValue)>,
    root: bool,
    /// A model call made again after it failed.
    retry: bool,
    usage: Usage,
    /// Model and tool calls made directly under a run.
    inference_calls: u64,
    tool_calls: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Usage {
    /// Input, output, cache reads, cache writes.
    tokens: [u64; 4],
    usd: f64,
}

impl Seen {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            started: Instant::now(),
            labels: Vec::new(),
            root: false,
            retry: false,
            usage: Usage::default(),
            inference_calls: 0,
            tool_calls: 0,
        }
    }

    /// The attributes named `keys` that the span has.
    fn take<const N: usize>(&mut self, keys: [&str; N]) -> Vec<KeyValue> {
        // One more for what the caller adds.
        let mut out = Vec::with_capacity(N + 1);
        for key in keys {
            if let Some(at) = self.labels.iter().position(|(name, _)| *name == key) {
                let (name, value) = self.labels.swap_remove(at);
                out.push(KeyValue::new(name, value));
            }
        }
        out
    }

    /// How the work ended; a span dropped midway does not say.
    fn outcome(&self) -> StringValue {
        self.labels
            .iter()
            .find(|(name, _)| *name == "suada.outcome")
            .map_or("cancelled".into(), |(_, value)| value.clone())
    }

    /// Counts a call dropped midway as an error, so its cut-short duration
    /// can be told from the others'.
    fn or_cancelled(&mut self) {
        if self.outcome().as_str() == "cancelled" {
            self.labels.push(("error.type", "cancelled".into()));
        }
    }
}

impl Visit for Seen {
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}

    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "gen_ai.agent.invocation.root" {
            self.root = value;
        }
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        let slot = match field.name() {
            "suada.attempt" => {
                self.retry = value > 0;
                return;
            }
            "gen_ai.usage.input_tokens" => 0,
            "gen_ai.usage.output_tokens" => 1,
            "gen_ai.usage.cache_read.input_tokens" => 2,
            "gen_ai.usage.cache_write.input_tokens" => 3,
            _ => return,
        };
        if let Some(tokens) = self.usage.tokens.get_mut(slot) {
            *tokens = value.try_into().unwrap_or(0);
        }
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        if field.name() == "suada.cost_usd" {
            self.usage.usd = value;
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        // The rest is not measured by, and may be long.
        if matches!(
            field.name(),
            "gen_ai.operation.name"
                | "gen_ai.provider.name"
                | "gen_ai.request.model"
                | "gen_ai.agent.name"
                | "gen_ai.tool.name"
                | "suada.outcome"
                | "error.type"
        ) {
            self.labels.push((field.name(), value.to_owned().into()));
        }
    }
}

impl<S> Layer<S> for MetricsLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_layer(&mut self, _: &mut S) {
        // Anew: a clone may be installed too.
        self.id = next_id();
    }

    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let Some(kind) = Kind::of(attrs.metadata()) else {
            return;
        };
        let Some(span) = ctx.span(id) else {
            return;
        };
        let mut seen = Seen::new(kind);
        attrs.record(&mut seen);
        let counts = matches!(kind, Kind::Call | Kind::Tool) && !seen.retry;
        {
            let mut extensions = span.extensions_mut();
            if let Some(kept) = extensions.get_mut::<Kept>() {
                kept.0.push((self.id, seen));
            } else {
                extensions.insert(Kept(vec![(self.id, seen)]));
            }
        }
        if counts {
            count_in_parent(span.parent().as_ref(), self.id, kind);
        }
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id)
            && let Some(kept) = span.extensions_mut().get_mut::<Kept>()
            && let Some(seen) = kept.of(self.id)
        {
            values.record(seen);
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(&id) else {
            return;
        };
        let seen = span.extensions_mut().get_mut::<Kept>().and_then(|kept| {
            let at = kept.0.iter().position(|(id, _)| *id == self.id)?;
            Some(kept.0.swap_remove(at).1)
        });
        let Some(mut seen) = seen else {
            return;
        };
        let seconds = seen.started.elapsed().as_secs_f64();
        match seen.kind {
            Kind::Run => self.measure_run(seconds, &mut seen),
            Kind::Call => self.measure_call(seconds, &mut seen),
            Kind::Tool => {
                seen.or_cancelled();
                let attributes = seen.take(["gen_ai.tool.name", "gen_ai.agent.name", "error.type"]);
                self.tool_duration.record(seconds, &attributes);
            }
            Kind::Approval => {
                let outcome = seen.outcome();
                let mut attributes = seen.take(["gen_ai.tool.name", "gen_ai.agent.name"]);
                attributes.push(KeyValue::new("suada.outcome", outcome));
                self.approval_duration.record(seconds, &attributes);
            }
        }
    }
}

/// Counts a call in the run that made it.
fn count_in_parent<S>(parent: Option<&SpanRef<'_, S>>, layer: u64, kind: Kind)
where
    S: for<'a> LookupSpan<'a>,
{
    let Some(parent) = parent else {
        return;
    };
    let mut extensions = parent.extensions_mut();
    // A structured call made by a tool is under the tool, not a run.
    if let Some(run) = extensions
        .get_mut::<Kept>()
        .and_then(|kept| kept.of(layer))
        .filter(|seen| seen.kind == Kind::Run)
    {
        match kind {
            Kind::Call => run.inference_calls += 1,
            _ => run.tool_calls += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use opentelemetry::metrics::MeterProvider as _;
    use opentelemetry_sdk::metrics::SdkMeterProvider;

    use super::MetricsLayer;

    #[test]
    fn layers_are_told_apart_before_they_are_installed() {
        // One swapped in by `reload` never hears `on_layer`.
        let meter = SdkMeterProvider::builder().build().meter("test");
        assert_ne!(MetricsLayer::new(&meter).id, MetricsLayer::new(&meter).id);
    }
}
