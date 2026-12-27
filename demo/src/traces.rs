//! The agent's `tracing` spans, kept for the page to draw. A real service
//! would export them with `suada::telemetry`; this shows they are ordinary
//! spans any layer can read.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use serde::Serialize;
use serde_json::Value;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Level, Subscriber};
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

/// Finished spans kept, of all sessions.
const MAX_SPANS: usize = 4096;
const SESSION: &str = "gen_ai.conversation.id";

/// A finished span.
#[derive(Debug, Clone, Serialize)]
pub struct Span {
    /// Its ID, unique in this process.
    pub id: u64,
    /// The span it ran in; `None` for the run the user started.
    pub parent: Option<u64>,
    /// `agent.run`, `agent.llm_call`, `agent.tool_call`, …
    pub name: &'static str,
    /// When it started, in milliseconds since the server did.
    pub start_ms: f64,
    /// How long it took.
    pub duration_ms: f64,
    /// What was recorded on it.
    pub fields: BTreeMap<&'static str, Value>,
}

/// The spans of the agent's last runs. Cloning shares them.
#[derive(Debug, Clone)]
pub struct Traces(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    epoch: Instant,
    /// Numbers the spans: `tracing` gives an ID out again once its span
    /// has closed.
    last_id: AtomicU64,
    done: Mutex<VecDeque<Span>>,
}

impl Default for Traces {
    fn default() -> Self {
        Self(Arc::new(Inner {
            epoch: Instant::now(),
            last_id: AtomicU64::new(0),
            done: Mutex::default(),
        }))
    }
}

impl Traces {
    /// The layer that fills this. It asks for the agent's spans alone:
    /// unfiltered, it would have every crate in the process build its own,
    /// at every level.
    pub fn layer<S>(&self) -> impl Layer<S> + use<S>
    where
        S: Subscriber + for<'l> LookupSpan<'l>,
    {
        TraceLayer(self.clone()).with_filter(filter_fn(|meta| {
            meta.is_span()
                && meta.target().starts_with("suada_agent")
                && *meta.level() <= Level::INFO
        }))
    }

    /// The finished spans of `session`, in the order they started.
    pub fn of(&self, session: &str) -> Vec<Span> {
        let mut spans: Vec<Span> = {
            let done = self.0.done.lock().unwrap_or_else(PoisonError::into_inner);
            done.iter()
                .filter(|s| s.fields.get(SESSION).and_then(Value::as_str) == Some(session))
                .cloned()
                .collect()
        };
        spans.sort_by_key(|s| s.id);
        spans
    }

    fn next_id(&self) -> u64 {
        self.0.last_id.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn millis(&self) -> f64 {
        self.0.epoch.elapsed().as_secs_f64() * 1000.0
    }
}

/// Records the agent's spans into [`Traces`].
struct TraceLayer(Traces);

impl<S> Layer<S> for TraceLayer
where
    S: Subscriber + for<'l> LookupSpan<'l>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, cx: Context<'_, S>) {
        let Some(span) = cx.span(id) else { return };
        let parent = span
            .scope()
            .skip(1)
            .find_map(|s| s.extensions().get::<Span>().map(|s| s.id));
        let mut open = Span {
            id: self.0.next_id(),
            parent,
            name: attrs.metadata().name(),
            start_ms: self.0.millis(),
            duration_ms: 0.0,
            fields: BTreeMap::new(),
        };
        attrs.record(&mut Fields(&mut open.fields));
        span.extensions_mut().insert(open);
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, cx: Context<'_, S>) {
        if let Some(span) = cx.span(id)
            && let Some(open) = span.extensions_mut().get_mut::<Span>()
        {
            values.record(&mut Fields(&mut open.fields));
        }
    }

    fn on_close(&self, id: Id, cx: Context<'_, S>) {
        let Some(span) = cx.span(&id) else { return };
        let Some(mut closed) = span.extensions_mut().remove::<Span>() else {
            return;
        };
        closed.duration_ms = self.0.millis() - closed.start_ms;
        let mut done = self.0.0.done.lock().unwrap_or_else(PoisonError::into_inner);
        if done.len() == MAX_SPANS {
            done.pop_front();
        }
        done.push_back(closed);
    }
}

struct Fields<'a>(&'a mut BTreeMap<&'static str, Value>);

impl Visit for Fields<'_> {
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.0.insert(field.name(), value.into());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name(), value.into());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name(), value.into());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0.insert(field.name(), value.into());
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name(), value.into());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.insert(field.name(), format!("{value:?}").into());
    }
}
