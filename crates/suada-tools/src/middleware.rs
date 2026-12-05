//! Middleware: wrappers adding cross-cutting behavior to tools.
//!
//! A wrapper forwards [`Tool::descriptor`], so every capability flag
//! survives wrapping. Apply middleware to one tool with [`chain`], or to a
//! whole registry with [`RegistryBuilder::layer`](crate::RegistryBuilder::layer).
//!
//! Order matters, and the two read in opposite directions: [`chain`] lists
//! layers outermost first, while each `layer` call wraps around the layers
//! before it, so the *last* `layer` call is outermost and runs first. A
//! usual stack, from the outside in: [`SchemaValidation`] (reject bad
//! arguments before waiting for anything), [`RateLimit`] (space the calls
//! that will run), [`Timeout`] (bound the call itself, not the queue in
//! front of it), then the tool. Put [`Timing`] or [`Logging`] outermost to
//! measure the whole stack, innermost to measure the tool alone.
//!
//! ```
//! use std::time::Duration;
//!
//! use suada_tools::middleware::{RateLimit, SchemaValidation, Timeout};
//! use suada_tools::{FnTool, Registry, ToolCx, ToolError, ToolOutput};
//!
//! #[derive(serde::Deserialize, schemars::JsonSchema)]
//! struct Query {
//!     q: String,
//! }
//!
//! let search = FnTool::new("search", "Search the web", |a: Query, _: ToolCx| async move {
//!     Ok::<_, ToolError>(ToolOutput::text(format!("results for {}", a.q)))
//! })?;
//! let mut builder = Registry::builder();
//! builder
//!     .register(search)?
//!     // Each call wraps the ones before it: validation (last) runs first,
//!     // then the rate limit, then the timeout around the call itself.
//!     .layer(&Timeout::new(Duration::from_secs(30)))
//!     .layer(&RateLimit::per_second(2.0))
//!     .layer(&SchemaValidation);
//! let registry = builder.build()?;
//! assert_eq!(registry.len(), 1);
//! # Ok::<(), suada_tools::Error>(())
//! ```

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::value::RawValue;
use suada_core::BoxFuture;
use tokio::sync::Mutex as AsyncMutex;
use tokio::time::Instant;

use crate::error::ToolError;
use crate::schema::JsonType;
use crate::tool::{Tool, ToolCx, ToolDescriptor, ToolOutput};

/// Wraps a tool to add behavior around its calls.
///
/// Closures `Fn(Arc<dyn Tool>) -> Arc<dyn Tool>` are middleware too.
pub trait Middleware: Send + Sync {
    /// Returns `next` wrapped. Must keep `next`'s descriptor name.
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool>;
}

impl<F> Middleware for F
where
    F: Fn(Arc<dyn Tool>) -> Arc<dyn Tool> + Send + Sync,
{
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        self(next)
    }
}

/// Applies `layers` to `tool`, first layer outermost: `chain(t, &[a, b])`
/// runs `a`, then `b`, then `t`.
pub fn chain(tool: Arc<dyn Tool>, layers: &[&dyn Middleware]) -> Arc<dyn Tool> {
    layers.iter().rev().fold(tool, |t, m| m.wrap(t))
}

type CallResult = Result<ToolOutput, ToolError>;

// ---------------------------------------------------------------------------
// Timeout

/// Bounds each call to a budget. An expired call fails with
/// [`ToolErrorKind::Timeout`](crate::ToolErrorKind::Timeout) naming the
/// budget. An outer cancellation is a drop, so it never reads as a timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeout {
    budget: Duration,
}

impl Timeout {
    /// A per-call budget.
    pub const fn new(budget: Duration) -> Self {
        Self { budget }
    }
}

impl Middleware for Timeout {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        Arc::new(TimeoutTool {
            next,
            budget: self.budget,
        })
    }
}

struct TimeoutTool {
    next: Arc<dyn Tool>,
    budget: Duration,
}

impl Tool for TimeoutTool {
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(&'a self, args: &'a RawValue, cx: &'a ToolCx) -> BoxFuture<'a, CallResult> {
        Box::pin(async move {
            tokio::time::timeout(self.budget, self.next.call(args, cx))
                .await
                .unwrap_or_else(|_| Err(ToolError::timeout("tool call", self.budget)))
        })
    }
}

// ---------------------------------------------------------------------------
// Rate limit

/// Spaces calls at most `rps` per second; excess calls wait, none are
/// dropped. Each [`wrap`](Middleware::wrap) gets its own limiter, so layering
/// a registry limits each tool separately.
///
/// Waiting calls queue in arrival order, so a parallel burst is spaced too
/// (the Go reference lets a burst through at once; logged in its backlog).
/// A call takes its slot only when it starts: one cancelled while waiting
/// (a timeout, a stopped run) leaves the slot to the next. A rate below
/// one call a year is treated as one a year.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateLimit {
    interval: Option<Duration>,
}

impl RateLimit {
    /// At most `rps` calls per second. A non-positive or non-finite rate
    /// means no limit.
    pub fn per_second(rps: f64) -> Self {
        let interval = (rps > 0.0 && rps.is_finite()).then(|| {
            Duration::try_from_secs_f64(1.0 / rps).map_or(MAX_INTERVAL, |i| i.min(MAX_INTERVAL))
        });
        Self { interval }
    }
}

impl Middleware for RateLimit {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        match self.interval {
            None => next,
            Some(interval) => Arc::new(RateLimitTool {
                next,
                interval,
                next_slot: AsyncMutex::new(None),
            }),
        }
    }
}

/// The longest spacing [`RateLimit`] keeps: "effectively never", short
/// enough that `Instant` arithmetic cannot overflow.
const MAX_INTERVAL: Duration = Duration::from_secs(365 * 24 * 60 * 60);

struct RateLimitTool {
    next: Arc<dyn Tool>,
    interval: Duration,
    /// When the next call may start. Held while a call waits for it
    /// (the queue is the mutex's, which is fair), so a waiter dropped
    /// mid-sleep never claimed the slot.
    next_slot: AsyncMutex<Option<Instant>>,
}

impl RateLimitTool {
    /// Waits for the next free slot and claims it.
    async fn acquire(&self) {
        let mut slot = self.next_slot.lock().await;
        if let Some(start) = *slot {
            tokio::time::sleep_until(start).await;
        }
        // Claimed only once the wait is over; the interval is capped, so
        // the addition cannot overflow (were it to, the next call would
        // simply not wait).
        let now = Instant::now();
        *slot = now.checked_add(self.interval);
    }
}

impl Tool for RateLimitTool {
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(&'a self, args: &'a RawValue, cx: &'a ToolCx) -> BoxFuture<'a, CallResult> {
        Box::pin(async move {
            self.acquire().await;
            self.next.call(args, cx).await
        })
    }
}

// ---------------------------------------------------------------------------
// Schema validation

/// Checks arguments against the tool's schema before calling it: the
/// arguments are an object, required properties are present, and each
/// present property with a declared primitive `type` has that type.
/// Unknown properties pass. Nested values are not checked; neither are
/// `enum`, `pattern` or bounds. `integer` accepts any number.
///
/// A `null` for an optional property passes: models send it for an
/// absent `Option`, and the tool's own decoding reads it as `None`.
///
/// Top-level values are borrowed as raw JSON, not parsed into a tree
/// (keys are copied), and failures are [`ToolErrorKind::User`](crate::ToolErrorKind::User) errors
/// the model can act on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchemaValidation;

impl Middleware for SchemaValidation {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        // A `ToolSchema` always declares an object, so only the
        // properties are left to check.
        let view = next.descriptor().parameters.view();
        let typed: Vec<_> = view
            .properties
            .iter()
            .filter_map(|(name, p)| Some((name.clone(), p.json_type()?)))
            .collect();
        if typed.is_empty() && view.required.is_empty() {
            return next;
        }
        Arc::new(ValidatingTool {
            required: view.required,
            typed,
            next,
        })
    }
}

struct ValidatingTool {
    next: Arc<dyn Tool>,
    required: Vec<String>,
    /// Declared property types, in name order so the first reported
    /// mismatch is deterministic. Errors name JSON types. (The Go reference
    /// walks a map and prints Go type names; logged in its backlog.)
    typed: Vec<(String, JsonType)>,
}

impl ValidatingTool {
    fn validate(&self, args: &RawValue) -> Result<(), String> {
        let Ok(obj) = serde_json::from_str::<HashMap<Cow<'_, str>, &RawValue>>(args.get()) else {
            return Err("expected JSON object".to_owned());
        };
        if let Some(missing) = self.required.iter().find(|r| !obj.contains_key(r.as_str())) {
            return Err(format!("missing required property {missing:?}"));
        }
        for (name, declared) in &self.typed {
            if let Some(value) = obj.get(name.as_str()) {
                let actual = JsonType::of_raw(value);
                let optional_null =
                    actual == JsonType::Null && !self.required.iter().any(|r| r == name);
                if !optional_null && !declared.accepts(actual) {
                    return Err(format!(
                        "property {name:?}: expected {}, got {}",
                        declared.name(),
                        actual.name()
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Tool for ValidatingTool {
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(&'a self, args: &'a RawValue, cx: &'a ToolCx) -> BoxFuture<'a, CallResult> {
        match self.validate(args) {
            Ok(()) => self.next.call(args, cx),
            Err(why) => {
                let name = &self.descriptor().name;
                let err =
                    ToolError::user(format!("tools: schema validation failed for {name}: {why}"));
                Box::pin(std::future::ready(Err(err)))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Timing

/// Reports each call's tool name, wall time and error to a callback; wire
/// it to any metrics system. A call dropped before it finishes is reported
/// too, with a [`ToolErrorKind::Cancelled`](crate::ToolErrorKind::Cancelled)
/// error, so a call cut off by an outer timeout or a cancelled run still
/// shows up.
pub struct Timing<F> {
    on_done: Arc<F>,
}

impl<F> Timing<F>
where
    F: Fn(&str, Duration, Option<&ToolError>) + Send + Sync + 'static,
{
    /// Calls `on_done(tool_name, elapsed, error)` after every call, or when
    /// one is dropped.
    pub fn new(on_done: F) -> Self {
        Self {
            on_done: Arc::new(on_done),
        }
    }
}

impl<F> std::fmt::Debug for Timing<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Timing").finish_non_exhaustive()
    }
}

impl<F> Middleware for Timing<F>
where
    F: Fn(&str, Duration, Option<&ToolError>) + Send + Sync + 'static,
{
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        Arc::new(TimingTool {
            next,
            on_done: Arc::clone(&self.on_done),
        })
    }
}

struct TimingTool<F> {
    next: Arc<dyn Tool>,
    on_done: Arc<F>,
}

impl<F> Tool for TimingTool<F>
where
    F: Fn(&str, Duration, Option<&ToolError>) + Send + Sync,
{
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(&'a self, args: &'a RawValue, cx: &'a ToolCx) -> BoxFuture<'a, CallResult> {
        Box::pin(async move {
            let mut pending = Pending::new(|elapsed| {
                (self.on_done)(
                    &self.descriptor().name,
                    elapsed,
                    Some(&ToolError::cancelled()),
                );
            });
            let result = self.next.call(args, cx).await;
            let elapsed = pending.finish();
            (self.on_done)(&self.descriptor().name, elapsed, result.as_ref().err());
            result
        })
    }
}

// ---------------------------------------------------------------------------
// Logging

/// Logs each call's entry and exit through `tracing`, with the tool name
/// and correlation ID so parallel calls pair up. Context such as trace or
/// tenant IDs comes from the caller's enclosing spans, which `tracing`
/// attaches to every event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Logging {
    level: tracing::Level,
    max_args_bytes: Option<usize>,
}

impl Default for Logging {
    fn default() -> Self {
        Self {
            level: tracing::Level::INFO,
            max_args_bytes: None,
        }
    }
}

impl Logging {
    /// Entry and success lines at `INFO`, full arguments.
    pub fn new() -> Self {
        Self::default()
    }

    /// Level of the entry and success lines. Failures always log at `ERROR`.
    #[must_use]
    pub const fn with_success_level(mut self, level: tracing::Level) -> Self {
        self.level = level;
        self
    }

    /// Caps the logged arguments at `max_bytes`, cut on a character
    /// boundary.
    #[must_use]
    pub const fn with_args_truncation(mut self, max_bytes: usize) -> Self {
        self.max_args_bytes = Some(max_bytes);
        self
    }
}

impl Middleware for Logging {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        Arc::new(LoggingTool { next, cfg: *self })
    }
}

struct LoggingTool {
    next: Arc<dyn Tool>,
    cfg: Logging,
}

/// `tracing` levels are compile-time; dispatch a runtime level to them.
macro_rules! event_at {
    ($level:expr, $($rest:tt)+) => {
        match $level {
            tracing::Level::TRACE => tracing::trace!($($rest)+),
            tracing::Level::DEBUG => tracing::debug!($($rest)+),
            tracing::Level::INFO => tracing::info!($($rest)+),
            tracing::Level::WARN => tracing::warn!($($rest)+),
            tracing::Level::ERROR => tracing::error!($($rest)+),
        }
    };
}

impl Tool for LoggingTool {
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(&'a self, args: &'a RawValue, cx: &'a ToolCx) -> BoxFuture<'a, CallResult> {
        Box::pin(async move {
            let tool = self.descriptor().name.as_str();
            let call_id = &*cx.call_id;
            let shown = Truncated {
                s: args.get(),
                max: self.cfg.max_args_bytes,
            };
            event_at!(self.cfg.level, tool, call_id, args = %shown, "tool call");
            let mut pending = Pending::new(|elapsed| {
                let ms = elapsed.as_millis();
                tracing::warn!(tool, call_id, ms, "tool call cancelled");
            });
            let result = self.next.call(args, cx).await;
            let ms = pending.finish().as_millis();
            match &result {
                Ok(out) => {
                    let result_bytes = out.text.len();
                    event_at!(self.cfg.level, tool, call_id, ms, result_bytes, "tool ok");
                }
                Err(e) => tracing::error!(tool, call_id, ms, error = %e, "tool error"),
            }
            result
        })
    }
}

/// A call in flight: runs `on_drop` with the elapsed time if the call is
/// dropped before [`finish`](Self::finish).
struct Pending<F: FnMut(Duration)> {
    start: Instant,
    on_drop: Option<F>,
}

impl<F: FnMut(Duration)> Pending<F> {
    fn new(on_drop: F) -> Self {
        Self {
            start: Instant::now(),
            on_drop: Some(on_drop),
        }
    }

    /// The call finished: disarms the report and returns the elapsed time.
    fn finish(&mut self) -> Duration {
        self.on_drop = None;
        self.start.elapsed()
    }
}

impl<F: FnMut(Duration)> Drop for Pending<F> {
    fn drop(&mut self) {
        if let Some(mut report) = self.on_drop.take() {
            report(self.start.elapsed());
        }
    }
}

/// `s` cut to at most `max` bytes on a char boundary, with a marker naming
/// the full length. Formats lazily, so a filtered-out log line costs nothing.
/// (The Go reference cuts mid-character; logged in its backlog.)
struct Truncated<'a> {
    s: &'a str,
    max: Option<usize>,
}

impl std::fmt::Display for Truncated<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.s;
        match self.max {
            Some(max) if s.len() > max => {
                let cut = (0..=max)
                    .rev()
                    .find(|&i| s.is_char_boundary(i))
                    .unwrap_or(0);
                let head = s.get(..cut).unwrap_or_default();
                write!(f, "{head}...(truncated, {} bytes total)", s.len())
            }
            _ => f.write_str(s),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::schema::ToolSchema;
    use crate::{ToolErrorKind, ToolOutput};

    /// Sleeps `delay`, then echoes its arguments; counts calls.
    struct Echo {
        descriptor: ToolDescriptor,
        delay: Duration,
        calls: AtomicUsize,
    }

    impl Echo {
        fn new(delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                descriptor: ToolDescriptor::new("echo", "echo", ToolSchema::object()),
                delay,
                calls: AtomicUsize::new(0),
            })
        }
    }

    impl Tool for Echo {
        fn descriptor(&self) -> &ToolDescriptor {
            &self.descriptor
        }

        fn call<'a>(&'a self, args: &'a RawValue, _: &'a ToolCx) -> BoxFuture<'a, CallResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                tokio::time::sleep(self.delay).await;
                Ok(ToolOutput::text(args.get()))
            })
        }
    }

    fn raw(json: &str) -> Box<RawValue> {
        RawValue::from_string(json.to_owned()).unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_reports_its_own_budget() {
        let tool = chain(
            Echo::new(Duration::from_secs(10)),
            &[&Timeout::new(Duration::from_secs(2))],
        );
        let err = tool.call(&raw("{}"), &ToolCx::default()).await.unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::Timeout);
        assert_eq!(err.message(), "tools: tool call exceeded its 2s budget");
    }

    #[tokio::test]
    async fn validation_lets_null_through_for_optional_properties_only() {
        let schema = ToolSchema::from_value(&serde_json::json!({
            "type": "object",
            "properties": {"q": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["q"],
        }))
        .unwrap();
        let echo = Arc::new(Echo {
            descriptor: ToolDescriptor::new("echo", "echo", schema),
            delay: Duration::ZERO,
            calls: AtomicUsize::new(0),
        });
        let tool = chain(echo, &[&SchemaValidation]);
        let cx = ToolCx::default();
        tool.call(&raw(r#"{"q":"x","days":null}"#), &cx)
            .await
            .unwrap();
        let err = tool.call(&raw(r#"{"q":null}"#), &cx).await.unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::User);
    }

    /// Regression for the Go limiter, which let a concurrent burst through
    /// at once (see the gopheragent backlog).
    #[tokio::test(start_paused = true)]
    async fn rate_limit_spaces_a_concurrent_burst() {
        let tool = chain(Echo::new(Duration::ZERO), &[&RateLimit::per_second(1.0)]);
        let args = raw("{}");
        let cx = ToolCx::default();
        let call = || tool.call(&args, &cx);
        let start = Instant::now();
        let results = tokio::join!(call(), call(), call(), call(), call());
        assert_eq!(start.elapsed(), Duration::from_secs(4));
        for r in <[_; 5]>::from(results) {
            r.unwrap();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_call_cancelled_while_waiting_leaves_its_slot() {
        let tool = chain(Echo::new(Duration::ZERO), &[&RateLimit::per_second(1.0)]);
        let args = raw("{}");
        let cx = ToolCx::default();
        let start = Instant::now();
        tool.call(&args, &cx).await.unwrap();
        // Two callers give up while waiting for the next slot.
        for _ in 0..2 {
            let waited = tokio::time::timeout(Duration::from_millis(100), tool.call(&args, &cx));
            assert!(waited.await.is_err());
        }
        // The next call gets the slot one interval after the first call,
        // not three.
        tool.call(&args, &cx).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(1));
    }

    #[tokio::test(start_paused = true)]
    async fn a_tiny_rate_waits_a_year_without_overflowing() {
        let tool = chain(Echo::new(Duration::ZERO), &[&RateLimit::per_second(1e-300)]);
        let args = raw("{}");
        let cx = ToolCx::default();
        tool.call(&args, &cx).await.unwrap();
        let second = tokio::time::timeout(Duration::from_secs(3600), tool.call(&args, &cx));
        assert!(second.await.is_err());
    }

    #[test]
    fn non_positive_rate_means_no_limit() {
        let echo: Arc<dyn Tool> = Echo::new(Duration::ZERO);
        let wrapped = RateLimit::per_second(0.0).wrap(Arc::clone(&echo));
        assert!(Arc::ptr_eq(&echo, &wrapped));
    }

    #[tokio::test]
    async fn timing_sees_name_and_error() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let timing = Timing::new(move |name: &str, _: Duration, err: Option<&ToolError>| {
            sink.lock().unwrap().push((name.to_owned(), err.is_some()));
        });
        let tool = chain(Echo::new(Duration::ZERO), &[&timing]);
        tool.call(&raw("{}"), &ToolCx::default()).await.unwrap();
        assert_eq!(*seen.lock().unwrap(), [("echo".to_owned(), false)]);
    }

    #[tokio::test(start_paused = true)]
    async fn timing_reports_a_call_cut_off_by_an_outer_timeout() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let timing = Timing::new(move |_: &str, elapsed: Duration, err: Option<&ToolError>| {
            sink.lock()
                .unwrap()
                .push((elapsed, err.map(ToolError::kind)));
        });
        let timeout = Timeout::new(Duration::from_secs(1));
        let tool = chain(Echo::new(Duration::from_secs(5)), &[&timeout, &timing]);
        let err = tool.call(&raw("{}"), &ToolCx::default()).await.unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::Timeout);
        assert_eq!(
            *seen.lock().unwrap(),
            [(Duration::from_secs(1), Some(ToolErrorKind::Cancelled))]
        );
    }

    #[test]
    fn truncation_respects_char_boundaries() {
        let show = |s, max| Truncated { s, max }.to_string();
        assert_eq!(show("héllo", Some(2)), "h...(truncated, 6 bytes total)");
        assert_eq!(show("abc", Some(3)), "abc");
        assert_eq!(show("abc", None), "abc");
    }
}
