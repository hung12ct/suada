//! HTTP plumbing shared by provider crates: sending with retries, and
//! turning error responses into classified [`LlmError`]s.

use std::time::{Duration, SystemTime};

use reqwest::header::HeaderMap;
use reqwest::{RequestBuilder, Response, StatusCode};
use suada_core::{LlmError, is_transient_status};

/// Bytes of an error body kept for the error message.
const MAX_ERROR_BODY: usize = 8 * 1024;

/// When to resend a request that failed before its response started.
///
/// Matches the official Anthropic SDKs: two retries, exponential backoff
/// from 0.5 s capped at 8 s with up to 25 % jitter, and the server's
/// `retry-after-ms`/`retry-after` when it sends one. Unlike them, a server
/// delay longer than [`max_retry_after`](Self::with_max_retry_after) is not
/// waited out: the error returns at once, carrying the delay, so the
/// caller decides.
///
/// Retries happen only before any output: once a response streams, a
/// failure is the stream's last item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RetryPolicy {
    /// Attempts after the first.
    pub max_retries: u32,
    /// Backoff before the first retry; doubles each time.
    pub initial_delay: Duration,
    /// Backoff ceiling.
    pub max_delay: Duration,
    /// Longest server-requested delay to honor.
    pub max_retry_after: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 2,
            initial_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(8),
            max_retry_after: Duration::from_secs(60),
        }
    }
}

impl RetryPolicy {
    /// Never retries.
    pub const NONE: Self = Self {
        max_retries: 0,
        initial_delay: Duration::ZERO,
        max_delay: Duration::ZERO,
        max_retry_after: Duration::ZERO,
    };

    /// Sets the number of retries.
    #[must_use]
    pub const fn with_max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }

    /// Sets the backoff before the first retry and its ceiling.
    #[must_use]
    pub const fn with_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.initial_delay = initial;
        self.max_delay = max;
        self
    }

    /// Sets the longest server-requested delay to wait out.
    #[must_use]
    pub const fn with_max_retry_after(mut self, max: Duration) -> Self {
        self.max_retry_after = max;
        self
    }

    /// Backoff before retry number `retry` (0-based), jittered down by up
    /// to a quarter so concurrent clients spread out.
    fn backoff(&self, retry: u32) -> Duration {
        let exp = self
            .initial_delay
            .saturating_mul(1u32.checked_shl(retry).unwrap_or(u32::MAX));
        let delay = exp.min(self.max_delay);
        delay.mul_f64(1.0 - fastrand::f64() * 0.25)
    }
}

/// Sends the request `build` makes, retrying per `policy`, and returns the
/// first successful response.
///
/// `build` is called once per attempt. A transport failure or a transient
/// status ([`is_transient_status`], or `x-should-retry: true`) is retried;
/// `x-should-retry: false` vetoes a retry. The final failure is classified
/// by [`status_error`].
///
/// Cancel-safe: dropping the future abandons the attempt in flight.
pub async fn send(
    provider: &'static str,
    policy: &RetryPolicy,
    build: impl Fn() -> RequestBuilder,
) -> Result<Response, LlmError> {
    let mut retry = 0;
    loop {
        let can_retry = retry < policy.max_retries;
        let wait = match build().send().await {
            Ok(resp) if resp.status().is_success() => return Ok(resp),
            Ok(resp) => {
                let status = resp.status();
                let headers = resp.headers();
                let server_delay = retry_after(headers);
                let honored = server_delay.is_none_or(|d| d <= policy.max_retry_after);
                if !(can_retry && honored && should_retry(status, headers)) {
                    return Err(read_status_error(provider, resp).await);
                }
                server_delay.unwrap_or_else(|| policy.backoff(retry))
            }
            Err(err) if can_retry && !err.is_builder() => policy.backoff(retry),
            Err(err) => return Err(transport(provider, err)),
        };
        tokio::time::sleep(wait).await;
        retry += 1;
    }
}

/// Wraps a transport failure.
pub fn transport(provider: &'static str, err: reqwest::Error) -> LlmError {
    LlmError::Transport {
        provider,
        source: Box::new(err),
    }
}

/// Whether a failed response may be resent: the server's `x-should-retry`
/// header when present, otherwise [`is_transient_status`].
pub fn should_retry(status: StatusCode, headers: &HeaderMap) -> bool {
    match headers
        .get("x-should-retry")
        .map(reqwest::header::HeaderValue::as_bytes)
    {
        Some(b"true") => true,
        Some(b"false") => false,
        _ => is_transient_status(status.as_u16()),
    }
}

/// The delay a response asks for: `retry-after-ms`, else `retry-after` in
/// seconds (fractions allowed) or as an HTTP date. Negative or past values
/// mean "now".
pub fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let header = |name| headers.get(name).and_then(|v| v.to_str().ok());
    let secs = |v: &str, unit: f64| {
        v.trim()
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .map(|n| Duration::try_from_secs_f64((n * unit).max(0.0)).unwrap_or(Duration::MAX))
    };
    if let Some(d) = header("retry-after-ms").and_then(|v| secs(v, 1e-3)) {
        return Some(d);
    }
    let value = header("retry-after")?;
    secs(value, 1.0).or_else(|| {
        let at = httpdate::parse_http_date(value).ok()?;
        Some(at.duration_since(SystemTime::now()).unwrap_or_default())
    })
}

/// Reads a bounded prefix of an error response and classifies it.
pub async fn read_status_error(provider: &'static str, mut resp: Response) -> LlmError {
    let status = resp.status();
    let retry_after = retry_after(resp.headers());
    let mut body = Vec::new();
    // A read failure only shortens the message; the status is the error.
    while let Ok(Some(chunk)) = resp.chunk().await {
        let room = MAX_ERROR_BODY - body.len();
        body.extend_from_slice(chunk.get(..room).unwrap_or(&chunk));
        if body.len() >= MAX_ERROR_BODY {
            break;
        }
    }
    let mut err = status_error(provider, status.as_u16(), retry_after, &body);
    if let LlmError::Status { request_id, .. } = &mut err {
        *request_id = request_id_header(resp.headers());
    }
    err
}

/// The request ID a provider sends: `request-id` (Anthropic) or
/// `x-request-id` (`OpenAI` and most gateways).
pub fn request_id_header(headers: &HeaderMap) -> Option<String> {
    ["request-id", "x-request-id"]
        .into_iter()
        .find_map(|name| headers.get(name)?.to_str().ok())
        .map(str::to_owned)
}

/// Classifies an HTTP error: 401 and 403 become [`LlmError::Auth`], since
/// no retry fixes a key or a missing model grant; everything else becomes
/// [`LlmError::Status`].
///
/// The message is `{type}: {message}` from the
/// `{"error": {"type", "message"}}` body that the Anthropic and `OpenAI`
/// APIs send, or Gemini's `{"error": {"status", "message"}}`, or the body
/// text when it has another shape. The type alone is also kept as `kind`.
pub fn status_error(
    provider: &'static str,
    status: u16,
    retry_after: Option<Duration>,
    body: &[u8],
) -> LlmError {
    let (kind, message) = parse_error(body);
    let message = match &kind {
        Some(kind) => format!("{kind}: {message}"),
        None => message,
    };
    match status {
        401 | 403 => LlmError::Auth { provider, message },
        _ => LlmError::Status {
            provider,
            status,
            message,
            kind,
            request_id: None,
            retry_after,
        },
    }
}

/// Extracts `{type}: {message}` from a JSON error body.
pub fn error_message(body: &[u8]) -> String {
    match parse_error(body) {
        (Some(kind), message) => format!("{kind}: {message}"),
        (None, message) => message,
    }
}

/// The error type and message of a JSON error body, or no type and the
/// body text.
fn parse_error(body: &[u8]) -> (Option<String>, String) {
    #[derive(serde::Deserialize)]
    struct Envelope<'a> {
        #[serde(borrow)]
        error: Detail<'a>,
    }
    #[derive(serde::Deserialize)]
    struct Detail<'a> {
        #[serde(default, rename = "type", borrow)]
        kind: Option<std::borrow::Cow<'a, str>>,
        /// Gemini's name for the type (`INVALID_ARGUMENT`); it also sends
        /// a numeric `code`, ignored.
        #[serde(default, borrow)]
        status: Option<std::borrow::Cow<'a, str>>,
        #[serde(default, borrow)]
        message: Option<std::borrow::Cow<'a, str>>,
    }
    match serde_json::from_slice::<Envelope<'_>>(body) {
        Ok(Envelope {
            error:
                Detail {
                    kind,
                    status,
                    message: Some(message),
                },
        }) => (kind.or(status).map(Into::into), message.into_owned()),
        _ => (None, String::from_utf8_lossy(body).trim().to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use reqwest::header::HeaderValue;

    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(*k, HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn retry_after_prefers_milliseconds_then_seconds_then_dates() {
        let ms = headers(&[("retry-after-ms", "250"), ("retry-after", "9")]);
        assert_eq!(retry_after(&ms), Some(Duration::from_millis(250)));
        assert_eq!(
            retry_after(&headers(&[("retry-after", "1.5")])),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(
            retry_after(&headers(&[("retry-after", "-3")])),
            Some(Duration::ZERO)
        );
        let past = headers(&[("retry-after", "Wed, 21 Oct 2015 07:28:00 GMT")]);
        assert_eq!(retry_after(&past), Some(Duration::ZERO));
        let future = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(120));
        let d = retry_after(&headers(&[("retry-after", &future)])).unwrap();
        assert!(
            d > Duration::from_secs(100) && d <= Duration::from_secs(120),
            "{d:?}"
        );
        assert_eq!(retry_after(&headers(&[("retry-after", "soon")])), None);
        assert_eq!(retry_after(&HeaderMap::new()), None);
    }

    #[test]
    fn should_retry_header_overrides_status() {
        let yes = headers(&[("x-should-retry", "true")]);
        let no = headers(&[("x-should-retry", "false")]);
        assert!(should_retry(StatusCode::BAD_REQUEST, &yes));
        assert!(!should_retry(StatusCode::INTERNAL_SERVER_ERROR, &no));
        assert!(should_retry(
            StatusCode::TOO_MANY_REQUESTS,
            &HeaderMap::new()
        ));
        assert!(!should_retry(StatusCode::NOT_FOUND, &HeaderMap::new()));
    }

    #[test]
    fn status_error_extracts_type_and_message() {
        let body = br#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
        match status_error("anthropic", 429, Some(Duration::from_secs(1)), body) {
            LlmError::Status {
                status,
                message,
                retry_after,
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(message, "rate_limit_error: slow down");
                assert_eq!(retry_after, Some(Duration::from_secs(1)));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            status_error("anthropic", 403, None, b"nope"),
            LlmError::Auth { ref message, .. } if message == "nope"
        ));
    }

    #[test]
    fn a_gemini_error_body_gives_its_status_as_the_kind() {
        let body = br#"{"error":{"code":400,"message":"bad field","status":"INVALID_ARGUMENT"}}"#;
        match status_error("gemini", 400, None, body) {
            LlmError::Status { message, kind, .. } => {
                assert_eq!(message, "INVALID_ARGUMENT: bad field");
                assert_eq!(kind.as_deref(), Some("INVALID_ARGUMENT"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_request_id_comes_from_either_header() {
        let anthropic = headers(&[("request-id", "req_1")]);
        let openai = headers(&[("x-request-id", "req_2")]);
        assert_eq!(request_id_header(&anthropic).as_deref(), Some("req_1"));
        assert_eq!(request_id_header(&openai).as_deref(), Some("req_2"));
        assert_eq!(request_id_header(&HeaderMap::new()), None);
    }

    #[test]
    fn backoff_doubles_to_the_cap_with_bounded_jitter() {
        let p = RetryPolicy::default();
        for (retry, base) in [(0, 500), (1, 1000), (2, 2000), (5, 8000), (40, 8000)] {
            let d = p.backoff(retry).as_millis();
            assert!(d <= base && d >= base * 3 / 4, "retry {retry}: {d}ms");
        }
    }
}
