//! HTTP plumbing shared by provider crates: sending with retries, and
//! turning error responses into classified [`LlmError`]s.

use std::borrow::Cow;
use std::time::{Duration, SystemTime};

use reqwest::header::HeaderMap;
use reqwest::{RequestBuilder, Response};
use serde_json::value::RawValue;
use suada_core::LlmError;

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
/// `build` is called once per attempt. A failed response is classified by
/// [`status_error`]; it and a transport failure are retried when
/// [`LlmError::is_transient`] says so, unless `x-should-retry` decides. An
/// account out of credit (a 429 like a rate limit) is therefore not
/// retried.
///
/// Cancel-safe: dropping the future abandons the attempt in flight.
pub async fn send(
    provider: Cow<'static, str>,
    policy: &RetryPolicy,
    build: impl Fn() -> RequestBuilder,
) -> Result<Response, LlmError> {
    let mut retry = 0;
    loop {
        let (err, resend, server_delay) = match build().send().await {
            Ok(resp) if resp.status().is_success() => return Ok(resp),
            Ok(resp) => {
                let directive = should_retry(resp.headers());
                let delay = retry_after(resp.headers());
                let err = read_status_error(provider.clone(), resp).await;
                let resend = directive.unwrap_or_else(|| err.is_transient());
                (err, resend, delay)
            }
            Err(err) => {
                let resend = !err.is_builder();
                (transport(provider.clone(), err), resend, None)
            }
        };
        let honored = server_delay.is_none_or(|d| d <= policy.max_retry_after);
        if !(resend && honored && retry < policy.max_retries) {
            return Err(err);
        }
        tokio::time::sleep(server_delay.unwrap_or_else(|| policy.backoff(retry))).await;
        retry += 1;
    }
}

/// Wraps a transport failure.
pub fn transport(provider: impl Into<Cow<'static, str>>, err: reqwest::Error) -> LlmError {
    LlmError::Transport {
        provider: provider.into(),
        source: Box::new(err),
    }
}

/// The server's own word on resending a failed request: its
/// `x-should-retry` header, when it sends one.
pub fn should_retry(headers: &HeaderMap) -> Option<bool> {
    match headers.get("x-should-retry")?.as_bytes() {
        b"true" => Some(true),
        b"false" => Some(false),
        _ => None,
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
pub async fn read_status_error(provider: Cow<'static, str>, mut resp: Response) -> LlmError {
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
        *request_id = request_id_header(resp.headers()).map(Into::into);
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
/// no retry fixes a key or a missing model grant, and so does any status
/// whose code says the key is bad (some compatible servers send a 400);
/// everything else becomes [`LlmError::Status`].
///
/// The message is `{type}: {message}` from the
/// `{"error": {"type", "message"}}` body that the Anthropic and `OpenAI`
/// APIs send, or Gemini's `{"error": {"status", "message"}}`, or the body
/// text when it has another shape. The type alone is also kept as `kind`,
/// and a string `code` beside it as `code`.
pub fn status_error(
    provider: impl Into<Cow<'static, str>>,
    status: u16,
    retry_after: Option<Duration>,
    body: &[u8],
) -> LlmError {
    let provider = provider.into();
    let ErrorBody {
        kind,
        code,
        message,
    } = parse_error(body);
    let message = match &kind {
        Some(kind) => format!("{kind}: {message}"),
        None => message,
    };
    let bad_key = matches!(
        code.as_deref(),
        Some("invalid_api_key" | "account_deactivated" | "API_KEY_INVALID")
    );
    if bad_key || matches!(status, 401 | 403) {
        return LlmError::Auth { provider, message };
    }
    LlmError::Status {
        provider,
        status,
        message: message.into(),
        kind,
        code,
        request_id: None,
        retry_after,
    }
}

/// What an error body says.
struct ErrorBody {
    kind: Option<Box<str>>,
    code: Option<Box<str>>,
    message: String,
}

/// Reads a JSON error body; one of another shape is all message.
fn parse_error(body: &[u8]) -> ErrorBody {
    #[derive(serde::Deserialize)]
    struct Envelope<'a> {
        #[serde(borrow)]
        error: Detail<'a>,
    }
    #[derive(serde::Deserialize)]
    struct Detail<'a> {
        #[serde(default, rename = "type", borrow)]
        kind: Option<Cow<'a, str>>,
        /// Gemini's name for the type (`INVALID_ARGUMENT`).
        #[serde(default, borrow)]
        status: Option<Cow<'a, str>>,
        /// A string from `OpenAI`; Gemini and `OpenRouter` repeat the HTTP
        /// status here as a number, which says nothing new.
        #[serde(default, borrow)]
        code: Option<&'a RawValue>,
        #[serde(default, borrow)]
        message: Option<Cow<'a, str>>,
        /// Google's `google.rpc` details; an `ErrorInfo` names the reason
        /// (`API_KEY_INVALID`), which stands in for a string `code`.
        /// Read leniently: another server's `details` (`null`, text) must
        /// not cost the rest of the body.
        #[serde(default, borrow)]
        details: Option<&'a RawValue>,
    }
    match serde_json::from_slice::<Envelope<'_>>(body) {
        Ok(Envelope {
            error:
                Detail {
                    kind,
                    status,
                    code,
                    message: Some(message),
                    details,
                },
        }) => ErrorBody {
            kind: kind.or(status).map(|s| s.into_owned().into()),
            code: code
                .and_then(|raw| serde_json::from_str::<Box<str>>(raw.get()).ok())
                .or_else(|| google_reason(details?)),
            message: message.into_owned(),
        },
        _ => ErrorBody {
            kind: None,
            code: None,
            message: String::from_utf8_lossy(body).trim().to_owned(),
        },
    }
}

/// The first `reason` among Google's `google.rpc` details, skipping any
/// entry that is not an object.
fn google_reason(details: &RawValue) -> Option<Box<str>> {
    #[derive(serde::Deserialize)]
    struct GoogleDetail<'a> {
        #[serde(default, borrow)]
        reason: Option<Cow<'a, str>>,
    }
    let entries: Vec<&RawValue> = serde_json::from_str(details.get()).ok()?;
    entries.into_iter().find_map(|entry| {
        let detail: GoogleDetail<'_> = serde_json::from_str(entry.get()).ok()?;
        detail.reason.map(|r| r.into_owned().into())
    })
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
    fn only_a_clear_should_retry_header_counts() {
        for (value, want) in [("true", Some(true)), ("false", Some(false)), ("1", None)] {
            assert_eq!(should_retry(&headers(&[("x-should-retry", value)])), want);
        }
        assert_eq!(should_retry(&HeaderMap::new()), None);
    }

    #[test]
    fn a_string_code_is_kept_and_a_numeric_one_is_not() {
        let code = |body: &[u8]| match status_error("openai", 400, None, body) {
            LlmError::Status { code, .. } => code,
            other => panic!("{other:?}"),
        };
        let openai = br#"{"error":{"message":"m","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}"#;
        assert_eq!(code(openai).as_deref(), Some("context_length_exceeded"));
        assert_eq!(code(br#"{"error":{"message":"m","code":400}}"#), None);
        assert_eq!(code(br#"{"error":{"message":"m","code":null}}"#), None);
        let bad_key = br#"{"error":{"message":"m","code":"invalid_api_key"}}"#;
        assert!(matches!(
            status_error("openai", 400, None, bad_key),
            LlmError::Auth { .. }
        ));
    }

    #[test]
    fn an_invalid_google_key_is_an_auth_failure() {
        let body = br#"{"error":{"code":400,"message":"API key not valid.","status":"INVALID_ARGUMENT",
            "details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID"}]}}"#;
        let err = status_error("gemini", 400, None, body);
        assert!(matches!(err, LlmError::Auth { .. }), "{err:?}");
        let other = br#"{"error":{"code":400,"message":"bad","status":"INVALID_ARGUMENT"}}"#;
        let err = status_error("gemini", 400, None, other);
        assert!(
            matches!(
                err,
                LlmError::Status {
                    status: 400,
                    code: None,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn odd_details_cost_nothing_else_in_the_body() {
        for details in [
            "null",
            r#""some text""#,
            "[1]",
            r#"[1, {"reason": "API_KEY_INVALID"}]"#,
        ] {
            let body = format!(
                r#"{{"error":{{"message":"Incorrect API key","type":"invalid_request_error","code":"invalid_api_key","details":{details}}}}}"#
            );
            let err = status_error("compat", 400, None, body.as_bytes());
            assert!(matches!(err, LlmError::Auth { .. }), "{details}: {err:?}");
        }
        let skips = br#"{"error":{"message":"m","details":[1, {"reason":"API_KEY_INVALID"}]}}"#;
        let err = status_error("gemini", 400, None, skips);
        assert!(matches!(err, LlmError::Auth { .. }), "{err:?}");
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
                assert_eq!(&*message, "rate_limit_error: slow down");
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
                assert_eq!(&*message, "INVALID_ARGUMENT: bad field");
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
