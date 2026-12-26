//! [`HttpRequest`]: calls to JSON APIs and webhooks.

use std::collections::BTreeMap;
use std::time::Duration;

use reqwest::header::{
    ACCEPT_ENCODING, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, LOCATION, USER_AGENT,
};
use reqwest::redirect::Policy;
use reqwest::{Client, Method, Request, Url};
use schemars::JsonSchema;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use suada_core::BoxFuture;
use suada_tools::{Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput};

use crate::egress::Egress;
use crate::http::{AGENT, charset, decode_text, failure, read_body};
use crate::{Error, descriptor, parse_args};

const NAME: &str = "http_request";
const DESCRIPTION: &str = "Make an HTTP request to a URL, such as a JSON API or a webhook. Returns the status, headers and body; `truncated` is true when the body was longer than shown. A redirect is followed only for GET and HEAD, and only within the same site; otherwise its `location` header is returned.";

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);
/// With the rest of the answer, below the 50 000 characters past which the
/// agent drops a result from its context a few messages later.
const DEFAULT_MAX_BYTES: usize = 40_000;
/// Of the headers shown.
const MAX_HEADER_BYTES: usize = 4 * 1024;
/// Of the final URL, and of a header that is shown in part.
const MAX_VALUE_BYTES: usize = 2 * 1024;
const MAX_REDIRECTS: usize = 10;

const METHODS: [Method; 6] = [
    Method::GET,
    Method::HEAD,
    Method::POST,
    Method::PUT,
    Method::PATCH,
    Method::DELETE,
];

/// Headers the model may not set. `host` would reach another site behind an
/// allowed address; the others frame the message or steer the connection.
const FORBIDDEN_HEADERS: [&str; 11] = [
    // Set here, by what can be decompressed.
    "accept-encoding",
    "connection",
    "content-length",
    "expect",
    "host",
    "keep-alive",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// Headers that say nothing to a model. `date` also makes two equal answers
/// differ, so a model repeating itself would go unnoticed.
const OMITTED_HEADERS: [&str; 5] = [
    "connection",
    "content-length",
    "date",
    "keep-alive",
    "transfer-encoding",
];

/// The `http_request` tool: any HTTP request to a host its [`Egress`]
/// allows.
///
/// Every call requires confirmation, since one can change or give away
/// anything; an agent's permission policy can let some through, such as
/// `GET`s to one host. The person approves one request, so a redirect is
/// followed only for `GET` and `HEAD`, and only to the same scheme, host and
/// port. The model is shown any other, and can ask for it.
///
/// The answer is JSON: `status`, `final_url`, `headers`, `body` and
/// `truncated`, and `headers_omitted` when there were too many. An error
/// status is an answer, not a failure.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    descriptor: ToolDescriptor,
    /// Follows redirects within a site.
    following: Client,
    /// Follows none: for requests that change something.
    direct: Client,
    egress: Egress,
    timeout: Duration,
    max_bytes: usize,
}

impl HttpRequest {
    /// The tool, with a limit of 15 s a request and 40 000 bytes a body.
    ///
    /// # Errors
    ///
    /// [`Error::Client`] when the HTTP client cannot be built.
    pub fn new(egress: Egress) -> Result<Self, Error> {
        let redirects = Policy::custom(|attempt| {
            let last = attempt.previous().last();
            if !last.is_some_and(|last| last.origin() == attempt.url().origin()) {
                attempt.stop()
            } else if attempt.previous().len() > MAX_REDIRECTS {
                attempt.error("too many redirects")
            } else {
                attempt.follow()
            }
        });
        Ok(Self {
            descriptor: descriptor::<Args>(NAME, DESCRIPTION)?.with_confirmation(true),
            following: egress.client(redirects)?,
            direct: egress.client(Policy::none())?,
            egress,
            timeout: DEFAULT_TIMEOUT,
            max_bytes: DEFAULT_MAX_BYTES,
        })
    }

    /// How long a request may take, its body and redirects included.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// How much of a body is shown, counted as it is written in the answer:
    /// a quote in a JSON string takes two bytes.
    #[must_use]
    pub const fn with_max_bytes(mut self, max: usize) -> Self {
        self.max_bytes = max;
        self
    }

    /// Whether each call requires confirmation. On by default: turn it off
    /// only when nothing the hosts allow needs a person.
    #[must_use]
    pub fn with_confirmation(mut self, yes: bool) -> Self {
        self.descriptor = self.descriptor.with_confirmation(yes);
        self
    }

    async fn run(&self, args: Args) -> Result<ToolOutput, ToolError> {
        let request = self.request(args)?;
        let is_safe = matches!(*request.method(), Method::GET | Method::HEAD);
        let client = if is_safe {
            &self.following
        } else {
            &self.direct
        };
        let response = client
            .execute(request)
            .await
            .map_err(|err| failure(NAME, err, self.timeout))?;
        let (status, final_url) = (
            response.status().as_u16(),
            shortened(response.url().as_str()),
        );
        let (headers, headers_omitted) = shown_headers(response.headers());
        let kind = response.headers().get(CONTENT_TYPE);
        let charset = kind.and_then(|kind| charset(kind.to_str().ok()?));
        let read = read_body(response, self.max_bytes, NAME, self.timeout).await?;
        let (mut truncated, len) = (read.is_cut, read.bytes.len());
        let body = if read.is_damaged {
            // The request was carried out: its status still counts.
            "[the compressed body is damaged]".to_owned()
        } else if let Some(mut text) = decode_text(read.bytes, charset, truncated) {
            let fits = start_as_json(&text, self.max_bytes).len();
            truncated |= fits < text.len();
            text.truncate(fits);
            text
        } else {
            format!("[{len} bytes that are not text]")
        };
        let answer = Answer {
            status,
            final_url,
            headers,
            headers_omitted,
            body,
            truncated,
        };
        serde_json::to_string(&answer)
            .map(ToolOutput::text)
            .map_err(|err| {
                ToolError::other("http_request: the answer cannot be shown").with_source(err)
            })
    }

    fn request(&self, args: Args) -> Result<Request, ToolError> {
        let refused = |why: String| ToolError::user(format!("{NAME}: {why}"));
        let method = args.method.as_deref().unwrap_or_default().trim();
        let method = if method.is_empty() {
            Method::GET
        } else {
            METHODS
                .into_iter()
                .find(|known| known.as_str().eq_ignore_ascii_case(method))
                .ok_or_else(|| refused(format!("the method {method:?} is not allowed")))?
        };
        let url: Url = args
            .url
            .trim()
            .parse()
            .map_err(|err| refused(format!("not a valid URL: {err}")))?;
        self.egress
            .check(&url)
            .map_err(|why| refused(format!("not requested: {why}")))?;

        let mut headers = HeaderMap::new();
        for (name, value) in args.headers.into_iter().flatten() {
            let (Ok(name), Ok(value)) = (
                HeaderName::from_bytes(name.trim().as_bytes()),
                HeaderValue::from_str(value.trim()),
            ) else {
                return Err(refused(format!("the header {name:?} is malformed")));
            };
            if FORBIDDEN_HEADERS.contains(&name.as_str()) {
                return Err(refused(format!("the header {name} cannot be set")));
            }
            // The person approving would see two, the server get one.
            if headers.contains_key(&name) {
                return Err(refused(format!("the header {name} is given twice")));
            }
            headers.insert(name, value);
        }
        headers.insert(ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
        headers
            .entry(USER_AGENT)
            .or_insert(HeaderValue::from_static(AGENT));

        let body = args.body.filter(|body| !body.is_empty());
        if body.is_some() && matches!(method, Method::GET | Method::HEAD) {
            return Err(refused(format!("a {method} request takes no body")));
        }
        let mut request = self.direct.request(method, url).timeout(self.timeout);
        if let Some(body) = body {
            // Most APIs refuse JSON not said to be JSON, and models forget.
            if serde_json::from_str::<IgnoredAny>(&body).is_ok() {
                headers
                    .entry(CONTENT_TYPE)
                    .or_insert(HeaderValue::from_static("application/json"));
            }
            request = request.body(body);
        }
        request
            .headers(headers)
            .build()
            .map_err(|err| failure(NAME, err, self.timeout))
    }
}

impl Tool for HttpRequest {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move { self.run(parse_args(NAME, args)?).await })
    }
}

#[derive(Deserialize, JsonSchema)]
struct Args {
    /// Absolute http or https URL.
    url: String,
    /// HTTP method. Defaults to GET.
    // Read as text: models write `get` too.
    #[schemars(with = "Option<MethodName>")]
    method: Option<String>,
    /// Request headers, by name.
    headers: Option<BTreeMap<String, String>>,
    /// Request body, JSON as a string. Not for GET and HEAD.
    body: Option<String>,
}

#[derive(JsonSchema)]
#[schemars(rename_all = "UPPERCASE")]
#[expect(dead_code, reason = "only its schema is used")]
enum MethodName {
    Get,
    Head,
    Post,
    Put,
    Patch,
    Delete,
}

#[derive(Serialize)]
struct Answer {
    status: u16,
    final_url: String,
    headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "is_zero")]
    headers_omitted: usize,
    body: String,
    truncated: bool,
}

#[expect(clippy::trivially_copy_pass_by_ref, reason = "serde's signature")]
const fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// How many bytes `c` takes in a JSON string.
const fn json_char_len(c: char) -> usize {
    match c {
        '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
        '\0'..='\u{1f}' => 6,
        _ => c.len_utf8(),
    }
}

fn json_len(text: &str) -> usize {
    text.chars().map(json_char_len).sum()
}

/// The start of `text` that takes up to `max` bytes in a JSON string.
fn start_as_json(text: &str, max: usize) -> &str {
    let mut len = 0;
    let end = text.char_indices().find(|&(_, c)| {
        len += json_char_len(c);
        len > max
    });
    end.and_then(|(at, _)| text.get(..at)).unwrap_or(text)
}

fn shortened(value: &str) -> String {
    let start = start_as_json(value, MAX_VALUE_BYTES);
    if start.len() == value.len() {
        value.to_owned()
    } else {
        format!("{start}…")
    }
}

/// The headers worth showing, as many as fit, and how many did not. One sent
/// several times is joined by commas.
fn shown_headers(headers: &HeaderMap) -> (BTreeMap<String, String>, usize) {
    let mut shown = BTreeMap::new();
    let mut omitted = 0;
    let mut room = MAX_HEADER_BYTES;
    // What the model acts on goes before the rest.
    let first = [LOCATION, CONTENT_TYPE];
    let rest = headers.keys().filter(|name| !first.contains(name));
    for name in first.iter().chain(rest) {
        if OMITTED_HEADERS.contains(&name.as_str()) || !headers.contains_key(name) {
            continue;
        }
        let mut all = String::new();
        for value in headers.get_all(name) {
            if !all.is_empty() {
                all.push_str(", ");
            }
            all.push_str(&String::from_utf8_lossy(value.as_bytes()));
        }
        if first.contains(name) {
            all = shortened(&all);
        }
        let len = json_len(name.as_str()) + json_len(&all) + r#""":"","#.len();
        match room.checked_sub(len) {
            Some(left) => {
                room = left;
                shown.insert(name.as_str().to_owned(), all);
            }
            None => omitted += 1,
        }
    }
    (shown, omitted)
}

#[cfg(test)]
mod tests {
    use suada_tools::ToolErrorKind;

    use super::*;

    fn build(args: &str) -> Result<Request, ToolError> {
        let tool = HttpRequest::new(Egress::public()).unwrap();
        tool.request(serde_json::from_str(args).unwrap())
    }

    #[test]
    fn headers_that_frame_the_request_or_name_another_site_are_refused() {
        for name in FORBIDDEN_HEADERS {
            let args = format!(r#"{{"url":"http://a.com","headers":{{"{name}":"x"}}}}"#);
            assert!(build(&args).is_err(), "{name}");
        }
        for name in ["authorization", "accept", "x-api-key", "cookie"] {
            let args = format!(r#"{{"url":"http://a.com","headers":{{"{name}":"x"}}}}"#);
            assert_eq!(build(&args).unwrap().headers()[name], "x");
        }
    }

    #[test]
    fn headers_are_shown_as_far_as_they_fit_the_useful_ones_first() {
        let mut headers = HeaderMap::new();
        headers.insert("a-policy", "x".repeat(MAX_HEADER_BYTES).parse().unwrap());
        headers.append("link", HeaderValue::from_static("1"));
        headers.append("link", HeaderValue::from_static("2"));
        headers.insert(LOCATION, HeaderValue::from_static("/next"));
        headers.insert("date", HeaderValue::from_static("today"));
        let (shown, omitted) = shown_headers(&headers);
        let want = [("link", "1, 2"), ("location", "/next")];
        assert_eq!(
            shown,
            want.map(|(k, v)| (k.to_owned(), v.to_owned())).into()
        );
        assert_eq!(omitted, 1);

        let long = "/".repeat(10_000).parse().unwrap();
        headers.insert(LOCATION, long);
        let (shown, _) = shown_headers(&headers);
        assert_eq!(
            shown["location"],
            format!("{}…", "/".repeat(MAX_VALUE_BYTES))
        );
    }

    #[test]
    fn the_size_of_text_in_json_is_known() {
        let all: String = ('\0'..='\u{ff}').chain("日🦀".chars()).collect();
        let json = serde_json::to_string(&all).unwrap();
        assert_eq!(json_len(&all) + 2, json.len());
        assert_eq!(start_as_json("a\"é", 2), "a");
        assert_eq!(start_as_json("a\"é", 4), "a\"");
        assert_eq!(start_as_json("a\"é", 5), "a\"é");
    }

    #[test]
    fn what_a_request_may_not_hold_is_refused_before_it_is_sent() {
        for (args, why) in [
            (r#"{"url":"ftp://a.com"}"#, "only http and https"),
            (r#"{"url":"a.com/x"}"#, "not a valid URL"),
            (r#"{"url":"http://10.0.0.1"}"#, "not on the public internet"),
            (
                r#"{"url":"http://a.com","method":"TRACE"}"#,
                "\"TRACE\" is not allowed",
            ),
            (r#"{"url":"http://a.com","body":"x"}"#, "takes no body"),
            (
                r#"{"url":"http://a.com","headers":{"HOST":"b"}}"#,
                "host cannot be set",
            ),
            (
                r#"{"url":"http://a.com","headers":{"a":"b\r\nc: d"}}"#,
                "malformed",
            ),
        ] {
            let err = build(args).unwrap_err();
            assert_eq!(err.kind(), ToolErrorKind::User, "{args}");
            assert!(err.message().contains(why), "{args}: {err}");
        }
    }

    #[test]
    fn a_json_body_is_said_to_be_json_unless_the_model_says_otherwise() {
        let kind = |args: &str| {
            let request = build(args).unwrap();
            let kind = request.headers().get(CONTENT_TYPE);
            kind.map(|kind| kind.to_str().unwrap().to_owned())
        };
        let json = kind(r#"{"url":"http://a.com","method":"post","body":"{\"a\":1}"}"#);
        assert_eq!(json.as_deref(), Some("application/json"));
        let form = kind(r#"{"url":"http://a.com","method":"POST","body":"a=1"}"#);
        assert_eq!(form, None);
        let own = kind(
            r#"{"url":"http://a.com","method":"POST","body":"1","headers":{"Content-Type":"text/x"}}"#,
        );
        assert_eq!(own.as_deref(), Some("text/x"));
    }

    #[test]
    fn the_schema_lists_the_methods() {
        let tool = HttpRequest::new(Egress::public()).unwrap();
        let schema = tool.descriptor.parameters.to_value();
        let names = METHODS.map(|method| method.to_string());
        assert_eq!(
            schema["properties"]["method"]["enum"],
            serde_json::json!(names)
        );
        assert_eq!(schema["required"], serde_json::json!(["url"]));
    }
}
