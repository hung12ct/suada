//! OTLP over HTTP.

use std::fmt;
use std::io::Write as _;
use std::time::{Duration, SystemTime};

use bytes::Bytes;
use flate2::Compression;
use flate2::write::GzEncoder;
use opentelemetry_proto::tonic::collector::logs::v1::{
    ExportLogsServiceRequest, ExportLogsServiceResponse,
};
use prost::Message as _;
use reqwest::header::{
    CONTENT_ENCODING, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, RETRY_AFTER,
};
use reqwest::{Certificate, Client, Identity, Response, StatusCode, Url, redirect};

use super::{Failure, OtlpError, OtlpSinkBuilder, Retry, config, excerpt, shown};
use crate::error::Error;

/// What is read of an answer at most; a collector's is a few bytes.
const MAX_ANSWER: usize = 64 * 1024;

pub(super) struct Http {
    client: Client,
    url: Url,
    headers: HeaderMap,
    gzip: bool,
}

impl fmt::Debug for Http {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: a query may hold a token.
        f.debug_struct("Http")
            .field("url", &shown(self.url.as_str()))
            .field("gzip", &self.gzip)
            .finish_non_exhaustive()
    }
}

impl Http {
    pub(super) fn new(settings: &OtlpSinkBuilder) -> Result<Self, Error> {
        let mut url = Url::parse(&settings.endpoint).map_err(|err| config("endpoint", err))?;
        // The path, before any query.
        let path = format!("{}/v1/logs", url.path().trim_end_matches('/'));
        url.set_path(&path);
        let mut headers = HeaderMap::new();
        for (name, value) in &settings.headers {
            let parsed = name.parse::<HeaderName>();
            let name = parsed.map_err(|_| config("header", "a name is not valid"))?;
            let mut value = HeaderValue::from_str(value)
                .map_err(|_| config("header", format_args!("the value of {name} is not valid")))?;
            value.set_sensitive(true);
            headers.insert(name, value);
        }
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-protobuf"),
        );
        if settings.gzip {
            headers.insert(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        }
        // Following a redirect would turn the POST into a GET that stores
        // nothing and may well answer 200.
        //
        // Over HTTP/1.1 an attempt without an answer closes its connection;
        // over HTTP/2 the next one would use the same dead one. There is
        // one request at a time, so nothing is lost.
        let mut client = Client::builder()
            .redirect(redirect::Policy::none())
            .http1_only();
        if let Some(pem) = &settings.tls.ca {
            let roots = Certificate::from_pem_bundle(pem)
                .map_err(|_| config("ca_certificate", "is not PEM"))?;
            if roots.is_empty() {
                return Err(config("ca_certificate", "holds no certificate"));
            }
            client = client.tls_certs_only(roots);
        }
        if let Some((certificate, key)) = &settings.tls.identity {
            let pem = [certificate.as_slice(), b"\n", key].concat();
            let identity = Identity::from_pem(&pem)
                .map_err(|_| config("client_identity", "is not a PEM certificate and key"))?;
            client = client.identity(identity);
        }
        let client = client.build().map_err(|err| config("client", err))?;
        Ok(Self {
            client,
            url,
            headers,
            gzip: settings.gzip,
        })
    }

    /// The body of `request`. A large one takes milliseconds, off the
    /// runtime's threads.
    pub(super) async fn encode(
        &self,
        request: ExportLogsServiceRequest,
    ) -> Result<Bytes, OtlpError> {
        let compress = self.gzip;
        let encode = move || {
            let body = request.encode_to_vec();
            if compress { gzip(&body) } else { Ok(body) }
        };
        tokio::task::spawn_blocking(encode)
            .await
            .map_err(|err| OtlpError::Transport(err.into()))?
            .map(Bytes::from)
            .map_err(|err| OtlpError::Transport(err.into()))
    }

    pub(super) async fn export(&self, body: Bytes) -> Result<ExportLogsServiceResponse, Failure> {
        let sent = self
            .client
            .post(self.url.clone())
            .headers(self.headers.clone())
            .body(body)
            .send()
            .await
            .map_err(|err| transport(err.without_url(), Retry::Backoff))?;
        let status = sent.status();
        let retry = retry_for(status, sent.headers());
        let answer = read(sent)
            .await
            .map_err(|err| transport(err.without_url(), Retry::Backoff))?;
        if !status.is_success() {
            return Err(Failure {
                error: OtlpError::Refused {
                    status: status.to_string(),
                    message: excerpt(&String::from_utf8_lossy(&answer)),
                },
                retry,
            });
        }
        // Not a collector's answer: a login page, a proxy's greeting.
        ExportLogsServiceResponse::decode(answer.as_slice())
            .map_err(|err| transport(err, Retry::Never))
    }
}

fn transport(err: impl Into<Box<dyn std::error::Error + Send + Sync>>, retry: Retry) -> Failure {
    Failure {
        error: OtlpError::Transport(err.into()),
        retry,
    }
}

/// The statuses OTLP says to retry.
fn retry_for(status: StatusCode, headers: &HeaderMap) -> Retry {
    if !matches!(status.as_u16(), 429 | 502 | 503 | 504) {
        return Retry::Never;
    }
    headers
        .get(RETRY_AFTER)
        .and_then(|v| delay(v.to_str().ok()?.trim()))
        .map_or(Retry::Backoff, Retry::After)
}

/// A `Retry-After`: seconds, or an HTTP date.
fn delay(text: &str) -> Option<Duration> {
    if let Ok(seconds) = text.parse() {
        return Some(Duration::from_secs(seconds));
    }
    let at = httpdate::parse_http_date(text).ok()?;
    Some(at.duration_since(SystemTime::now()).unwrap_or_default())
}

async fn read(mut response: Response) -> Result<Vec<u8>, reqwest::Error> {
    let mut answer = Vec::new();
    while answer.len() < MAX_ANSWER
        && let Some(chunk) = response.chunk().await?
    {
        answer.extend_from_slice(&chunk);
    }
    Ok(answer)
}

fn gzip(body: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = GzEncoder::new(Vec::new(), Compression::fast());
    out.write_all(body)?;
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retry_after_is_seconds_or_a_date() {
        assert_eq!(delay("7"), Some(Duration::from_secs(7)));
        assert_eq!(
            delay("Wed, 21 Oct 2015 07:28:00 GMT"),
            Some(Duration::ZERO),
            "past"
        );
        let soon = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(60));
        assert!(delay(&soon).unwrap() > Duration::from_secs(50));
        assert_eq!(delay("soon"), None);
    }

    #[test]
    fn the_path_goes_before_a_query() {
        let settings = super::super::OtlpSink::builder("https://c:4318/in/?key=1");
        let http = Http::new(&settings).unwrap();
        assert_eq!(http.url.as_str(), "https://c:4318/in/v1/logs?key=1");
    }
}
