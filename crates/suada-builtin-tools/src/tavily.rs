//! [`Tavily`]: a search engine for agents.

use std::fmt;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, HeaderValue};
use reqwest::redirect::Policy;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use suada_core::BoxFuture;
use suada_tools::ToolError;

use crate::Error;
use crate::http::{failure, read_body};
use crate::web_search::{
    SearchBackend, SearchHit, SearchQuery, SearchResults, SearchTopic, TimeRange,
};

const NAME: &str = "web_search";
const DEFAULT_BASE_URL: &str = "https://api.tavily.com";
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);
/// Far more than a search returns.
const MAX_BYTES: usize = 4 * 1024 * 1024;
/// The most results the API gives.
const MAX_RESULTS: usize = 20;

/// Searches with [Tavily](https://tavily.com).
#[derive(Clone)]
pub struct Tavily {
    client: Client,
    /// `Bearer …`, marked as sensitive.
    key: HeaderValue,
    base_url: String,
    timeout: Duration,
}

impl Tavily {
    /// A client with an API key, waiting up to 15 s for an answer.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidApiKey`] when `api_key` is empty or cannot be sent,
    /// [`Error::Client`] when the HTTP client cannot be built.
    pub fn new(api_key: impl AsRef<str>) -> Result<Self, Error> {
        let key = api_key.as_ref().trim();
        if key.is_empty() {
            return Err(Error::InvalidApiKey);
        }
        let mut key =
            HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| Error::InvalidApiKey)?;
        key.set_sensitive(true);
        let client = Client::builder()
            .redirect(Policy::none())
            .build()
            .map_err(Error::Client)?;
        Ok(Self {
            client,
            key,
            base_url: DEFAULT_BASE_URL.to_owned(),
            timeout: DEFAULT_TIMEOUT,
        })
    }

    /// Another address of the API, such as a gateway's. It is sent the key.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// How long a search may take.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    async fn run(&self, query: &SearchQuery) -> Result<SearchResults, ToolError> {
        let failed = |err| failure(NAME, err, self.timeout);
        let body = Request {
            query: &query.text,
            search_depth: "basic",
            include_answer: true,
            max_results: query.max_results.min(MAX_RESULTS),
            topic: match query.topic {
                SearchTopic::General => "general",
                SearchTopic::News => "news",
            },
            time_range: query.within.map(|within| match within {
                TimeRange::Day => "day",
                TimeRange::Week => "week",
                TimeRange::Month => "month",
                TimeRange::Year => "year",
            }),
        };
        let body = serde_json::to_vec(&body).map_err(|err| {
            ToolError::other("web_search: the query cannot be sent").with_source(err)
        })?;
        let url = format!("{}/search", self.base_url.trim_end_matches('/'));
        let response = self
            .client
            .post(url)
            .timeout(self.timeout)
            .header(AUTHORIZATION, self.key.clone())
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .map_err(failed)?;
        check_status(response.status())?;
        let (body, _) = read_body(response, MAX_BYTES, NAME, self.timeout)
            .await?
            .undamaged(NAME)?;
        let found: Response = serde_json::from_slice(&body).map_err(|err| {
            ToolError::other("web_search: the search service's answer cannot be read")
                .with_source(err)
        })?;
        Ok(SearchResults {
            answer: found.answer.filter(|answer| !answer.is_empty()),
            hits: found
                .results
                .into_iter()
                .flatten()
                .filter_map(Hit::into_search_hit)
                .collect(),
        })
    }
}

impl fmt::Debug for Tavily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the key must never reach a log.
        f.debug_struct("Tavily")
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl SearchBackend for Tavily {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> BoxFuture<'a, Result<SearchResults, ToolError>> {
        Box::pin(self.run(query))
    }
}

fn check_status(status: StatusCode) -> Result<(), ToolError> {
    Err(match status.as_u16() {
        200..=299 => return Ok(()),
        401 | 403 => ToolError::permanent("web_search: the search service refused the API key"),
        // Tavily's own: the plan's limit, and the pay-as-you-go one.
        432 | 433 => {
            ToolError::permanent("web_search: the search service's usage limit is reached")
        }
        429 => ToolError::transient("web_search: too many searches; wait before the next"),
        400 | 422 => ToolError::user("web_search: the search service refused the query"),
        code @ 500.. => ToolError::transient(format!(
            "web_search: the search service failed with status {code}"
        )),
        code => ToolError::permanent(format!(
            "web_search: the search service answered with status {code}"
        )),
    })
}

#[derive(Serialize)]
struct Request<'a> {
    query: &'a str,
    search_depth: &'static str,
    include_answer: bool,
    max_results: usize,
    topic: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_range: Option<&'static str>,
}

#[derive(Deserialize)]
struct Response {
    answer: Option<String>,
    results: Option<Vec<Hit>>,
}

#[derive(Deserialize)]
struct Hit {
    title: Option<String>,
    url: Option<String>,
    content: Option<String>,
    published_date: Option<String>,
}

impl Hit {
    /// `None` without a URL: there is nothing to cite.
    fn into_search_hit(self) -> Option<SearchHit> {
        Some(SearchHit {
            title: self.title.unwrap_or_default(),
            url: self.url.filter(|url| !url.is_empty())?,
            text: self.content.unwrap_or_default(),
            published: self.published_date.filter(|date| !date.is_empty()),
        })
    }
}
