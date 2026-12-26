//! Ready-made tools for suada agents, each behind its cargo feature:
//!
//! - `HttpRequest` (`http-request`) calls JSON APIs and webhooks, each call
//!   once a person approves it.
//! - `ReadUrl` (`read-url`) reads the text of a web page.
//! - `FileRead` (`file-read`) reads text files below one directory.
//! - `WebSearch` (`web-search`) searches the web through a `SearchBackend`,
//!   such as `Tavily`.
//!
//! # Where requests may go
//!
//! The model picks the URLs, and a page it reads may tell it which. So
//! `HttpRequest` and `ReadUrl` take an `Egress`: `Egress::public()` refuses
//! every address that is not on the public internet (the machine itself,
//! private networks, a cloud's metadata service), and `Egress::only(..)`
//! every host but the ones named. Names are checked where they are
//! resolved, so one that answers with another address the second time gains
//! nothing, and redirects are checked like the first URL. Proxies set in the
//! environment are not used: behind one, the address could not be checked.
//!
//! Neither keeps a model from putting what it knows into a URL or a query.
//! An agent that holds secrets and reads untrusted text needs
//! `Egress::only(..)`, or approval of each call (`with_confirmation(true)`).
//! What these tools bring back is untrusted text too: a page can try to
//! instruct the model.
#![cfg_attr(
    all(feature = "http-request", feature = "file-read"),
    doc = "```no_run"
)]
#![cfg_attr(
    not(all(feature = "http-request", feature = "file-read")),
    doc = "```ignore"
)]
//! use suada_builtin_tools::{Egress, FileRead, HttpRequest};
//! use suada_tools::Registry;
//!
//! let mut tools = Registry::builder();
//! tools.register(HttpRequest::new(Egress::only(["api.example.com"])?)?)?;
//! tools.register(FileRead::new("./docs")?)?;
//! let tools = tools.build()?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(feature = "_net")]
mod egress;
#[cfg(feature = "file-read")]
mod file_read;
#[cfg(feature = "_http")]
mod http;
#[cfg(feature = "http-request")]
mod http_request;
#[cfg(feature = "read-url")]
mod page;
#[cfg(feature = "read-url")]
mod read_url;
#[cfg(feature = "read-url")]
mod table;
#[cfg(feature = "web-search")]
mod tavily;
#[cfg(feature = "web-search")]
mod web_search;

#[cfg(feature = "_net")]
pub use egress::{Egress, is_public};
#[cfg(feature = "file-read")]
pub use file_read::FileRead;
#[cfg(feature = "http-request")]
pub use http_request::HttpRequest;
#[cfg(feature = "read-url")]
pub use read_url::ReadUrl;
#[cfg(feature = "web-search")]
pub use tavily::Tavily;
#[cfg(feature = "web-search")]
pub use web_search::{
    SearchBackend, SearchHit, SearchQuery, SearchResults, SearchTopic, TimeRange, WebSearch,
};

/// A tool could not be set up.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// An entry of `Egress::only` is not a host name or IP address. It has
    /// no scheme, port or path.
    #[error("builtin-tools: {0:?} is not a host name or IP address")]
    InvalidHost(String),
    /// The HTTP client could not be built: usually the TLS backend.
    #[cfg(feature = "_http")]
    #[error("builtin-tools: building the HTTP client")]
    Client(#[source] reqwest::Error),
    /// The root of `FileRead` could not be opened as a directory.
    #[error("builtin-tools: opening the directory {path:?}")]
    OpenRoot {
        /// The directory.
        path: std::path::PathBuf,
        /// What the system reported.
        source: std::io::Error,
    },
    /// The schema of a tool's arguments could not be derived.
    #[error("builtin-tools: describing a tool's arguments")]
    Schema(#[source] suada_tools::Error),
    /// An API key is empty, or cannot be sent in a header.
    #[error("builtin-tools: the API key is empty or malformed")]
    InvalidApiKey,
}

/// The first `max` characters of `text`, and whether there are more.
#[cfg(any(feature = "read-url", feature = "web-search"))]
fn first_chars(text: &str, max: usize) -> (&str, bool) {
    let end = text.char_indices().nth(max).map(|(at, _)| at);
    match end.and_then(|end| text.get(..end)) {
        Some(start) => (start, true),
        None => (text, false),
    }
}

/// A tool that takes `A`.
#[cfg(any(
    feature = "file-read",
    feature = "http-request",
    feature = "read-url",
    feature = "web-search"
))]
fn descriptor<A: schemars::JsonSchema>(
    name: &str,
    description: &str,
) -> Result<suada_tools::ToolDescriptor, Error> {
    let schema = suada_tools::ToolSchema::for_type::<A>().map_err(Error::Schema)?;
    Ok(suada_tools::ToolDescriptor::new(name, description, schema))
}

/// Decodes a call's arguments. The model only sees the message, so what is
/// wrong with them is in it.
#[cfg(any(
    feature = "file-read",
    feature = "http-request",
    feature = "read-url",
    feature = "web-search"
))]
fn parse_args<T: serde::de::DeserializeOwned>(
    tool: &str,
    args: &serde_json::value::RawValue,
) -> Result<T, suada_tools::ToolError> {
    serde_json::from_str(args.get()).map_err(|err| {
        suada_tools::ToolError::user(format!("tools: {tool}: invalid arguments: {err}"))
    })
}

#[cfg(all(test, feature = "_net", feature = "file-read", feature = "web-search"))]
mod tests {
    #[test]
    fn shared_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Egress>();
        check::<crate::Error>();
        check::<crate::FileRead>();
        check::<crate::WebSearch<crate::Tavily>>();
        check::<std::sync::Arc<dyn crate::SearchBackend>>();
    }
}
