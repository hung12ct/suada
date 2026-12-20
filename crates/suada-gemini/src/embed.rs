//! Text embeddings over `models/{model}:batchEmbedContents`.

use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use suada_core::{BoxFuture, Embedder, LlmError};
use suada_llm::call::{Endpoint, undecodable};
use suada_llm::http;

/// Google's latest embedding model. Its vectors and those of
/// `gemini-embedding-001` live in different spaces: re-embed everything
/// when switching. The Go reference's `text-embedding-004` was shut down
/// in January 2026.
pub const DEFAULT_EMBEDDING_MODEL: &str = "gemini-embedding-2";

/// Inputs sent in one request, within what the API takes in a batch.
const MAX_INPUTS: usize = 100;

/// Turns text into vectors through the Gemini API, one vector per text.
///
/// No task type is sent: `gemini-embedding-2` takes the task as a prefix of
/// the text instead (`task: search result | query: …`), and a fixed one
/// would serve either queries or documents badly.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use suada_core::Embedder;
/// use suada_gemini::{DEFAULT_EMBEDDING_MODEL, Gemini};
///
/// let embedder = Gemini::builder().build_embedder(DEFAULT_EMBEDDING_MODEL)?;
/// let vectors = embedder.embed(&["search the web", "read a file"]).await?;
/// assert_eq!(vectors.len(), 2);
/// # Ok(()) }
/// ```
pub struct GeminiEmbedder {
    endpoint: Endpoint,
    /// `models/{model}`, as each input names it.
    resource: String,
    dimensions: Option<NonZeroU32>,
}

impl GeminiEmbedder {
    pub(crate) fn new(endpoint: Endpoint, model: &str) -> Self {
        Self {
            endpoint,
            resource: format!("models/{model}"),
            dimensions: None,
        }
    }

    /// Asks for shorter vectors (`outputDimensionality`); Google normalizes
    /// those of `gemini-embedding-2`.
    #[must_use]
    pub const fn with_dimensions(mut self, dimensions: NonZeroU32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// The model requests name.
    pub fn model(&self) -> &str {
        self.resource
            .strip_prefix("models/")
            .unwrap_or(&self.resource)
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, LlmError> {
        #[derive(Serialize)]
        struct Body<'a> {
            requests: Vec<Request<'a>>,
        }
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Request<'a> {
            model: &'a str,
            content: Content<'a>,
            #[serde(skip_serializing_if = "Option::is_none")]
            embed_content_config: Option<Config>,
        }
        #[derive(Serialize)]
        struct Content<'a> {
            parts: [Text<'a>; 1],
        }
        #[derive(Serialize)]
        struct Text<'a> {
            text: &'a str,
        }
        #[derive(Serialize, Clone, Copy)]
        #[serde(rename_all = "camelCase")]
        struct Config {
            output_dimensionality: NonZeroU32,
        }
        let config = self.dimensions.map(|d| Config {
            output_dimensionality: d,
        });
        let requests = texts
            .iter()
            .map(|text| Request {
                model: &self.resource,
                content: Content {
                    parts: [Text { text }],
                },
                embed_content_config: config,
            })
            .collect();
        let provider = || self.endpoint.provider.clone();
        let body =
            serde_json::to_vec(&Body { requests }).map_err(|err| LlmError::InvalidRequest {
                provider: provider(),
                detail: format!("serializing the request: {err}"),
            })?;
        let response = self.endpoint.post(body.into()).await?;
        let body = response.bytes().await;
        let body = body.map_err(|err| http::transport(provider(), err))?;
        in_order(&body, texts.len()).map_err(|err| undecodable(provider(), err))
    }
}

impl fmt::Debug for GeminiEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiEmbedder")
            .field("endpoint", &self.endpoint)
            .field("resource", &self.resource)
            .field("dimensions", &self.dimensions)
            .finish()
    }
}

impl Embedder for GeminiEmbedder {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        Box::pin(async move {
            if let Some(at) = texts.iter().position(|t| t.is_empty()) {
                return Err(LlmError::InvalidRequest {
                    provider: self.endpoint.provider.clone(),
                    detail: format!("input {at} is empty, which has no embedding"),
                });
            }
            let mut vectors = Vec::with_capacity(texts.len());
            for batch in texts.chunks(MAX_INPUTS) {
                vectors.append(&mut self.embed_batch(batch).await?);
            }
            Ok(vectors)
        })
    }
}

/// Why a successful response is not one vector per input.
#[derive(Debug, thiserror::Error)]
enum BadVectors {
    #[error("decoding the embeddings")]
    Decode(#[from] serde_json::Error),
    #[error("{got} embeddings for {want} inputs")]
    Count { got: usize, want: usize },
}

/// The vectors of a response, which come in input order.
fn in_order(body: &[u8], want: usize) -> Result<Vec<Vec<f32>>, BadVectors> {
    #[derive(Deserialize)]
    struct Response {
        #[serde(default)]
        embeddings: Vec<Embedding>,
    }
    #[derive(Deserialize)]
    struct Embedding {
        values: Vec<f32>,
    }
    let response: Response = serde_json::from_slice(body)?;
    if response.embeddings.len() != want {
        return Err(BadVectors::Count {
            got: response.embeddings.len(),
            want,
        });
    }
    Ok(response.embeddings.into_iter().map(|e| e.values).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_or_bad_response_is_refused() {
        let ok = in_order(br#"{"embeddings":[{"values":[1.0]},{"values":[2.0]}]}"#, 2).unwrap();
        assert_eq!(ok, [[1.0], [2.0]]);
        assert!(matches!(
            in_order(br#"{"embeddings":[{"values":[1.0]}]}"#, 2),
            Err(BadVectors::Count { got: 1, want: 2 })
        ));
        assert!(matches!(in_order(b"{", 1), Err(BadVectors::Decode(_))));
    }
}
