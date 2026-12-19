//! Text embeddings over `POST {base}/embeddings`.

use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use suada_core::{BoxFuture, Embedder, LlmError};
use suada_llm::call::{Endpoint, undecodable};
use suada_llm::http;

/// `OpenAI`'s small embedding model: 1536 dimensions, and enough signal to
/// rank tool descriptions or notes.
pub const DEFAULT_EMBEDDING_MODEL: &str = "text-embedding-3-small";

/// Inputs the API accepts in one request.
const MAX_INPUTS: usize = 2048;

/// Text sent in one request, under the API's limit of 300,000 tokens however
/// the text splits: a token is at least one byte.
const MAX_BYTES: usize = 300_000;

/// Turns text into vectors through `OpenAI` or a compatible endpoint.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use suada_core::Embedder;
/// use suada_openai::{DEFAULT_EMBEDDING_MODEL, OpenAi};
///
/// let embedder = OpenAi::builder().build_embedder(DEFAULT_EMBEDDING_MODEL)?;
/// let vectors = embedder.embed(&["search the web", "read a file"]).await?;
/// assert_eq!(vectors.len(), 2);
/// # Ok(()) }
/// ```
pub struct OpenAiEmbedder {
    endpoint: Endpoint,
    model: String,
    dimensions: Option<NonZeroU32>,
}

impl OpenAiEmbedder {
    pub(crate) const fn new(endpoint: Endpoint, model: String) -> Self {
        Self {
            endpoint,
            model,
            dimensions: None,
        }
    }

    /// Asks for shorter vectors, which the `text-embedding-3` models
    /// support.
    #[must_use]
    pub const fn with_dimensions(mut self, dimensions: NonZeroU32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// The model requests name.
    pub fn model(&self) -> &str {
        &self.model
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, LlmError> {
        #[derive(Serialize)]
        struct Body<'a> {
            model: &'a str,
            input: &'a [&'a str],
            encoding_format: &'static str,
            #[serde(skip_serializing_if = "Option::is_none")]
            dimensions: Option<NonZeroU32>,
        }
        let provider = || self.endpoint.provider.clone();
        let body = serde_json::to_vec(&Body {
            model: &self.model,
            input: texts,
            encoding_format: "float",
            dimensions: self.dimensions,
        })
        .map_err(|err| LlmError::InvalidRequest {
            provider: provider(),
            detail: format!("serializing the request: {err}"),
        })?;
        let response = self.endpoint.post(body.into()).await?;
        let body = response.bytes().await;
        let body = body.map_err(|err| http::transport(provider(), err))?;
        // A full batch is megabytes of numbers: too long to parse between
        // two awaits.
        let want = texts.len();
        let parsed = tokio::task::spawn_blocking(move || in_order(&body, want)).await;
        match parsed {
            Ok(vectors) => vectors.map_err(|err| undecodable(provider(), err)),
            Err(failed) => Err(undecodable(provider(), failed)),
        }
    }
}

impl fmt::Debug for OpenAiEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiEmbedder")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("dimensions", &self.dimensions)
            .finish()
    }
}

impl Embedder for OpenAiEmbedder {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        Box::pin(async move {
            if let Some(at) = texts.iter().position(|t| t.is_empty()) {
                return Err(LlmError::InvalidRequest {
                    provider: self.endpoint.provider.clone(),
                    detail: format!("input {at} is empty, which has no embedding"),
                });
            }
            let mut vectors = Vec::with_capacity(texts.len());
            let mut rest = texts;
            while !rest.is_empty() {
                let (batch, later) = rest.split_at(batch_len(rest));
                vectors.append(&mut self.embed_batch(batch).await?);
                rest = later;
            }
            Ok(vectors)
        })
    }
}

/// How many of `texts` go in the next request: at least one, however long.
fn batch_len(texts: &[&str]) -> usize {
    let mut bytes = 0;
    let fits = texts.iter().take(MAX_INPUTS).take_while(|text| {
        bytes += text.len();
        bytes <= MAX_BYTES
    });
    fits.count().max(1)
}

/// Why a successful response is not one vector per input.
#[derive(Debug, thiserror::Error)]
enum BadVectors {
    #[error("decoding the embeddings")]
    Json(#[from] serde_json::Error),
    #[error("{got} embeddings for {want} inputs")]
    Count { got: usize, want: usize },
    #[error("no embedding for input {0}")]
    Missing(usize),
}

/// The `want` vectors of a response, in input order: the API numbers them
/// rather than promising one.
fn in_order(body: &[u8], want: usize) -> Result<Vec<Vec<f32>>, BadVectors> {
    #[derive(Deserialize)]
    struct Reply {
        data: Vec<Embedding>,
    }
    #[derive(Deserialize)]
    struct Embedding {
        index: usize,
        embedding: Vec<f32>,
    }
    let Reply { mut data } = serde_json::from_slice(body)?;
    if data.len() != want {
        let got = data.len();
        return Err(BadVectors::Count { got, want });
    }
    data.sort_unstable_by_key(|e| e.index);
    // As many as inputs, so any gap or repeat shows as a wrong number.
    if let Some(at) = data.iter().enumerate().position(|(i, e)| e.index != i) {
        return Err(BadVectors::Missing(at));
    }
    Ok(data.into_iter().map(|e| e.embedding).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_stay_under_both_limits() {
        assert_eq!(batch_len(&vec!["a"; 3000]), 2048);
        let long = "x".repeat(100_000);
        assert_eq!(batch_len(&[long.as_str(); 5]), 3);
        let huge = "x".repeat(400_000);
        assert_eq!(batch_len(&[huge.as_str(), "a"]), 1, "the API's to refuse");
    }

    #[test]
    fn vectors_come_back_in_input_order() {
        let body = br#"{"data":[{"index":1,"embedding":[2.0]},{"index":0,"embedding":[1.0]}]}"#;
        assert_eq!(in_order(body, 2).unwrap(), [[1.0], [2.0]]);
        assert!(matches!(
            in_order(body, 3),
            Err(BadVectors::Count { got: 2, want: 3 })
        ));
        let twice = br#"{"data":[{"index":1,"embedding":[]},{"index":1,"embedding":[]}]}"#;
        assert!(matches!(in_order(twice, 2), Err(BadVectors::Missing(0))));
        assert!(matches!(in_order(b"{}", 0), Err(BadVectors::Json(_))));
    }
}
