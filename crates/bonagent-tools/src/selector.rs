//! [`Selector`]: pick the tools relevant to a query by embedding similarity.

use std::fmt::{self, Write as _};
use std::num::NonZeroUsize;
use std::sync::Arc;

use bonagent_core::Embedder;

use crate::error::Error;
use crate::registry::Registry;
use crate::tool::ToolDescriptor;

/// Narrows a large registry to the top-K tools for a query, by cosine
/// similarity between the query's embedding and each tool's.
///
/// Tool embeddings are computed once when the selector is built, so a
/// selection costs one embedding call plus a linear scan. Pinned tools are
/// always included and do not count toward K. The selection keeps
/// registry (name) order, so the same query always yields the same
/// request.
///
/// The selector is immutable like the [`Registry`] it covers; after
/// changing the tool set, [`refresh`](Self::refresh) builds a new one.
///
/// ```
/// use std::num::NonZeroUsize;
/// use std::sync::Arc;
///
/// use bonagent_core::{BoxFuture, Embedder, LlmError};
/// use bonagent_tools::{Registry, Selector};
///
/// /// Toy embedder: one dimension per keyword.
/// struct Keywords;
///
/// impl Embedder for Keywords {
///     fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
///         let hit = |t: &str, w: &str| if t.contains(w) { 1.0 } else { 0.0 };
///         let out = texts.iter().map(|t| vec![hit(t, "weather"), hit(t, "file")]).collect();
///         Box::pin(std::future::ready(Ok(out)))
///     }
/// }
///
/// # fn tools() -> Result<Registry, bonagent_tools::Error> {
/// #     use bonagent_tools::{FnTool, ToolCx, ToolError, ToolOutput};
/// #     #[derive(serde::Deserialize, schemars::JsonSchema)]
/// #     struct Empty {}
/// #     let mut b = Registry::builder();
/// #     for (name, desc) in [("get_weather", "weather forecast"), ("read_file", "read a file")] {
/// #         b.register(FnTool::new(name, desc, |_: Empty, _: ToolCx| async {
/// #             Ok::<_, ToolError>(ToolOutput::default())
/// #         })?)?;
/// #     }
/// #     b.build()
/// # }
/// # futures_executor::block_on(async {
/// let selector = Selector::builder(tools()?, Arc::new(Keywords))
///     .top_k(NonZeroUsize::MIN)
///     .build()
///     .await?;
/// let picked = selector.select("will it rain? weather please").await?;
/// assert!(picked.get("get_weather").is_some());
/// assert_eq!(picked.len(), 1);
/// # Ok::<(), bonagent_tools::Error>(())
/// # })?;
/// # Ok::<(), bonagent_tools::Error>(())
/// ```
pub struct Selector {
    registry: Registry,
    embedder: Arc<dyn Embedder>,
    top_k: Option<NonZeroUsize>,
    pinned: Vec<String>,
    /// One per registry tool, in registry order.
    vectors: Vec<Embedded>,
}

/// A tool embedding with its norm, so scoring does not recompute it.
struct Embedded {
    vector: Vec<f32>,
    norm: f64,
}

impl Selector {
    /// Starts configuring a selector over `registry`.
    pub fn builder(registry: Registry, embedder: Arc<dyn Embedder>) -> SelectorBuilder {
        SelectorBuilder {
            registry,
            embedder,
            top_k: None,
            pinned: Vec::new(),
        }
    }

    /// The registry this selector covers.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// The tools to offer for `query`.
    ///
    /// Returns the whole registry when no top-K is set, K covers every
    /// tool, or the query is blank.
    ///
    /// # Errors
    ///
    /// The embedder failed or returned no usable query vector.
    pub async fn select(&self, query: &str) -> Result<Registry, Error> {
        let query = query.trim();
        let k = match self.top_k {
            Some(k) if !query.is_empty() && k.get() < self.vectors.len() => k.get(),
            _ => return Ok(self.registry.clone()),
        };
        let q = self.embed_query(query).await?;
        let q_norm = norm(&q);
        let mut scored: Vec<(f64, &str)> = self
            .vectors
            .iter()
            .zip(self.registry.specs())
            .map(|(e, spec)| (cosine(&q, q_norm, e), spec.name.as_str()))
            .collect();
        // Highest score first, ties by name: a strict total order, so the
        // chosen set is the same whichever K elements the partition visits.
        let rank = |a: &(f64, &str), b: &(f64, &str)| b.0.total_cmp(&a.0).then(a.1.cmp(b.1));
        scored.select_nth_unstable_by(k - 1, rank);
        let top = scored.get(..k).unwrap_or_default();
        Ok(self.registry.filter(|name| {
            top.iter().any(|(_, n)| *n == name) || self.pinned.iter().any(|p| p == name)
        }))
    }

    /// A selector over `registry` with this one's settings, re-embedding
    /// every tool.
    ///
    /// # Errors
    ///
    /// As [`SelectorBuilder::build`].
    pub async fn refresh(&self, registry: Registry) -> Result<Self, Error> {
        SelectorBuilder {
            registry,
            embedder: Arc::clone(&self.embedder),
            top_k: self.top_k,
            pinned: self.pinned.clone(),
        }
        .build()
        .await
    }

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, Error> {
        let mut vectors = self.embedder.embed(&[query]).await.map_err(Error::Embed)?;
        if vectors.len() != 1 {
            return Err(Error::EmbedCount {
                got: vectors.len(),
                want: 1,
            });
        }
        match vectors.pop() {
            Some(v) if !v.is_empty() => Ok(v),
            _ => Err(Error::EmptyEmbedding),
        }
    }
}

impl fmt::Debug for Selector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Selector")
            .field("registry", &self.registry)
            .field("top_k", &self.top_k)
            .field("pinned", &self.pinned)
            .finish_non_exhaustive()
    }
}

/// Configures a [`Selector`].
pub struct SelectorBuilder {
    registry: Registry,
    embedder: Arc<dyn Embedder>,
    top_k: Option<NonZeroUsize>,
    pinned: Vec<String>,
}

impl SelectorBuilder {
    /// Return at most `k` ranked tools (plus pinned ones). Unset, every
    /// tool is returned.
    #[must_use]
    pub const fn top_k(mut self, k: NonZeroUsize) -> Self {
        self.top_k = Some(k);
        self
    }

    /// Tools always included, whatever their score. Names not in the
    /// registry are ignored.
    #[must_use]
    pub fn pinned<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.pinned.extend(names.into_iter().map(Into::into));
        self
    }

    /// Embeds every tool and returns the selector.
    ///
    /// # Errors
    ///
    /// [`Error::Embed`] when the embedder fails, [`Error::EmbedCount`] when
    /// it returns the wrong number of vectors.
    pub async fn build(self) -> Result<Selector, Error> {
        let texts: Vec<String> = self
            .registry
            .iter()
            .map(|t| embed_text(t.descriptor()))
            .collect();
        let vectors = if texts.is_empty() {
            Vec::new()
        } else {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let raw = self.embedder.embed(&refs).await.map_err(Error::Embed)?;
            if raw.len() != texts.len() {
                return Err(Error::EmbedCount {
                    got: raw.len(),
                    want: texts.len(),
                });
            }
            raw.into_iter()
                .map(|vector| Embedded {
                    norm: norm(&vector),
                    vector,
                })
                .collect()
        };
        Ok(Selector {
            registry: self.registry,
            embedder: self.embedder,
            top_k: self.top_k,
            pinned: self.pinned,
            vectors,
        })
    }
}

impl fmt::Debug for SelectorBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SelectorBuilder")
            .field("registry", &self.registry)
            .field("top_k", &self.top_k)
            .field("pinned", &self.pinned)
            .finish_non_exhaustive()
    }
}

/// The text a tool is embedded as: name, description and parameter names,
/// which all carry signal. Matches the Go reference byte for byte.
fn embed_text(d: &ToolDescriptor) -> String {
    let mut text = format!("{}: {}", d.name, d.description);
    let view = d.parameters.view();
    let mut names = view.properties.keys();
    if let Some(first) = names.next() {
        // Writing to a String cannot fail.
        let _ = write!(text, " | params: {first}");
        for name in names {
            let _ = write!(text, ", {name}");
        }
    }
    text
}

/// Euclidean norm, accumulated in `f64`.
fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt()
}

/// Cosine similarity; 0 for mismatched lengths or a zero vector.
fn cosine(q: &[f32], q_norm: f64, t: &Embedded) -> f64 {
    if q.len() != t.vector.len() || q_norm == 0.0 || t.norm == 0.0 {
        return 0.0;
    }
    let dot: f64 = q
        .iter()
        .zip(&t.vector)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    dot / (q_norm * t.norm)
}
