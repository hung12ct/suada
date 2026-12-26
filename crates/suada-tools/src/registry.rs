//! [`Registry`]: an immutable, cheaply cloned set of tools.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt;
use std::sync::Arc;

use suada_core::ToolSpec;

use crate::error::Error;
use crate::middleware::Middleware;
use crate::tool::Tool;

/// An immutable snapshot of tools, sorted by name.
///
/// Reads take no lock: clone the `Registry` (one `Arc` increment) and use
/// it. To change the set, build a new one with
/// [`to_builder`](Self::to_builder). The provider-facing [`ToolSpec`]s are
/// computed once at build time, so every request reuses them.
///
/// ```
/// use suada_tools::{FnTool, Registry, ToolCx, ToolOutput, ToolError};
///
/// #[derive(serde::Deserialize, schemars::JsonSchema)]
/// struct Ping {}
///
/// let mut builder = Registry::builder();
/// builder.register(FnTool::new("ping", "Health check", |_: Ping, _: ToolCx| async {
///     Ok::<_, ToolError>(ToolOutput::text("pong"))
/// })?)?;
/// let registry = builder.build()?;
/// assert!(registry.get("ping").is_some());
/// assert_eq!(registry.specs()[0].name, "ping");
/// # Ok::<(), suada_tools::Error>(())
/// ```
#[derive(Clone, Default)]
pub struct Registry {
    inner: Arc<Inner>,
}

/// Parallel arrays, both sorted by tool name.
#[derive(Default)]
struct Inner {
    tools: Box<[Arc<dyn Tool>]>,
    specs: Box<[ToolSpec]>,
}

impl Registry {
    /// An empty builder.
    pub fn builder() -> RegistryBuilder {
        RegistryBuilder::default()
    }

    /// A builder holding this registry's tools, to derive a new registry.
    pub fn to_builder(&self) -> RegistryBuilder {
        let tools = self
            .inner
            .tools
            .iter()
            .map(|t| (t.descriptor().name.clone(), Arc::clone(t)))
            .collect();
        RegistryBuilder { tools }
    }

    /// The tool called `name`. A binary search over the precomputed specs:
    /// no allocation, no dynamic call per probe.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        let i = self
            .inner
            .specs
            .binary_search_by(|s| s.name.as_str().cmp(name))
            .ok()?;
        self.inner.tools.get(i)
    }

    /// Number of tools.
    pub fn len(&self) -> usize {
        self.inner.tools.len()
    }

    /// Whether there are no tools.
    pub fn is_empty(&self) -> bool {
        self.inner.tools.is_empty()
    }

    /// Every tool, in name order.
    pub fn iter(&self) -> std::slice::Iter<'_, Arc<dyn Tool>> {
        self.inner.tools.iter()
    }

    /// Provider-facing specs, in name order, parallel to [`iter`](Self::iter).
    pub fn specs(&self) -> &[ToolSpec] {
        &self.inner.specs
    }

    /// A registry holding only the tools whose name satisfies `keep`.
    pub(crate) fn filter(&self, mut keep: impl FnMut(&str) -> bool) -> Self {
        let (tools, specs): (Vec<_>, Vec<_>) = self
            .inner
            .tools
            .iter()
            .zip(self.inner.specs.iter())
            .filter(|(_, s)| keep(&s.name))
            .map(|(t, s)| (Arc::clone(t), s.clone()))
            .unzip();
        Self::from_sorted(tools, specs)
    }

    /// These tools, each wrapped with `middleware`: as
    /// [`RegistryBuilder::layer`], for a registry already built. Every tool
    /// keeps its name and definition, whatever the wrapper's descriptor
    /// says.
    #[must_use]
    pub fn layered(&self, middleware: &dyn Middleware) -> Self {
        let wrap = |tool: &Arc<dyn Tool>| middleware.wrap(Arc::clone(tool));
        Self {
            inner: Arc::new(Inner {
                tools: self.inner.tools.iter().map(wrap).collect(),
                specs: self.inner.specs.clone(),
            }),
        }
    }

    fn from_sorted(tools: Vec<Arc<dyn Tool>>, specs: Vec<ToolSpec>) -> Self {
        Self {
            inner: Arc::new(Inner {
                tools: tools.into_boxed_slice(),
                specs: specs.into_boxed_slice(),
            }),
        }
    }
}

impl<'a> IntoIterator for &'a Registry {
    type Item = &'a Arc<dyn Tool>;
    type IntoIter = std::slice::Iter<'a, Arc<dyn Tool>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.inner.specs.iter().map(|s| &s.name))
            .finish()
    }
}

/// Collects tools into a [`Registry`].
#[derive(Default)]
pub struct RegistryBuilder {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl RegistryBuilder {
    /// Adds a tool.
    ///
    /// # Errors
    ///
    /// [`Error::EmptyName`], or [`Error::DuplicateTool`] when the name is
    /// taken. The first registration wins; the builder is unchanged.
    pub fn register(&mut self, tool: impl Tool + 'static) -> Result<&mut Self, Error> {
        self.register_arc(Arc::new(tool))
    }

    /// Adds a shared tool. Errors as [`register`](Self::register).
    pub fn register_arc(&mut self, tool: Arc<dyn Tool>) -> Result<&mut Self, Error> {
        let name = &tool.descriptor().name;
        if name.is_empty() {
            return Err(Error::EmptyName);
        }
        match self.tools.entry(name.clone()) {
            Entry::Occupied(e) => Err(Error::DuplicateTool(e.key().clone())),
            Entry::Vacant(e) => {
                e.insert(tool);
                Ok(self)
            }
        }
    }

    /// Takes the tool called `name` out, returning it.
    pub fn remove(&mut self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.remove(name)
    }

    /// Keeps only the tools `keep` accepts: a read-only subset for a
    /// sub-agent, say, from `registry.to_builder()`.
    pub fn retain(&mut self, mut keep: impl FnMut(&dyn Tool) -> bool) -> &mut Self {
        self.tools.retain(|_, tool| keep(tool.as_ref()));
        self
    }

    /// Wraps every tool added so far with `middleware`; tools added later
    /// are not wrapped. The middleware must keep each tool's name.
    ///
    /// Each call wraps around the layers before it, so the last `layer`
    /// call is outermost and runs first: the reverse of
    /// [`chain`](crate::middleware::chain)'s order. See the
    /// [`middleware`](crate::middleware) module for a usual stack.
    pub fn layer(&mut self, middleware: &dyn Middleware) -> &mut Self {
        for tool in self.tools.values_mut() {
            *tool = middleware.wrap(Arc::clone(tool));
        }
        self
    }

    /// Freezes the set.
    ///
    /// # Errors
    ///
    /// [`Error::DuplicateTool`] or [`Error::EmptyName`] if a middleware
    /// renamed a tool into a clash.
    pub fn build(self) -> Result<Registry, Error> {
        let mut entries: Vec<(ToolSpec, Arc<dyn Tool>)> = self
            .tools
            .into_values()
            .map(|t| (t.descriptor().to_spec(), t))
            .collect();
        entries.sort_unstable_by(|a, b| a.0.name.cmp(&b.0.name));
        for pair in entries.windows(2) {
            if let [(a, _), (b, _)] = pair
                && a.name == b.name
            {
                return Err(Error::DuplicateTool(a.name.clone()));
            }
        }
        if entries.first().is_some_and(|(s, _)| s.name.is_empty()) {
            return Err(Error::EmptyName);
        }
        let (specs, tools) = entries.into_iter().unzip();
        Ok(Registry::from_sorted(tools, specs))
    }
}

impl fmt::Debug for RegistryBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.tools.keys()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FnTool, ToolCx, ToolError, ToolOutput};

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct NoArgs {}

    fn tool(name: &str) -> impl Tool + 'static {
        FnTool::new(name, "test", |_: NoArgs, _: ToolCx| async {
            Ok::<_, ToolError>(ToolOutput::text(""))
        })
        .unwrap()
    }

    #[test]
    fn a_builder_can_drop_tools_by_name_or_predicate() {
        let mut b = Registry::builder();
        for name in ["read", "write", "search"] {
            b.register(tool(name)).unwrap();
        }
        assert!(b.remove("write").is_some());
        assert!(b.remove("write").is_none());
        b.retain(|t| t.descriptor().name != "search");
        let names: Vec<_> = b
            .build()
            .unwrap()
            .specs()
            .iter()
            .map(|s| s.name.clone())
            .collect();
        assert_eq!(names, ["read"]);
    }
}
