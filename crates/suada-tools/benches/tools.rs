//! Per-turn cost of the tool layer: name lookup on every tool call, schema
//! validation in front of every call, a hit of the result cache, and schema
//! derivation at startup.
//! Run with `cargo bench -p suada-tools`.

// Benches are not library code: a panic here is a failed run, nothing more.
#![expect(clippy::unwrap_used)]

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use divan::{AllocProfiler, Bencher, black_box};
use serde_json::value::RawValue;
use suada_tools::middleware::{SchemaValidation, chain};
use suada_tools::{FnTool, Registry, Tool, ToolCache, ToolCx, ToolError, ToolOutput, ToolSchema};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// Arguments of a realistic search tool.
#[expect(dead_code)] // only deserialized
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Search {
    /// The search query.
    query: String,
    /// Limit to the last N days.
    days: Option<u32>,
    /// Tags to filter by.
    tags: Option<Vec<String>>,
    /// Match the phrase exactly.
    exact: Option<bool>,
}

fn search_tool(name: String) -> impl Tool {
    FnTool::new(name, "Search the web", |_: Search, _: ToolCx| async {
        Ok::<_, ToolError>(ToolOutput::text("ok"))
    })
    .unwrap()
}

/// A 50-tool registry, about what a large MCP-backed agent offers.
fn registry() -> Registry {
    let mut b = Registry::builder();
    for i in 0..50 {
        b.register(search_tool(format!("tool_{i:02}"))).unwrap();
    }
    b.build().unwrap()
}

#[divan::bench]
fn registry_get(bencher: Bencher<'_, '_>) {
    let r = registry();
    bencher.bench_local(|| r.get(black_box("tool_37")).is_some());
}

#[divan::bench]
fn schema_for_type() -> ToolSchema {
    ToolSchema::for_type::<Search>().unwrap()
}

const ARGS: &str =
    r#"{"query":"rust async runtimes","days":30,"tags":["lang","perf"],"exact":false}"#;

#[divan::bench(args = [false, true])]
fn call_with_validation(bencher: Bencher<'_, '_>, validated: bool) {
    let tool: Arc<dyn Tool> = Arc::new(search_tool("search".to_owned()));
    let tool = if validated {
        chain(tool, &[&SchemaValidation])
    } else {
        tool
    };
    let args = RawValue::from_string(ARGS.to_owned()).unwrap();
    let cx = ToolCx::default();
    bencher.bench_local(|| futures_executor::block_on(tool.call(black_box(&args), &cx)).unwrap());
}

/// A lookup that hits, by equal arguments or by a similar phrase among 32.
#[divan::bench(args = [false, true])]
fn cached_call(bencher: Bencher<'_, '_>, similar: bool) {
    let mut cache = ToolCache::new(NonZeroUsize::new(256).unwrap(), Duration::from_secs(600));
    if similar {
        cache = cache.with_similar("search", "query");
    }
    let tool = FnTool::new("search", "Search the web", |_: Search, _: ToolCx| async {
        Ok::<_, ToolError>(ToolOutput::text("ok"))
    })
    .unwrap()
    .with_cacheable(true);
    let tool = chain(Arc::new(tool), &[&cache]);
    let cx = ToolCx::default();
    // Phrases that share few letter sequences.
    let phrase = |i: u32| -> String {
        (0..20)
            .filter_map(|k| char::from_digit(10 + (i * 7 + k * k * (i + 3)) % 26, 36))
            .collect()
    };
    let args =
        |phrase: &str| RawValue::from_string(ARGS.replace("rust async runtimes", phrase)).unwrap();
    for i in 0..32 {
        futures_executor::block_on(tool.call(&args(&phrase(i)), &cx)).unwrap();
    }
    // Not the very phrase, so that it is searched for.
    let args = args(&(phrase(31) + if similar { "s" } else { "" }));
    bencher.bench_local(|| futures_executor::block_on(tool.call(black_box(&args), &cx)).unwrap());
}
