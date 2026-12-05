//! Phase 2 gate: schema derivation, selection, argument validation and
//! registry rules match the Go reference.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used, clippy::panic)]

use std::num::NonZeroUsize;
use std::sync::Arc;

use bonagent_conformance::{Fixture, fixtures_root, load_dir};
use bonagent_core::{BoxFuture, Embedder, LlmError};
use bonagent_tools::fake::FakeTool;
use bonagent_tools::middleware::{SchemaValidation, chain};
use bonagent_tools::{Error, Registry, Selector, Tool, ToolCx, ToolSchema};
use schemars::JsonSchema;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

fn fixture(kind: &str) -> Fixture {
    load_dir(&fixtures_root().join("tools"))
        .unwrap()
        .into_iter()
        .find(|f| f.kind == kind)
        .unwrap_or_else(|| panic!("no {kind} fixture; run the Go harness"))
}

// --- schema_for -----------------------------------------------------------

#[expect(dead_code, reason = "only the derived schema is compared")]
#[derive(JsonSchema)]
struct SearchArgs {
    /// The search query
    query: String,
    /// Search category
    topic: Option<Topic>,
    /// Limit to the last N days
    days: Option<i64>,
    tags: Option<Vec<String>>,
    /// Match the phrase exactly
    exact: Option<bool>,
}

#[expect(dead_code, reason = "only the derived schema is compared")]
#[derive(JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Topic {
    General,
    News,
}

#[expect(dead_code, reason = "only the derived schema is compared")]
#[derive(JsonSchema)]
struct Geo {
    lat: f64,
    lng: f64,
}

#[expect(dead_code, reason = "only the derived schema is compared")]
#[derive(JsonSchema)]
struct PlaceArgs {
    name: String,
    /// Map center
    center: Geo,
    stops: Option<Vec<Geo>>,
    limit: Option<u8>,
}

/// Keeps the keywords both implementations emit; Rust adds bounds such as
/// `minimum` for unsigned integers, which Go has no way to express.
fn project(v: &Value) -> Value {
    const KEEP: &[&str] = &[
        "type",
        "properties",
        "required",
        "items",
        "description",
        "enum",
    ];
    match v {
        Value::Object(obj) => Value::Object(
            obj.iter()
                .filter(|(k, _)| KEEP.contains(&k.as_str()))
                .map(|(k, v)| {
                    let v = if k == "properties" {
                        Value::Object(obj_map(v, project))
                    } else {
                        project(v)
                    };
                    (k.clone(), v)
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

fn obj_map(v: &Value, f: fn(&Value) -> Value) -> Map<String, Value> {
    v.as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), f(v)))
        .collect()
}

#[test]
fn derived_schemas_match_go_schema_for() {
    let f = fixture("tools.schema_for");
    let cases = [
        ("search", ToolSchema::for_type::<SearchArgs>().unwrap()),
        ("place", ToolSchema::for_type::<PlaceArgs>().unwrap()),
    ];
    for (name, schema) in cases {
        assert_eq!(project(&schema.to_value()), f.payload[name], "{name}");
    }
}

// --- selector -------------------------------------------------------------

/// The Go harness's embedder: 26 lowercase letter counts.
struct Letters;

impl Embedder for Letters {
    fn embed<'a>(&'a self, texts: &'a [&'a str]) -> BoxFuture<'a, Result<Vec<Vec<f32>>, LlmError>> {
        let out = texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0_f32; 26];
                for b in t.to_lowercase().bytes().filter(u8::is_ascii_lowercase) {
                    v[usize::from(b - b'a')] += 1.0;
                }
                v
            })
            .collect();
        Box::pin(std::future::ready(Ok(out)))
    }
}

fn names(r: &Registry) -> Vec<String> {
    r.iter().map(|t| t.descriptor().name.clone()).collect()
}

#[tokio::test]
async fn selector_matches_go() {
    let f = fixture("tools.selector");
    let mut b = Registry::builder();
    for t in f.payload["tools"].as_array().unwrap() {
        let schema = ToolSchema::from_value(&t["schema"]).unwrap();
        let desc = t["description"].as_str().unwrap().to_owned();
        b.register(
            FakeTool::new(t["name"].as_str().unwrap()).with_descriptor(|mut d| {
                d.description = desc;
                d.parameters = schema;
                d
            }),
        )
        .unwrap();
    }
    let registry = b.build().unwrap();
    for c in f.payload["cases"].as_array().unwrap() {
        let mut sb = Selector::builder(registry.clone(), Arc::new(Letters));
        if let Some(k) = NonZeroUsize::new(usize::try_from(c["top_k"].as_u64().unwrap()).unwrap()) {
            sb = sb.top_k(k);
        }
        if let Some(pinned) = c["pinned"].as_array() {
            sb = sb.pinned(pinned.iter().map(|p| p.as_str().unwrap()));
        }
        let picked = sb
            .build()
            .await
            .unwrap()
            .select(c["query"].as_str().unwrap())
            .await
            .unwrap();
        let want: Vec<String> = serde_json::from_value(c["want"].clone()).unwrap();
        assert_eq!(names(&picked), want, "query {}", c["query"]);
    }
}

// --- schema validation ----------------------------------------------------

/// Go appends `got <Go type>` (`float64`, `map[string]interface {}`); Rust
/// names the JSON type. Compare up to there.
fn comparable(msg: &str) -> &str {
    msg.split(", got ").next().unwrap_or(msg)
}

#[tokio::test]
async fn schema_validation_matches_go() {
    let f = fixture("tools.schema_validation");
    let schema = ToolSchema::from_value(&f.payload["schema"]).unwrap();
    let fake: Arc<dyn Tool> = Arc::new(FakeTool::new("v").with_result("ok").with_descriptor(
        |mut d| {
            d.parameters = schema;
            d
        },
    ));
    let tool = chain(fake, &[&SchemaValidation]);
    for c in f.payload["cases"].as_array().unwrap() {
        let args = c["args"].as_str().unwrap();
        let go_ok = c["ok"].as_bool().unwrap();
        let go_err = c["error"].as_str().unwrap_or_default();
        // The loop parses arguments before any tool sees them; malformed
        // JSON never reaches the middleware.
        let Ok(raw) = RawValue::from_string(args.to_owned()) else {
            assert!(go_err.contains("malformed JSON"), "{args}");
            continue;
        };
        match tool.call(&raw, &ToolCx::default()).await {
            Ok(_) => assert!(go_ok, "{args}: Go rejected with {go_err}"),
            Err(e) => assert_eq!(comparable(e.message()), comparable(go_err), "{args}"),
        }
    }
}

// --- registry -------------------------------------------------------------

#[test]
fn registry_rules_match_go() {
    let f = fixture("tools.registry");
    let mut b = Registry::builder();
    for step in f.payload["steps"].as_array().unwrap() {
        let name = step["register"].as_str().unwrap();
        let result = b.register(FakeTool::new(name)).map(|_| ());
        let dup = step["duplicate"].as_bool().unwrap_or(false);
        let empty = step["empty"].as_bool().unwrap_or(false);
        match result {
            Ok(()) => assert!(!dup && !empty, "{name:?} should have failed"),
            Err(Error::DuplicateTool(n)) => assert!(dup && n == name),
            Err(Error::EmptyName) => assert!(empty),
            Err(e) => panic!("{name:?}: unexpected {e}"),
        }
    }
    let want: Vec<String> = serde_json::from_value(f.payload["all"].clone()).unwrap();
    assert_eq!(names(&b.build().unwrap()), want);
}
