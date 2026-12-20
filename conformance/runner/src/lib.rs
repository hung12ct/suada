//! Loader for conformance fixtures recorded from the Go reference
//! implementation by `conformance/go-harness`.
//!
//! A fixture is a JSON envelope (`name`, `kind`, `reference`, `payload`).
//! `payload` stays an untyped [`serde_json::Value`] here; each phase's test
//! decodes it into the typed Rust API it is checking.

pub mod mcp_server;

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// One recorded scenario.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    /// Unique scenario name, e.g. `history_roundtrip`.
    pub name: String,
    /// What the payload exercises, e.g. `history.session`.
    pub kind: String,
    /// Go module version that produced it, e.g. `gopheragent@v0.48.0`.
    pub reference: String,
    /// Scenario data and expected results.
    pub payload: serde_json::Value,
}

/// Failure to load fixtures from disk.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FixtureError {
    /// The directory or a file in it could not be read.
    #[error("conformance: reading {path}")]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// A file is not a valid fixture envelope.
    #[error("conformance: decoding {path}")]
    Decode {
        /// Path that failed.
        path: PathBuf,
        /// Underlying JSON error.
        source: serde_json::Error,
    },
}

/// Root of the checked-in fixture tree.
pub fn fixtures_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures")
}

/// Loads every `*.json` fixture in `dir` (non-recursive), sorted by file name
/// so test output is stable.
pub fn load_dir(dir: &Path) -> Result<Vec<Fixture>, FixtureError> {
    let io_err = |path: &Path| {
        let path = path.to_path_buf();
        move |source| FixtureError::Io { path, source }
    };
    let mut paths = fs::read_dir(dir)
        .map_err(io_err(dir))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(io_err(dir))?;
    paths.retain(|p| p.extension().is_some_and(|ext| ext == "json"));
    paths.sort();

    let mut fixtures = Vec::with_capacity(paths.len());
    for path in paths {
        let bytes = fs::read(&path).map_err(io_err(&path))?;
        let fixture = serde_json::from_slice(&bytes)
            .map_err(|source| FixtureError::Decode { path, source })?;
        fixtures.push(fixture);
    }
    Ok(fixtures)
}

/// Keys whose value Go writes as `null` for a nil slice. Rust always writes
/// `[]`; the two mean the same thing to every reader.
const NIL_SLICE_KEYS: &[&str] = &["messages", "tasks", "changes", "units"];

/// Rewrites Go encoding quirks that carry no meaning, so a Go-produced value
/// can be compared structurally with a Rust re-encoding. Applied to both
/// sides. Rules:
/// - `null` under `messages`, `tasks`, `changes` or `units` becomes `[]`.
/// - Numbers compare by value: Go writes the float `0.0` as `0`, Rust as
///   `0.0`, and [`serde_json::Value`] would otherwise tell them apart.
///
/// Object key order is already irrelevant to `Value` equality.
pub fn normalize(value: &mut serde_json::Value) {
    use serde_json::Value;
    match value {
        Value::Object(map) => {
            for (key, v) in map.iter_mut() {
                if v.is_null() && NIL_SLICE_KEYS.contains(&key.as_str()) {
                    *v = Value::Array(Vec::new());
                } else {
                    normalize(v);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(normalize),
        Value::Number(n) => {
            if let Some(f) = n.as_f64().and_then(serde_json::Number::from_f64) {
                *n = f;
            }
        }
        _ => {}
    }
}

/// Decodes `value` as `T` through JSON text (some types, such as events,
/// only deserialize from a JSON reader), re-encodes it, and returns the
/// decoded value with both sides normalized for comparison: `(decoded,
/// want, got)`.
pub fn round_trip<T>(
    value: &serde_json::Value,
) -> Result<(T, serde_json::Value, serde_json::Value), serde_json::Error>
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let decoded: T = serde_json::from_str(&value.to_string())?;
    let mut got = serde_json::to_value(&decoded)?;
    let mut want = value.clone();
    normalize(&mut want);
    normalize(&mut got);
    Ok((decoded, want, got))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// E3 regression: the I/O cause is the source, not part of the message.
    #[test]
    fn io_error_does_not_repeat_its_source() {
        let dir = fixtures_root().join("no-such-dir");
        let err = load_dir(&dir).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("conformance: reading {}", dir.display())
        );
        assert!(std::error::Error::source(&err).is_some());
    }
}
