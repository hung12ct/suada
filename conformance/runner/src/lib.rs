//! Loader for conformance fixtures recorded from the Go reference
//! implementation by `conformance/go-harness`.
//!
//! A fixture is a JSON envelope (`name`, `kind`, `reference`, `payload`).
//! `payload` stays an untyped [`serde_json::Value`] here; each phase's test
//! decodes it into the typed Rust API it is checking.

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
pub enum FixtureError {
    /// The directory or a file in it could not be read.
    #[error("conformance: reading {path}: {source}")]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// A file is not a valid fixture envelope.
    #[error("conformance: decoding {path}: {source}")]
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
