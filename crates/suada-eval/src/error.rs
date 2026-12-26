//! [`Error`]: a suite could not be built or run, or did not pass.

use crate::report::SuiteReport;

/// Why a suite could not be built or run, or did not pass. A task that
/// fails is not an error of [`Runner::run`](crate::Runner::run); it is in
/// the report.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The suite breaks a rule; every problem is listed.
    #[error("eval: invalid suite: {}", .0.join("; "))]
    InvalidSuite(Vec<String>),
    /// A pattern is not a regular expression.
    #[error("eval: invalid regular expression {pattern:?}")]
    Pattern {
        /// The pattern.
        pattern: String,
        /// Why it was refused.
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The text is not a suite in YAML.
    #[cfg(feature = "yaml")]
    #[error("eval: reading the suite")]
    Yaml(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// A line of saved transcripts does not decode.
    #[error("eval: line {line} is not a transcript")]
    Transcript {
        /// The line, from 1.
        line: usize,
        /// Why.
        source: serde_json::Error,
    },
    /// Saved transcripts could not be read.
    #[error("eval: reading transcripts")]
    Read(#[source] std::io::Error),
    /// The suite did not pass; see [`SuiteReport::check`].
    #[error("eval: suite did not pass\n{}", .0.failures())]
    NotPassed(Box<SuiteReport>),
}
