//! Provider-neutral LLM plumbing for suada.
//!
//! - [`analyze`]: [`Analyzer`], a [`MediaAnalyzer`](suada_core::MediaAnalyzer)
//!   over any provider that takes images.
//! - [`router`]: [`Router`], a provider that picks a member
//!   per request by rules over the conversation.
//! - [`sse`]: an incremental, allocation-light `text/event-stream` decoder.
//! - [`stream`]: small stream adapters.
//! - `fake` (feature `fake`): `ScriptedProvider`, a deterministic provider
//!   for tests.
//! - `call` (feature `http`): one streaming call, from request body to
//!   deltas, for provider crates.
//! - `http` (feature `http`): send-with-retry and HTTP error
//!   classification for provider crates built on `reqwest`.

pub mod analyze;
#[cfg(feature = "http")]
pub mod call;
#[cfg(feature = "fake")]
pub mod fake;
#[cfg(feature = "http")]
pub mod http;
pub mod router;
pub mod sse;
pub mod stream;

pub use analyze::Analyzer;
pub use router::Router;
