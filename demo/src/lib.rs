//! A web cockpit for a suada agent: a chat whose events stream over SSE,
//! approvals and plans answered from the browser, and the session's tasks,
//! notes and traces beside it.
//!
//! It runs offline on a scripted model, or on a real one named in the
//! environment; see `demo/README.md`.

pub mod agent;
pub mod model;
mod prompts;
pub mod server;
mod tools;
pub mod traces;

/// Why the demo could not start. Boxed, unlike a library's: `main` prints
/// it and nobody matches on it.
pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// The environment variable `name`; set but empty, as env files leave
/// them, is not set.
fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}
