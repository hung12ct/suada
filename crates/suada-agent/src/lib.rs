//! The suada agent loop.
//!
//! An [`Agent`] answers a user message by alternating model calls and tool
//! calls (`ReAct`) until the model gives a final answer or the iteration
//! cap is reached. It saves the session after every step.
//!
//! - [`Agent::run`] streams every [`Event`](suada_core::event::Event) as
//!   a [`RunStream`]; dropping the stream cancels the run.
//! - [`Agent::answer`] runs to completion and returns the answer text.

mod agent;
mod error;
mod sink;
mod text;
mod turn;

pub use agent::{Agent, AgentBuilder};
pub use error::AgentError;
pub use sink::RunStream;

#[cfg(test)]
mod tests {
    #[test]
    fn public_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        fn check_send<T: Send>() {}
        check::<crate::Agent>();
        check::<crate::AgentError>();
        check_send::<crate::RunStream>();
    }
}
