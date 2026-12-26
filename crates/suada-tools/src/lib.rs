//! Tools for suada agents.
//!
//! - [`Tool`]: the object-safe trait the loop calls; [`FnTool`] builds one
//!   from a typed async function, deriving its [`ToolSchema`].
//! - [`Registry`]: an immutable, name-sorted snapshot, cheap to clone and
//!   lock-free to read, with provider specs precomputed.
//! - [`middleware`]: timeouts, rate limits, schema validation, timing,
//!   logging; applied per tool or per registry.
//! - [`ToolCache`]: middleware that answers a repeated call of a cacheable
//!   tool with its earlier result.
//! - [`Selector`]: top-K tool selection by embedding similarity.
//! - [`register_task_list`]: tools the model plans multi-step work with,
//!   over a [`TaskListStore`].

mod cache;
mod error;
mod func;
pub mod middleware;
mod registry;
mod schema;
mod selector;
mod task_list;
mod tool;

#[cfg(feature = "fake")]
pub mod fake;

pub use cache::ToolCache;
pub use error::{Error, ToolError, ToolErrorKind};
pub use func::FnTool;
pub use middleware::Middleware;
pub use registry::{Registry, RegistryBuilder};
pub use schema::ToolSchema;
pub use selector::{Selector, SelectorBuilder};
pub use task_list::{InMemoryTaskLists, TaskListStore, register_task_list};
pub use tool::{Degradation, EventSink, Tool, ToolCx, ToolDescriptor, ToolDisplay, ToolOutput};

#[cfg(test)]
mod tests {
    #[test]
    fn shared_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::Registry>();
        check::<crate::Selector>();
        check::<crate::ToolCache>();
        check::<crate::ToolError>();
        check::<crate::ToolOutput>();
        check::<crate::ToolCx>();
        check::<std::sync::Arc<dyn crate::Tool>>();
    }
}
