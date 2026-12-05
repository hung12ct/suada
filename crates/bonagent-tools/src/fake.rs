//! [`FakeTool`]: a scriptable tool that records its calls, for tests.

use std::sync::Mutex;
use std::sync::PoisonError;

use bonagent_core::BoxFuture;
use serde_json::value::RawValue;

use crate::error::ToolError;
use crate::schema::ToolSchema;
use crate::tool::{Tool, ToolCx, ToolDescriptor, ToolOutput};

type Script = Box<dyn Fn(&str) -> Result<ToolOutput, ToolError> + Send + Sync>;

/// A tool that answers from a script and records every call's arguments.
///
/// ```
/// use bonagent_tools::fake::FakeTool;
///
/// let tool = FakeTool::new("echo").with_result("pong");
/// assert_eq!(tool.calls(), 0);
/// ```
pub struct FakeTool {
    descriptor: ToolDescriptor,
    script: Script,
    args: Mutex<Vec<String>>,
}

impl FakeTool {
    /// A tool named `name`, described "fake tool", taking `{}`, answering
    /// with empty text.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            descriptor: ToolDescriptor::new(name, "fake tool", ToolSchema::object()),
            script: Box::new(|_| Ok(ToolOutput::default())),
            args: Mutex::new(Vec::new()),
        }
    }

    /// Edits the descriptor (description, schema, flags).
    #[must_use]
    pub fn with_descriptor(mut self, edit: impl FnOnce(ToolDescriptor) -> ToolDescriptor) -> Self {
        self.descriptor = edit(self.descriptor);
        self
    }

    /// Answers every call with `text`.
    #[must_use]
    pub fn with_result(self, text: impl Into<String>) -> Self {
        let text = text.into();
        self.with_script(move |_| Ok(ToolOutput::text(text.clone())))
    }

    /// Fails every call with a [`ToolError`] built by `make`.
    #[must_use]
    pub fn with_error(self, make: impl Fn() -> ToolError + Send + Sync + 'static) -> Self {
        self.with_script(move |_| Err(make()))
    }

    /// Answers each call with `script(args_json)`.
    #[must_use]
    pub fn with_script(
        mut self,
        script: impl Fn(&str) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    ) -> Self {
        self.script = Box::new(script);
        self
    }

    /// Calls so far.
    pub fn calls(&self) -> usize {
        self.lock().len()
    }

    /// Arguments of every call so far, in order.
    pub fn all_args(&self) -> Vec<String> {
        self.lock().clone()
    }

    /// Arguments of the latest call.
    pub fn last_args(&self) -> Option<String> {
        self.lock().last().cloned()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<String>> {
        // A recorder: a poisoned lock still holds every recorded call.
        self.args.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Tool for FakeTool {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        self.lock().push(args.get().to_owned());
        Box::pin(std::future::ready((self.script)(args.get())))
    }
}

impl std::fmt::Debug for FakeTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeTool")
            .field("descriptor", &self.descriptor)
            .field("calls", &self.calls())
            .finish_non_exhaustive()
    }
}
