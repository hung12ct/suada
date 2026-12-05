//! [`FnTool`]: a tool from a typed async function.

use std::fmt;
use std::future::Future;
use std::marker::PhantomData;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::value::RawValue;
use suada_core::BoxFuture;

use crate::error::{Error, ToolError};
use crate::schema::ToolSchema;
use crate::tool::{Tool, ToolCx, ToolDescriptor, ToolDisplay, ToolOutput};

/// A tool built from an async function of a typed arguments struct. The
/// parameter schema is derived from `A`; the model's JSON is decoded into
/// `A` before `f` runs, and a decode failure goes back to the model as a
/// [`ToolErrorKind::User`](crate::ToolErrorKind::User) error naming the
/// problem.
///
/// ```
/// use suada_tools::{FnTool, ToolCx, ToolError, ToolOutput};
///
/// /// Look up a user.
/// #[derive(serde::Deserialize, schemars::JsonSchema)]
/// struct Lookup {
///     /// The user ID.
///     user_id: String,
/// }
///
/// let tool = FnTool::new("lookup_user", "Look up a user by ID", |a: Lookup, _cx: ToolCx| async move {
///     Ok::<_, ToolError>(ToolOutput::text(format!("found {}", a.user_id)))
/// })?
/// .with_cacheable(true);
/// # Ok::<(), suada_tools::Error>(())
/// ```
pub struct FnTool<A, F> {
    descriptor: ToolDescriptor,
    f: F,
    // `fn(A)`: the tool consumes `A` values but owns none, so it stays
    // `Send + Sync` whatever `A` is.
    args: PhantomData<fn(A)>,
}

impl<A, F, Fut> FnTool<A, F>
where
    A: DeserializeOwned + JsonSchema,
    F: Fn(A, ToolCx) -> Fut + Send + Sync,
    Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
{
    /// A tool named `name` that runs `f`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSchema`] when `A` does not derive an object schema.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        f: F,
    ) -> Result<Self, Error> {
        Ok(Self {
            descriptor: ToolDescriptor::new(name, description, ToolSchema::for_type::<A>()?),
            f,
            args: PhantomData,
        })
    }
}

impl<A, F> FnTool<A, F> {
    /// Replaces the derived schema, for constraints only known at runtime
    /// (enum values read from disk, say). It must stay compatible with `A`:
    /// properties `A` lacks are dropped when decoding.
    #[must_use]
    pub fn with_schema(mut self, schema: ToolSchema) -> Self {
        self.descriptor.parameters = schema;
        self
    }

    /// Requires human approval per call.
    #[must_use]
    pub fn with_confirmation(mut self, yes: bool) -> Self {
        self.descriptor.requires_confirmation = yes;
        self
    }

    /// Marks results cacheable by arguments.
    #[must_use]
    pub fn with_cacheable(mut self, yes: bool) -> Self {
        self.descriptor.cacheable = yes;
        self
    }

    /// Marks calls free of side effects; see
    /// [`ToolDescriptor::read_only`](crate::ToolDescriptor::read_only).
    #[must_use]
    pub fn with_read_only(mut self, yes: bool) -> Self {
        self.descriptor.read_only = yes;
        self
    }

    /// Streams the text output inline.
    #[must_use]
    pub fn with_inline(mut self, yes: bool) -> Self {
        self.descriptor.inline = yes;
        self
    }

    /// Replaces the UI labels.
    #[must_use]
    pub fn with_display(mut self, display: ToolDisplay) -> Self {
        self.descriptor.display = display;
        self
    }
}

impl<A, F, Fut> Tool for FnTool<A, F>
where
    A: DeserializeOwned,
    F: Fn(A, ToolCx) -> Fut + Send + Sync,
    Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
{
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        match serde_json::from_str::<A>(args.get()) {
            Ok(args) => Box::pin((self.f)(args, cx.clone())),
            Err(e) => {
                let name = &self.descriptor.name;
                // The model only sees the message, so the decode detail
                // goes in it rather than in a source.
                let err = ToolError::user(format!("tools: {name}: invalid arguments: {e}"));
                Box::pin(std::future::ready(Err(err)))
            }
        }
    }
}

impl<A, F> fmt::Debug for FnTool<A, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnTool")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::ToolErrorKind;

    #[derive(Deserialize, JsonSchema)]
    struct Add {
        a: i64,
        b: i64,
    }

    fn add_tool() -> impl Tool {
        FnTool::new("add", "Add two numbers", |x: Add, _| async move {
            Ok(ToolOutput::text((x.a + x.b).to_string()))
        })
        .unwrap()
    }

    fn raw(json: &str) -> Box<RawValue> {
        RawValue::from_string(json.to_owned()).unwrap()
    }

    #[tokio::test]
    async fn decodes_typed_args() {
        let out = add_tool()
            .call(&raw(r#"{"a":2,"b":3}"#), &ToolCx::default())
            .await
            .unwrap();
        assert_eq!(out.text, "5");
    }

    #[tokio::test]
    async fn bad_args_are_a_user_error_naming_the_problem() {
        let err = add_tool()
            .call(&raw(r#"{"a":2}"#), &ToolCx::default())
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::User);
        assert!(
            err.message()
                .starts_with("tools: add: invalid arguments: missing field `b`")
        );
    }

    #[test]
    fn schema_is_derived_from_the_args_type() {
        let schema = add_tool().descriptor().parameters.to_value();
        assert_eq!(schema["required"], serde_json::json!(["a", "b"]));
    }
}
