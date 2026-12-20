//! One server tool as a [`Tool`].

use std::sync::Arc;

use rmcp::model::{
    CallToolRequest, CallToolRequestParams, ClientRequest, ErrorCode, JsonObject, ServerResult,
};
use rmcp::service::ServiceError;
use serde_json::value::RawValue;
use suada_core::BoxFuture;
use suada_tools::{
    Tool, ToolCx, ToolDescriptor, ToolDisplay, ToolError, ToolErrorKind, ToolOutput,
};

use crate::client::Config;
use crate::content::{self, clip, truncate};
use crate::error::{SdkError, SkipReason};
use crate::schema;
use crate::session::{Connection, Failure};

/// A tool of the server behind `connection`.
pub(crate) struct RemoteTool {
    connection: Arc<Connection>,
    /// The server's name for it.
    remote: String,
    descriptor: ToolDescriptor,
}

impl RemoteTool {
    pub(crate) fn new(
        connection: Arc<Connection>,
        remote: String,
        descriptor: ToolDescriptor,
    ) -> Self {
        Self {
            connection,
            remote,
            descriptor,
        }
    }

    async fn run(&self, args: &RawValue, cx: &ToolCx) -> Result<ToolOutput, ToolError> {
        let request = ClientRequest::CallToolRequest(CallToolRequest::new(
            CallToolRequestParams::new(self.remote.clone()).with_arguments(self.arguments(args)?),
        ));
        let name = &self.descriptor.name;
        let result = match self.connection.call(request, cx).await {
            Ok(ServerResult::CallToolResult(result)) => Some(result),
            Ok(ServerResult::EmptyResult(_) | ServerResult::TaskAckResult(_)) => {
                Some(rmcp::model::CallToolResult::default())
            }
            Ok(ServerResult::CustomResult(other)) => content::read_leniently(other.0),
            // A background task or a question to the user: neither is
            // declared as supported, so no server should send one.
            Ok(_) => None,
            Err(err) => return Err(self.error(err)),
        };
        let Some(result) = result else {
            return Err(ToolError::permanent(format!(
                "mcp: {name}: the server's answer is not a tool result"
            )));
        };
        content::output(name, result, self.connection.config.limits.max_result_bytes)
    }

    /// The model's arguments; `null`, which some send for none, is `{}`.
    fn arguments(&self, args: &RawValue) -> Result<JsonObject, ToolError> {
        match serde_json::from_str::<Option<JsonObject>>(args.get()) {
            Ok(arguments) => Ok(arguments.unwrap_or_default()),
            Err(err) => Err(ToolError::user(format!(
                "mcp: {}: arguments must be a JSON object",
                self.descriptor.name
            ))
            .with_source(err)),
        }
    }

    /// What the model reads of a failure. The server's own words are passed
    /// on; a transport failure is only named, since its text can hold the
    /// URL, with any key in it.
    fn error(&self, failure: Failure) -> ToolError {
        let name = &self.descriptor.name;
        let err = match failure {
            Failure::Closed => {
                return ToolError::permanent(format!("mcp: {name}: session closed"));
            }
            Failure::Silent(limit) => {
                let why = format!("mcp: {name}: no word from the server for {limit:?}");
                return ToolError::new(ToolErrorKind::Timeout, why);
            }
            Failure::Sdk(err) => err,
        };
        let (kind, why) = match &err {
            ServiceError::McpError(e) => (
                match e.code {
                    ErrorCode::INVALID_PARAMS => ToolErrorKind::User,
                    ErrorCode::METHOD_NOT_FOUND => ToolErrorKind::Permanent,
                    _ => ToolErrorKind::Other,
                },
                truncate(&*e.message, self.connection.config.limits.max_result_bytes),
            ),
            // One cut HTTP response reads so too, while the session lives on.
            ServiceError::TransportClosed => (
                ToolErrorKind::Other,
                "the connection was lost before the answer; the call may have run".to_owned(),
            ),
            ServiceError::ResponseTooLarge { max_line_length } => (
                ToolErrorKind::Other,
                format!("the result is over the {max_line_length} bytes a message may have"),
            ),
            _ if err.is_authorization_required() => (
                ToolErrorKind::Permanent,
                "the server requires authorization".to_owned(),
            ),
            _ => http_failure(&err).unwrap_or_else(|| {
                (
                    ToolErrorKind::Other,
                    "the request failed; the call may have run".to_owned(),
                )
            }),
        };
        ToolError::new(kind, format!("mcp: {name}: {why}")).with_source(SdkError::new(err))
    }
}

/// What the HTTP client says went wrong, when it is that specific.
#[cfg(feature = "http")]
fn http_failure(err: &ServiceError) -> Option<(ToolErrorKind, String)> {
    use rmcp::transport::streamable_http_client::StreamableHttpError;

    let ServiceError::TransportSend(err) = err else {
        return None;
    };
    let status = match err
        .error
        .downcast_ref::<StreamableHttpError<reqwest::Error>>()?
    {
        StreamableHttpError::Client(e) if e.is_connect() => {
            let why = "the server could not be reached".to_owned();
            return Some((ToolErrorKind::Transient, why));
        }
        StreamableHttpError::InsufficientScope(_) => 403,
        StreamableHttpError::HttpStatus(e) => e.status,
        StreamableHttpError::Client(e) => e.status()?.as_u16(),
        // Other refusals carry their status only as "HTTP 400 Bad Request: …"
        // and the body, which is not for the model.
        StreamableHttpError::UnexpectedServerResponse(text) => {
            text.strip_prefix("HTTP ")?.get(..3)?.parse().ok()?
        }
        _ => return None,
    };
    let kind = match status {
        429 | 503 => ToolErrorKind::Transient,
        500.. => {
            let why = format!("the server answered HTTP {status}; the call may have run");
            return Some((ToolErrorKind::Other, why));
        }
        401 | 403 => ToolErrorKind::Permanent,
        _ => ToolErrorKind::Other,
    };
    Some((kind, format!("the server answered HTTP {status}")))
}

#[cfg(not(feature = "http"))]
const fn http_failure(_: &ServiceError) -> Option<(ToolErrorKind, String)> {
    None
}

impl Tool for RemoteTool {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(self.run(args, cx))
    }
}

/// The descriptor the model and the agent see for `tool`.
pub(crate) fn describe(
    tool: rmcp::model::Tool,
    config: &Config,
) -> Result<ToolDescriptor, SkipReason> {
    let name = schema::tool_name(&config.prefix, &tool.name)?;
    let parameters = schema::input_schema(Arc::unwrap_or_clone(tool.input_schema))?;
    let description = tool.description.unwrap_or_default().into_owned();
    let bytes = description.len() + parameters.as_raw().get().len();
    let limit = config.limits.max_definition_bytes;
    if bytes > limit {
        return Err(SkipReason::DefinitionTooLarge { bytes, limit });
    }
    let hints = tool.annotations.as_ref();
    let label = [
        tool.title.as_deref(),
        hints.and_then(|h| h.title.as_deref()),
    ]
    .into_iter()
    .flatten()
    .find(|title| !title.is_empty())
    .unwrap_or(&tool.name);
    let display = ToolDisplay::new(clip(label), description.clone());
    let read_only = hints.and_then(|h| h.read_only_hint) == Some(true);
    Ok(ToolDescriptor::new(name, description, parameters)
        .with_confirmation(config.confirmation)
        .with_read_only(read_only)
        .with_display(display))
}
