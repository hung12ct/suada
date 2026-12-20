//! [`Client`]: how to connect, and the handler behind a connection.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use rmcp::ClientHandler;
use rmcp::model::{
    ClientCapabilities, ClientConfig, Implementation, ProgressNotificationParam, ProgressToken,
};
use rmcp::service::{ClientLifecycleMode, NotificationContext, RoleClient};
use rmcp::transport::IntoTransport;
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

use crate::content::clip_chars;
use crate::error::{Error, SdkError};
use crate::session::Session;

/// Bounds on what a server can send the model. `usize::MAX` lifts one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    /// Longest result text of a call, in bytes; 256 KiB by default. A longer
    /// one is cut, and a marker saying how much is missing is added after
    /// it. Error text from the server is cut the same way.
    pub max_result_bytes: usize,
    /// Most tools a server may list; 512 by default. Over it the listing
    /// fails.
    pub max_tools: usize,
    /// Largest definition (description and input schema) of a tool, in
    /// bytes; 64 KiB by default. A larger one is skipped.
    pub max_definition_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_result_bytes: 256 << 10,
            max_tools: 512,
            max_definition_bytes: 64 << 10,
        }
    }
}

impl Limits {
    /// Sets [`max_result_bytes`](Self::max_result_bytes).
    #[must_use]
    pub const fn with_max_result_bytes(mut self, bytes: usize) -> Self {
        self.max_result_bytes = bytes;
        self
    }

    /// Sets [`max_tools`](Self::max_tools).
    #[must_use]
    pub const fn with_max_tools(mut self, tools: usize) -> Self {
        self.max_tools = tools;
        self
    }

    /// Sets [`max_definition_bytes`](Self::max_definition_bytes).
    #[must_use]
    pub const fn with_max_definition_bytes(mut self, bytes: usize) -> Self {
        self.max_definition_bytes = bytes;
        self
    }
}

/// How a session adapts the server's tools.
#[derive(Debug, Clone)]
pub(crate) struct Config {
    pub(crate) prefix: String,
    pub(crate) confirmation: bool,
    pub(crate) limits: Limits,
    pub(crate) setup_timeout: Duration,
    pub(crate) call_timeout: Duration,
}

/// Connection settings; [`connect`](Self::connect) opens a [`Session`].
/// Reusable: each call opens another.
#[derive(Debug, Clone)]
pub struct Client {
    config: Config,
    info: Implementation,
    lifecycle: ClientLifecycleMode,
}

impl Default for Client {
    fn default() -> Self {
        Self::new()
    }
}

impl Client {
    /// The defaults: no prefix, every call needs approval, default
    /// [`Limits`], 60 s for the handshake and for each listing, 10 minutes
    /// of silence for a call.
    pub fn new() -> Self {
        Self {
            config: Config {
                prefix: String::new(),
                confirmation: true,
                limits: Limits::default(),
                setup_timeout: Duration::from_mins(1),
                call_timeout: Duration::from_mins(10),
            },
            info: Implementation::new("suada", env!("CARGO_PKG_VERSION")),
            lifecycle: ClientLifecycleMode::Initialize,
        }
    }

    /// Puts `prefix` before every tool name the model sees (`"github_"`).
    /// The server still gets its own names.
    #[must_use]
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.config.prefix = prefix.into();
        self
    }

    /// Whether every remote tool requires confirmation; on by default. Read
    /// the [crate docs](crate#approval) before turning it off. To let some
    /// tools through, leave it on and allow them in the agent's permission
    /// policy.
    #[must_use]
    pub const fn with_confirmation(mut self, required: bool) -> Self {
        self.config.confirmation = required;
        self
    }

    /// Replaces the default [`Limits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.config.limits = limits;
        self
    }

    /// Longest the handshake may take, and each listing with all its pages;
    /// 60 s by default, since a server started through a package runner may
    /// be downloaded first.
    #[must_use]
    pub const fn with_setup_timeout(mut self, limit: Duration) -> Self {
        self.config.setup_timeout = limit;
        self
    }

    /// Longest a call waits without hearing from the server: the wait starts
    /// again with each progress report. 10 minutes by default;
    /// `Duration::MAX` waits for ever. The
    /// [`Timeout`](suada_tools::middleware::Timeout) middleware bounds a
    /// call as a whole.
    #[must_use]
    pub const fn with_call_timeout(mut self, limit: Duration) -> Self {
        self.config.call_timeout = limit;
        self
    }

    /// The name and version the server is told; `suada`'s by default.
    #[must_use]
    pub fn with_client_info(mut self, info: Implementation) -> Self {
        self.info = info;
        self
    }

    /// How the session is opened. By default with `initialize`, which every
    /// server up to protocol 2025-11-25 needs and later ones may have
    /// dropped; [`ClientLifecycleMode::Auto`] tries the newer
    /// `server/discover` first.
    #[must_use]
    pub fn with_lifecycle(mut self, lifecycle: ClientLifecycleMode) -> Self {
        self.lifecycle = lifecycle;
        self
    }

    /// Performs the handshake over `transport`. Dropping the future drops
    /// the transport, which kills a child-process server.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`], or [`Error::Timeout`].
    pub async fn connect<T, E, A>(&self, transport: T) -> Result<Session, Error>
    where
        T: IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let shared = Arc::new(Shared::default());
        let handler = Handler {
            config: ClientConfig::new(ClientCapabilities::default(), self.info.clone()),
            shared: Arc::clone(&shared),
        };
        let cancel = CancellationToken::new();
        let limit = self.config.setup_timeout;
        let handshake = Box::pin(rmcp::service::serve_client_with_lifecycle_and_ct(
            handler,
            transport,
            self.lifecycle.clone(),
            cancel.clone(),
        ));
        let running = tokio::time::timeout(limit, handshake)
            .await
            .map_err(|_| Error::Timeout {
                what: "handshake",
                limit,
            })?
            .map_err(|e| Error::Connect(SdkError::new(e)))?;
        Ok(Session::new(running, cancel, shared, self.config.clone()))
    }
}

/// What the connection's handler and the session's calls share.
#[derive(Default)]
pub(crate) struct Shared {
    /// Running calls by the token their progress arrives under.
    running: Mutex<HashMap<ProgressToken, mpsc::Sender<Progress>>>,
    pub(crate) tools_changed: Notify,
}

/// One progress report, on its way to the call it is about.
pub(crate) struct Progress {
    /// Grows with each report a server sends.
    pub(crate) value: f64,
    pub(crate) line: String,
}

impl Shared {
    pub(crate) fn watch(&self, token: ProgressToken, call: mpsc::Sender<Progress>) {
        self.running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(token, call);
    }

    pub(crate) fn unwatch(&self, token: &ProgressToken) {
        self.running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(token);
    }
}

/// Answers what the server sends on its own. The client declares no
/// capability, so requests for sampling or user input are refused.
pub(crate) struct Handler {
    config: ClientConfig,
    shared: Arc<Shared>,
}

/// Longest progress line passed on, in characters.
const MAX_PROGRESS_CHARS: usize = 256;

impl ClientHandler for Handler {
    fn get_info(&self) -> ClientConfig {
        self.config.clone()
    }

    fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _: NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + Send {
        let running = self
            .shared
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(call) = running.get(&params.progress_token) {
            // Full, the call has reports to show already: progress is lossy.
            let _ = call.try_send(Progress {
                value: params.progress,
                line: progress_line(&params),
            });
        }
        drop(running);
        std::future::ready(())
    }

    fn on_tool_list_changed(
        &self,
        _: NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + Send {
        self.shared.tools_changed.notify_one();
        std::future::ready(())
    }
}

/// The server's message, or `3/10` when it sends only numbers.
fn progress_line(params: &ProgressNotificationParam) -> String {
    if let Some(message) = params.message.as_deref().filter(|m| !m.is_empty()) {
        return clip_chars(message, MAX_PROGRESS_CHARS).to_owned();
    }
    let mut line = params.progress.to_string();
    if let Some(total) = params.total {
        // Writing to a `String` cannot fail.
        let _ = write!(line, "/{total}");
    }
    line
}
