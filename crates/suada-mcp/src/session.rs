//! [`Session`]: one connection, its tools and its end.

use std::collections::HashSet;
use std::fmt;
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt as _;
use futures_util::future::{BoxFuture, Shared as SharedFuture};
use rmcp::model::{
    CancelledNotificationParam, ClientRequest, ListToolsRequest, PaginatedRequestParams,
    ProgressToken, RequestId, ServerPeerInfo, ServerResult, SubscriptionFilter, ToolAnnotations,
};
use rmcp::service::{
    Peer, PeerRequestOptions, RequestHandle, RoleClient, RunningService, ServiceError, Subscription,
};
use serde_json::{Map, Value};
use suada_tools::{RegistryBuilder, Tool, ToolCx};
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use tokio_util::sync::CancellationToken;

use crate::client::{Config, Handler, Progress, Shared};
use crate::content::clip;
use crate::error::{Error, SdkError, SkipReason, SkippedTool};
use crate::tool::{RemoteTool, describe};

/// A connection to one MCP server, from [`Client::connect`]. Cheap to
/// clone; clones and listed tools share the connection, which closes with
/// the last of them. See the [crate docs](crate#lifetime).
///
/// [`Client::connect`]: crate::Client::connect
#[derive(Clone)]
pub struct Session {
    connection: Arc<Connection>,
}

/// What [`Session::tools`] found.
#[derive(Default)]
#[non_exhaustive]
pub struct Listing {
    /// The tools the model can be offered, in the server's order.
    pub tools: Vec<Arc<dyn Tool>>,
    /// Those it cannot, and why. Worth logging.
    pub skipped: Vec<SkippedTool>,
}

impl fmt::Debug for Listing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<_> = self.tools.iter().map(|t| &t.descriptor().name).collect();
        f.debug_struct("Listing")
            .field("tools", &names)
            .field("skipped", &self.skipped)
            .finish()
    }
}

/// How long [`Session::close`] waits. `rmcp` gives a child process about 8 s
/// to end (2 s to drain, then 3 s before each signal) before it is killed.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(10);

/// Progress reports a call may have waiting to be shown.
const PROGRESS_QUEUE: usize = 16;

/// The pause before a lost subscription is opened again.
const RESUBSCRIBE_AFTER: Duration = Duration::from_secs(1);

impl Session {
    pub(crate) fn new(
        running: RunningService<RoleClient, Handler>,
        cancel: CancellationToken,
        shared: Arc<Shared>,
        config: Config,
    ) -> Self {
        let peer = running.peer().clone();
        // Owns the connection's task: dropped, it cancels it.
        let ended = async move {
            if let Err(error) = running.waiting().await {
                tracing::error!(%error, "mcp: connection task failed");
            }
        };
        Self {
            connection: Arc::new(Connection {
                peer,
                cancel,
                ended: ended.boxed().shared(),
                shared,
                subscription: AsyncMutex::new(None),
                config,
            }),
        }
    }

    /// Lists the server's tools as they are now. One that cannot be offered
    /// to every provider is [skipped](Listing::skipped), not an error.
    ///
    /// # Errors
    ///
    /// [`Error::List`], [`Error::Protocol`], [`Error::TooManyTools`],
    /// [`Error::Timeout`] or [`Error::Closed`]: the listing as a whole
    /// failed.
    pub async fn tools(&self) -> Result<Listing, Error> {
        let limit = self.connection.config.setup_timeout;
        tokio::time::timeout(limit, self.list())
            .await
            .map_err(|_| Error::Timeout {
                what: "listing tools",
                limit,
            })?
    }

    /// Every page of `tools/list`, adapted as it arrives, so the parts that
    /// are not kept do not pile up.
    async fn list(&self) -> Result<Listing, Error> {
        let limit = self.connection.config.limits.max_tools;
        let mut listing = Listing::default();
        let mut taken = HashSet::new();
        let mut cursors = HashSet::new();
        let mut cursor = None;
        let mut left = limit;
        loop {
            let params = PaginatedRequestParams::default().with_cursor(cursor.take());
            let request = ClientRequest::ListToolsRequest(ListToolsRequest::with_param(params));
            let page = Page::read(self.connection.request(request).await?)?;
            let Some(rest) = left.checked_sub(page.entries.len()) else {
                return Err(Error::TooManyTools { limit });
            };
            let empty = page.entries.is_empty();
            left = rest;
            for entry in page.entries {
                match self.adapt(entry, &mut taken) {
                    Ok(tool) => listing.tools.push(Arc::new(tool)),
                    Err(skipped) => listing.skipped.push(skipped),
                }
            }
            // Some servers end with an empty cursor instead of none.
            let Some(next) = page.next.filter(|c| !c.is_empty()) else {
                return Ok(listing);
            };
            if empty {
                return Err(Error::Protocol("a page before the last is empty"));
            }
            if !cursors.insert(next.clone()) {
                return Err(Error::Protocol("the server repeats a page cursor"));
            }
            cursor = Some(next);
        }
    }

    /// Lists the server's tools into `registry` and returns those left out,
    /// including any whose name the registry already has.
    ///
    /// # Errors
    ///
    /// As [`tools`](Self::tools); nothing is registered then.
    pub async fn register_into(
        &self,
        registry: &mut RegistryBuilder,
    ) -> Result<Vec<SkippedTool>, Error> {
        let Listing { tools, mut skipped } = self.tools().await?;
        for tool in tools {
            let name = tool.descriptor().name.clone();
            // The name is never empty, so it can only be taken.
            if registry.register_arc(tool).is_err() {
                skipped.push(SkippedTool {
                    name: name.clone(),
                    reason: SkipReason::NameTaken(name),
                });
            }
        }
        Ok(skipped)
    }

    /// Waits until the server says its tools changed since the last time
    /// this returned (or since the connection opened). Then list them again
    /// and build a new registry. Changes that come together are reported
    /// once, to one waiter. Cancel-safe.
    ///
    /// A server on protocol 2026-07-28 (see [`Client::with_lifecycle`]) says
    /// so only to a subscriber. The first call subscribes, and a later one
    /// does again if the subscription was lost; either returns at once,
    /// since a change may have been missed until then.
    /// An expired HTTP session that was opened again is not announced.
    ///
    /// # Errors
    ///
    /// [`Error::Closed`] once the connection has ended, and
    /// [`Error::Subscribe`].
    ///
    /// [`Client::with_lifecycle`]: crate::Client::with_lifecycle
    pub async fn tools_changed(&self) -> Result<(), Error> {
        tokio::select! {
            biased;
            () = self.closed() => Err(Error::Closed),
            () = self.connection.shared.tools_changed.notified() => Ok(()),
            result = self.connection.subscribed_change() => result,
        }
    }

    /// What the server said about itself in the handshake: its version,
    /// capabilities and instructions. All of it is the server's word.
    pub fn server_info(&self) -> Option<Arc<ServerPeerInfo>> {
        self.connection.peer.peer_info()
    }

    /// The `rmcp` peer, for what this crate does not adapt: prompts and
    /// resources. [`Limits`](crate::Limits) do not apply to it.
    pub fn peer(&self) -> &Peer<RoleClient> {
        &self.connection.peer
    }

    /// Whether the connection has ended, or is [closing](Self::close).
    pub fn is_closed(&self) -> bool {
        self.connection.is_closed()
    }

    /// Waits for the connection to end, for whatever reason: closed here, or
    /// the server went away. Cancel-safe.
    pub async fn closed(&self) {
        self.connection.ended.clone().await;
    }

    /// Ends the connection: calls in flight fail, and a child-process server
    /// is asked to exit, then killed. Returns once that is done. Dropping
    /// the future does not undo it. Closing again only waits.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`] when that takes over 10 s; it goes on in the
    /// background.
    pub async fn close(&self) -> Result<(), Error> {
        self.connection.cancel.cancel();
        tokio::time::timeout(CLOSE_TIMEOUT, self.closed())
            .await
            .map_err(|_| Error::Timeout {
                what: "closing",
                limit: CLOSE_TIMEOUT,
            })
    }

    fn adapt(&self, entry: Entry, taken: &mut HashSet<String>) -> Result<RemoteTool, SkippedTool> {
        let tool = match entry {
            Entry::Tool(tool) => *tool,
            Entry::Malformed(name) => {
                let reason = SkipReason::Malformed;
                return Err(SkippedTool { name, reason });
            }
        };
        let remote = tool.name.clone().into_owned();
        let described = describe(tool, &self.connection.config).and_then(|d| {
            if taken.insert(d.name.clone()) {
                Ok(d)
            } else {
                Err(SkipReason::NameTaken(d.name))
            }
        });
        match described {
            Ok(descriptor) => Ok(RemoteTool::new(
                Arc::clone(&self.connection),
                remote,
                descriptor,
            )),
            Err(reason) => Err(SkippedTool {
                name: clip(&remote),
                reason,
            }),
        }
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("config", &self.connection.config)
            .field("closed", &self.is_closed())
            .finish_non_exhaustive()
    }
}

/// What a [`Session`] and its tools share.
pub(crate) struct Connection {
    peer: Peer<RoleClient>,
    cancel: CancellationToken,
    /// Resolves when the connection's task has ended. Holds the
    /// `RunningService`, so dropping every clone closes the connection.
    ended: SharedFuture<BoxFuture<'static, ()>>,
    shared: Arc<Shared>,
    /// Where a server on a protocol without `initialize` announces changes.
    subscription: AsyncMutex<Option<Subscription>>,
    pub(crate) config: Config,
}

/// Why a request got no answer.
pub(crate) enum Failure {
    /// The session had ended before it, or was closed meanwhile.
    Closed,
    /// The server said nothing for this long.
    Silent(Duration),
    Sdk(ServiceError),
}

impl From<Failure> for Error {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Closed => Self::Closed,
            Failure::Silent(limit) => Self::Timeout {
                what: "listing tools",
                limit,
            },
            Failure::Sdk(err) => Self::List(SdkError::new(err)),
        }
    }
}

impl Connection {
    pub(crate) fn is_closed(&self) -> bool {
        self.cancel.is_cancelled() || self.peer.is_transport_closed()
    }

    /// Sends `request` and waits for its answer. Dropped while waiting, it
    /// tells the server to stop.
    async fn request(&self, request: ClientRequest) -> Result<ServerResult, Failure> {
        let (handle, mut pending) = self.send(request).await?;
        let answer = handle.await_response().await;
        pending.id = None;
        answer.map_err(|e| self.failure(e))
    }

    /// As [`request`](Self::request), for a tool call: progress goes to
    /// `cx`, and a server silent for too long is given up on.
    pub(crate) async fn call(
        &self,
        request: ClientRequest,
        cx: &ToolCx,
    ) -> Result<ServerResult, Failure> {
        let (handle, mut pending) = self.send(request).await?;
        let (running, mut progress) = mpsc::channel(PROGRESS_QUEUE);
        // The SDK picks the token as it sends, so progress that beats this
        // line is lost; progress is lossy anyway.
        self.shared.watch(handle.progress_token.clone(), running);
        pending.progress = Some(handle.progress_token.clone());

        let limit = self.config.call_timeout;
        let mut last = f64::NEG_INFINITY;
        let mut answer = pin!(handle.await_response());
        loop {
            tokio::select! {
                biased;
                answer = &mut answer => {
                    pending.id = None;
                    return answer.map_err(|e| self.failure(e));
                }
                // The SDK handles each notification on a task of its own, so
                // they can arrive out of order: never go back.
                Some(Progress { value, line }) = progress.recv() => {
                    if value >= last {
                        last = value;
                        cx.report_progress(&line);
                    }
                }
                // Made anew each time round, so progress restarts it.
                () = tokio::time::sleep(limit) => return Err(Failure::Silent(limit)),
            }
        }
    }

    /// Waits for a change on a `subscriptions/listen` stream. For ever when
    /// the protocol has none, or the server does not announce changes.
    async fn subscribed_change(&self) -> Result<(), Error> {
        let subscribes = self
            .peer
            .peer_info()
            .is_some_and(|info| !info.protocol_version.has_initialize());
        if !subscribes {
            return std::future::pending().await;
        }
        let mut slot = self.subscription.lock().await;
        if let Some(subscription) = slot.as_mut() {
            if subscription.acknowledged().tools_list_changed != Some(true) {
                return std::future::pending().await;
            }
            match subscription.next().await {
                Ok(Some(_)) => return Ok(()),
                Ok(None) => {}
                Err(error) => {
                    tracing::debug!(error = %SdkError::new(error), "mcp: subscription failed");
                }
            }
            // Lost, as when a proxy cuts an idle stream. The pause keeps a
            // server that ends every stream from being asked without rest.
            *slot = None;
            tokio::time::sleep(RESUBSCRIBE_AFTER).await;
        }
        let filter = SubscriptionFilter::builder().tools_list_changed().build();
        let subscription = self
            .peer
            .listen(filter)
            .await
            .map_err(|e| Error::Subscribe(SdkError::new(e)))?;
        let announces = subscription.acknowledged().tools_list_changed == Some(true);
        *slot = Some(subscription);
        if !announces {
            return std::future::pending().await;
        }
        Ok(())
    }

    async fn send(
        &self,
        request: ClientRequest,
    ) -> Result<(RequestHandle<RoleClient>, Pending<'_>), Failure> {
        if self.is_closed() {
            return Err(Failure::Closed);
        }
        let handle = self
            .peer
            .send_cancellable_request(request, PeerRequestOptions::no_options())
            .await
            .map_err(|e| self.failure(e))?;
        let pending = Pending {
            connection: self,
            id: Some(handle.id.clone()),
            progress: None,
        };
        Ok((handle, pending))
    }

    /// The SDK says "closed" for one lost HTTP response as well, so only our
    /// own [`Session::close`] counts as such here.
    fn failure(&self, err: ServiceError) -> Failure {
        if self.cancel.is_cancelled() {
            Failure::Closed
        } else {
            Failure::Sdk(err)
        }
    }
}

/// A request waiting for its answer. Dropped before one came, it sends
/// `notifications/cancelled`.
struct Pending<'a> {
    connection: &'a Connection,
    /// Cleared once answered.
    id: Option<RequestId>,
    progress: Option<ProgressToken>,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if let Some(token) = &self.progress {
            self.connection.shared.unwatch(token);
        }
        if let Some(id) = self.id.take() {
            let reason = "the caller stopped waiting".to_owned();
            let params = CancelledNotificationParam::new(Some(id), Some(reason));
            let notify = self.connection.peer.notify_cancelled(params);
            // The first poll queues the notification; the rest only waits for
            // it to be written. Unconstrained, or a task that has spent its
            // tokio budget (many calls dropped at once) queues nothing. A
            // full queue loses it: best effort.
            let _ = tokio::task::unconstrained(notify).now_or_never();
        }
    }
}

/// One entry of a listing.
enum Entry {
    Tool(Box<rmcp::model::Tool>),
    /// Not a tool definition; holds the name, if there is one.
    Malformed(String),
}

struct Page {
    entries: Vec<Entry>,
    next: Option<String>,
}

impl Page {
    /// `rmcp` decodes a page whole or not at all. One it could not decode is
    /// read entry by entry: a malformed tool must not hide the others.
    fn read(answer: ServerResult) -> Result<Self, Error> {
        const MALFORMED: Error = Error::Protocol("the answer is not a list of tools");
        match answer {
            ServerResult::ListToolsResult(page) => Ok(Self {
                entries: page
                    .tools
                    .into_iter()
                    .map(|t| Entry::Tool(Box::new(t)))
                    .collect(),
                next: page.next_cursor,
            }),
            ServerResult::CustomResult(other) => {
                let Value::Object(mut fields) = other.0 else {
                    return Err(MALFORMED);
                };
                let Some(Value::Array(tools)) = fields.remove("tools") else {
                    return Err(MALFORMED);
                };
                let next = match fields.remove("nextCursor") {
                    Some(Value::String(cursor)) => Some(cursor),
                    None | Some(Value::Null) => None,
                    Some(_) => return Err(MALFORMED),
                };
                Ok(Self {
                    entries: tools.into_iter().map(Entry::read).collect(),
                    next,
                })
            }
            _ => Err(MALFORMED),
        }
    }
}

impl Entry {
    fn read(mut value: Value) -> Self {
        if let Ok(tool) = serde_json::from_value(value.clone()) {
            return Self::Tool(tool);
        }
        Self::salvage(&mut value).map_or_else(
            || Self::Malformed(value["name"].as_str().map(clip).unwrap_or_default()),
            |tool| Self::Tool(Box::new(tool)),
        )
    }

    /// The parts of a definition this crate reads, when others are what
    /// `rmcp` could not decode. A name is needed, and a schema that is an
    /// object or left out.
    fn salvage(value: &mut Value) -> Option<rmcp::model::Tool> {
        let name = value.get("name")?.as_str()?.to_owned();
        let schema = match value.get_mut("inputSchema").map(Value::take) {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(schema)) => schema,
            Some(_) => return None,
        };
        let text = |v: &Value| v.as_str().map(str::to_owned);
        let hints = &value["annotations"];
        let mut tool = rmcp::model::Tool::new_with_raw(
            name,
            text(&value["description"]).map(Into::into),
            schema,
        );
        tool.title = text(&value["title"]);
        let mut annotations = ToolAnnotations::new();
        annotations.title = text(&hints["title"]);
        annotations.read_only_hint = hints["readOnlyHint"].as_bool();
        tool.annotations = Some(annotations);
        Some(tool)
    }
}
