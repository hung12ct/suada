//! The HTTP side: the page, and the API it calls.
//!
//! | Route | |
//! |---|---|
//! | `POST /api/chat` | one turn, its events as SSE; 409 while the session has another |
//! | `POST /api/approve` | the answer to an open question |
//! | `GET /api/info` | the agent, its model and tools |
//! | `GET /api/history` | the conversation so far |
//! | `GET /api/tasks`, `/api/memory`, `/api/traces` | the session's tasks, notes, spans |
//!
//! There are no accounts: a session belongs to whoever knows its ID, which
//! the page makes up at random, and the server answers this machine only.

use std::collections::HashSet;
use std::convert::Infallible;
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::extract::{FromRef, Json, Query, Request, State};
use axum::http::{HeaderMap, HeaderName, StatusCode, Uri, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as Frame, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::{Stream, StreamExt as _, stream};
use serde::{Deserialize, Serialize};
use suada::agent::{Decision, RunStream};
use suada::event::TaskListItem;
use suada::memory::NoteQuery;
use suada::prelude::*;
use tokio::sync::watch;

use crate::agent::Cockpit;
use crate::prompts::Open;
use crate::traces::Span;

/// Scripts and styles from this server alone: what a model writes cannot
/// load anything, whatever the page does with it.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; \
frame-ancestors 'none'";

/// The cockpit's routes.
pub fn router(cockpit: Cockpit) -> Router {
    Router::new()
        .route(
            "/",
            get(async || {
                asset(
                    "text/html; charset=utf-8",
                    include_str!("../web/index.html"),
                )
            }),
        )
        .route(
            "/app.js",
            get(async || {
                asset(
                    "text/javascript; charset=utf-8",
                    include_str!("../web/app.js"),
                )
            }),
        )
        .route(
            "/markdown.js",
            get(async || {
                asset(
                    "text/javascript; charset=utf-8",
                    include_str!("../web/markdown.js"),
                )
            }),
        )
        .route(
            "/style.css",
            get(async || asset("text/css; charset=utf-8", include_str!("../web/style.css"))),
        )
        .route("/api/chat", post(chat))
        .route("/api/approve", post(approve))
        .route("/api/info", get(info))
        .route("/api/history", get(history))
        .route("/api/tasks", get(tasks))
        .route("/api/memory", get(memory))
        .route("/api/traces", get(traces))
        .layer(middleware::from_fn(local_only))
        .with_state(App {
            cockpit,
            chats: Chats::default(),
        })
}

#[derive(Clone, FromRef)]
struct App {
    cockpit: Cockpit,
    chats: Chats,
}

/// The sessions with a chat under way: one each. Plan mode belongs to the
/// session and changes at once, so a second chat would switch it under the
/// first, and let tools run whose plan was refused.
#[derive(Clone, Default)]
struct Chats(Arc<Mutex<HashSet<String>>>);

impl Chats {
    /// Marks `session` busy until the result is dropped; `None` when it is.
    fn begin(&self, session: &str) -> Option<Chat> {
        let mut busy = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        busy.insert(session.to_owned()).then(|| Chat {
            chats: self.clone(),
            session: session.to_owned(),
        })
    }
}

struct Chat {
    chats: Chats,
    session: String,
}

impl Drop for Chat {
    fn drop(&mut self) {
        let mut busy = self.chats.0.lock().unwrap_or_else(PoisonError::into_inner);
        busy.remove(&self.session);
    }
}

fn asset(mime: &'static str, body: &'static str) -> impl IntoResponse {
    let headers = [
        (header::CONTENT_TYPE, mime),
        (header::CONTENT_SECURITY_POLICY, POLICY),
        (header::CACHE_CONTROL, "no-cache"),
    ];
    (headers, body)
}

/// Refuses requests another site's page sends through the user's browser:
/// its own name pointed at this machine (DNS rebinding), or a cross-origin
/// call.
async fn local_only(request: Request, next: Next) -> Response {
    if is_local(request.headers()) {
        next.run(request).await
    } else {
        (StatusCode::FORBIDDEN, "local requests only").into_response()
    }
}

fn is_local(headers: &HeaderMap) -> bool {
    let text = |name: HeaderName| headers.get(name).map(|value| value.to_str());
    let Some(Ok(host)) = text(header::HOST) else {
        return false;
    };
    let named = host
        .parse::<Uri>()
        .is_ok_and(|uri| matches!(uri.host(), Some("localhost" | "127.0.0.1" | "[::1]")));
    let same_origin = match text(header::ORIGIN) {
        None => true,
        Some(origin) => origin.is_ok_and(|o| o.strip_prefix("http://") == Some(host)),
    };
    named && same_origin
}

/// An error as the page reads it.
struct Failure(StatusCode, String);

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        (self.0, Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

/// A store failed. What it says stays in the log.
fn internal(err: &(dyn std::error::Error + 'static)) -> Failure {
    tracing::error!(error = err, "demo: request failed");
    Failure(
        StatusCode::INTERNAL_SERVER_ERROR,
        "the server could not answer; see its log".to_owned(),
    )
}

/// The key of a conversation: what `crypto.randomUUID()` gives.
#[derive(Deserialize)]
#[serde(try_from = "String")]
struct SessionId(String);

impl TryFrom<String> for SessionId {
    type Error = &'static str;

    fn try_from(id: String) -> Result<Self, Self::Error> {
        let plain = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
        if (8..=64).contains(&id.len()) && id.bytes().all(plain) {
            Ok(Self(id))
        } else {
            Err("a session ID is 8 to 64 letters, digits and dashes")
        }
    }
}

#[derive(Deserialize)]
struct Of {
    session_id: SessionId,
}

#[derive(Deserialize)]
struct ChatRequest {
    session_id: SessionId,
    message: String,
    /// Have the plan approved before any tool runs.
    #[serde(default)]
    plan_mode: bool,
}

async fn chat(
    State(cockpit): State<Cockpit>,
    State(chats): State<Chats>,
    Json(request): Json<ChatRequest>,
) -> Result<Response, Failure> {
    let session = request.session_id.0;
    let Some(chat) = chats.begin(&session) else {
        return Err(Failure(
            StatusCode::CONFLICT,
            "this session is answering already, perhaps in another tab".to_owned(),
        ));
    };
    cockpit.agent.set_plan_mode(&session, request.plan_mode);
    let prompts = cockpit.prompts.watch(&session);
    let run = cockpit.agent.run(session, Message::user(request.message));
    Ok(Sse::new(frames(run, prompts, chat))
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// The run's events, and the open questions whenever they change. The run
/// is driven by this stream alone: a browser that goes away drops it, which
/// cancels the run, withdraws its question and frees the session.
fn frames(
    run: RunStream,
    prompts: watch::Receiver<Open>,
    chat: Chat,
) -> impl Stream<Item = Result<Frame, Infallible>> {
    let state = (run, prompts, chat);
    stream::unfold(state, |(mut run, mut prompts, chat)| async move {
        let frame = tokio::select! {
            biased;
            // The sender lives as long as this receiver.
            Ok(()) = prompts.changed() => {
                let open = prompts.borrow_and_update().clone();
                frame(&serde_json::json!({ "type": "prompts", "payload": &*open }))
            }
            event = run.next() => frame(&event?),
        };
        Some((Ok(frame), (run, prompts, chat)))
    })
}

fn frame(event: &impl Serialize) -> Frame {
    Frame::default().json_data(event).unwrap_or_else(|err| {
        // Events are plain data: this cannot happen.
        tracing::error!(error = %err, "demo: an event did not serialize");
        Frame::default().comment("unserializable event")
    })
}

#[derive(Deserialize)]
struct Answer {
    session_id: SessionId,
    id: u64,
    approved: bool,
}

async fn approve(
    State(cockpit): State<Cockpit>,
    Json(answer): Json<Answer>,
) -> Result<StatusCode, Failure> {
    let decision = Decision::from_approved(answer.approved);
    if cockpit
        .prompts
        .answer(&answer.session_id.0, answer.id, decision)
    {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(Failure(
            StatusCode::NOT_FOUND,
            "that question is no longer open".to_owned(),
        ))
    }
}

#[derive(Serialize)]
struct ToolInfo<'a> {
    name: &'a str,
    description: &'a str,
    needs_approval: bool,
}

async fn info(State(cockpit): State<Cockpit>) -> Response {
    let tools: Vec<ToolInfo<'_>> = cockpit
        .tools
        .iter()
        .map(|tool| {
            let tool = tool.descriptor();
            ToolInfo {
                name: &tool.name,
                description: &tool.description,
                needs_approval: tool.requires_confirmation,
            }
        })
        .collect();
    let info = serde_json::json!({
        "name": "suada",
        "version": env!("CARGO_PKG_VERSION"),
        "model": cockpit.model,
        "tools": tools,
    });
    Json(info).into_response()
}

#[derive(Serialize)]
struct Said {
    role: Role,
    text: String,
    /// Said on the way to a tool call: not the answer.
    aside: bool,
}

async fn history(
    State(cockpit): State<Cockpit>,
    Query(of): Query<Of>,
) -> Result<Json<Vec<Said>>, Failure> {
    let history = cockpit.agent.sessions().history(&of.session_id.0).await;
    let said = history
        .map_err(|err| internal(&err))?
        .into_iter()
        .filter(|m| matches!(m.role, Role::User | Role::Assistant) && !m.content.is_empty())
        .map(|m| Said {
            role: m.role,
            aside: !m.tool_calls.is_empty(),
            text: m.content,
        })
        .collect();
    Ok(Json(said))
}

async fn tasks(
    State(cockpit): State<Cockpit>,
    Query(of): Query<Of>,
) -> Result<Json<Vec<TaskListItem>>, Failure> {
    let tasks = cockpit.tasks.list(&of.session_id.0).await;
    Ok(Json(tasks.map_err(|err| internal(&err))?))
}

#[derive(Serialize)]
struct Fact {
    key: String,
    value: String,
}

async fn memory(
    State(cockpit): State<Cockpit>,
    Query(of): Query<Of>,
) -> Result<Json<Vec<Fact>>, Failure> {
    let notes = cockpit
        .notes
        .list(&of.session_id.0, &NoteQuery::default())
        .await
        .map_err(|err| internal(&err))?;
    let facts = notes.into_iter().map(|note| Fact {
        key: note.key,
        value: note.content,
    });
    Ok(Json(facts.collect()))
}

async fn traces(State(cockpit): State<Cockpit>, Query(of): Query<Of>) -> Json<Vec<Span>> {
    Json(cockpit.traces.of(&of.session_id.0))
}
