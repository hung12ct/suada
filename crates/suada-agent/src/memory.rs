//! Cross-session memory in the loop: notes loaded at run start and merged
//! into every request's system prompt ([`MemoryConfig`], [`MemoryScope`]),
//! and the [`Consolidator`] that distills finished runs into notes.

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::num::{NonZeroU32, NonZeroUsize};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use futures_util::FutureExt as _;
use serde::Deserialize;
use suada_core::event::{ErrorEvent, Event, MemoryConsolidatedEvent, MemoryLoadedEvent};
use suada_core::memory::{NOTES_HEADER, Note, NoteQuery, NoteStore, format_notes};
use suada_core::{LlmProvider, Message, Role, SessionManager, TokenUsage};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::{Instrument as _, Span};

use crate::error::AgentError;
use crate::hooks::{EventHook, observe};
use crate::spans::{self, Failure};
use crate::structured::{TypedRequest, generate_typed};

/// Four bytes of text a token, as the loop estimates elsewhere.
const CHARS_PER_TOKEN: usize = 4;

/// How many notes a run loads; see
/// [`AgentBuilder::memory`](crate::AgentBuilder::memory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryConfig {
    /// The most notes read from the store. Default 50.
    pub max_notes: NonZeroUsize,
    /// The estimated tokens the notes may add to each request, heading
    /// included; notes past it are left out, the most recent kept.
    /// Default 500.
    pub token_budget: NonZeroU32,
}

impl MemoryConfig {
    /// Go's defaults: 50 notes, 500 tokens.
    pub const fn new() -> Self {
        Self {
            max_notes: NonZeroUsize::MIN.saturating_add(49),
            token_budget: NonZeroU32::MIN.saturating_add(499),
        }
    }

    /// Sets the most notes read.
    #[must_use]
    pub const fn with_max_notes(mut self, notes: NonZeroUsize) -> Self {
        self.max_notes = notes;
        self
    }

    /// Sets the token budget.
    #[must_use]
    pub const fn with_token_budget(mut self, tokens: NonZeroU32) -> Self {
        self.token_budget = tokens;
        self
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Maps a session key to the memory scope its runs read and consolidate
/// into. Without one, the scope is the session key: each conversation
/// remembers only itself. Set one to share memory across a user's
/// sessions; return `None` to leave memory alone for a session (an
/// anonymous one, say): nothing is loaded or consolidated.
///
/// Any `Fn(&str) -> Option<String>` is a scope:
///
/// ```
/// # use std::sync::Arc;
/// # use suada_agent::{Agent, MemoryConfig};
/// # use suada_history::InMemorySessions;
/// # use suada_llm::fake::ScriptedProvider;
/// # use suada_memory::InMemoryNotes;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// # let sessions = Arc::new(InMemorySessions::new());
/// // Session keys look like "user:42/chat:7".
/// let agent = Agent::builder(llm, sessions)
///     .memory(Arc::new(InMemoryNotes::new()), MemoryConfig::new())
///     .memory_scope(|key: &str| key.split_once('/').map(|(user, _)| user.to_owned()))
///     .build();
/// ```
pub trait MemoryScope: Send + Sync {
    /// The scope of `session_key`, or `None` for no memory.
    fn scope(&self, session_key: &str) -> Option<String>;
}

impl<F> MemoryScope for F
where
    F: Fn(&str) -> Option<String> + Send + Sync,
{
    fn scope(&self, session_key: &str) -> Option<String> {
        self(session_key)
    }
}

impl<T: MemoryScope + ?Sized> MemoryScope for Arc<T> {
    fn scope(&self, session_key: &str) -> Option<String> {
        (**self).scope(session_key)
    }
}

/// The notes a run loaded.
pub(crate) struct Loaded {
    /// The rendered block, merged into each request's system prompt;
    /// empty when there are no notes.
    pub(crate) block: String,
    /// The event announcing them.
    pub(crate) event: MemoryLoadedEvent,
}

/// Where a run reads its notes.
pub(crate) struct Memory {
    pub(crate) store: Arc<dyn NoteStore>,
    pub(crate) config: MemoryConfig,
}

impl Memory {
    /// Reads `scope`'s notes, within the configured count and token
    /// budget. A store that fails loads nothing; the run goes on, as in
    /// Go, and the event reports no notes.
    pub(crate) async fn load(&self, scope: String) -> Loaded {
        let query = NoteQuery {
            limit: Some(self.config.max_notes),
            ..NoteQuery::default()
        };
        let notes = match self.store.list(&scope, &query).await {
            Ok(notes) => notes,
            Err(err) => {
                tracing::warn!(scope, error = %err, "agent: memory notes could not be read");
                Vec::new()
            }
        };
        let kept = within_budget(&notes, self.config.token_budget);
        let block = format_notes(kept);
        let estimated_tokens = (block.len() / CHARS_PER_TOKEN) as u64;
        Loaded {
            event: MemoryLoadedEvent {
                scope,
                note_count: kept.len(),
                estimated_tokens,
            },
            block,
        }
    }
}

impl fmt::Debug for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the store is a trait object.
        f.debug_struct("Memory")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// The longest prefix of `notes` whose rendering fits `tokens`, heading
/// included (Go's `trimToTokenBudget`): none if even the heading does not
/// fit.
fn within_budget(notes: &[Note], tokens: NonZeroU32) -> &[Note] {
    let budget = (tokens.get() as usize).saturating_mul(CHARS_PER_TOKEN);
    let Some(mut left) = budget.checked_sub(NOTES_HEADER.len()).filter(|&l| l > 0) else {
        return &[];
    };
    for (i, note) in notes.iter().enumerate() {
        if note.content.is_empty() {
            continue;
        }
        // "- " + content + "\n"
        let cost = note.content.len() + 3;
        if cost > left {
            return notes.get(..i).unwrap_or_default();
        }
        left -= cost;
    }
    notes
}

/// When the agent consolidates after a run; see
/// [`Consolidator::with_fire_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FirePolicy {
    /// Never after a run: call [`Consolidator::consolidate`] yourself, from
    /// a nightly job or a logout hook.
    Manual,
    /// After a run, at most once per `min_interval` and once every `runs`
    /// runs per scope; both must allow. A scope's first run always
    /// consolidates.
    Throttled {
        /// The least time between two consolidations of a scope.
        min_interval: Duration,
        /// Runs a scope completes between two consolidations; 1 for every
        /// run the interval allows.
        runs: NonZeroU32,
    },
}

impl Default for FirePolicy {
    /// Go's default: at most every 10 minutes per scope.
    fn default() -> Self {
        Self::Throttled {
            min_interval: Duration::from_secs(600),
            runs: NonZeroU32::MIN,
        }
    }
}

/// The scope count from which [`Consolidator::should_fire`] prunes
/// stale entries, at each power of two.
const PRUNE_AT: usize = 1024;

/// When a scope last consolidated, and the runs since.
#[derive(Debug)]
struct Fired {
    at: Instant,
    runs: u32,
}

/// A consolidation that failed; the scope's notes are unchanged.
#[derive(Debug, thiserror::Error)]
#[error("agent: memory consolidation failed")]
#[non_exhaustive]
pub struct ConsolidateError {
    /// The scope's note count before, 0 when it could not be listed.
    pub before: usize,
    /// What failed (boxed: an `AgentError` is large).
    #[source]
    pub source: Box<AgentError>,
}

/// The notes a consolidation curated.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Consolidation {
    /// Notes the scope held before.
    pub before: usize,
    /// Notes it holds now.
    pub after: usize,
    /// What the model call used; zero when the transcript was too short
    /// to consolidate.
    pub usage: TokenUsage,
}

/// Distills a session's transcript into memory notes, merged with what
/// the scope already holds in one model call, and stores the curated set
/// whole with [`NoteStore::replace_all`]: duplicates merge, contradicted
/// notes drop, and the scope never holds more than
/// [`with_max_notes`](Self::with_max_notes). Set it with
/// [`AgentBuilder::memory_consolidator`](crate::AgentBuilder::memory_consolidator)
/// to run after runs (see [`FirePolicy`]), or call
/// [`consolidate`](Self::consolidate) yourself.
///
/// ```
/// # use std::sync::Arc;
/// # use suada_agent::{Consolidator, FirePolicy};
/// # use suada_llm::fake::ScriptedProvider;
/// # use suada_memory::InMemoryNotes;
/// # let llm = Arc::new(ScriptedProvider::new([]));
/// let consolidator = Consolidator::new(llm, Arc::new(InMemoryNotes::new()))
///     .with_fire_policy(FirePolicy::Manual);
/// ```
pub struct Consolidator {
    llm: Arc<dyn LlmProvider>,
    store: Arc<dyn NoteStore>,
    prompt: Option<String>,
    max_notes: NonZeroUsize,
    min_messages: NonZeroUsize,
    policy: FirePolicy,
    /// Per scope; an entry is a few words, and one exists per scope that
    /// ever consolidated, as in Go.
    fired: Mutex<HashMap<String, Fired>>,
}

// The model's answer: the curated notes. Comments here, not doc comments:
// a doc comment would ride in the schema as a description. The schema
// (from `Shape`) requires every field and refuses others, as Go's does
// (strict modes need that); decoding is as lenient as Go's, for providers
// that do not enforce it: extra fields are ignored, missing tags and null
// notes are empty.
#[derive(Deserialize)]
struct Curated {
    #[serde(default, deserialize_with = "null_as_empty")]
    notes: Vec<CuratedNote>,
}

#[derive(Deserialize)]
struct CuratedNote {
    key: String,
    content: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    tags: Vec<String>,
}

impl schemars::JsonSchema for Curated {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        shape::Curated::schema_name()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        shape::Curated::json_schema(generator)
    }
}

/// The schema the consolidator asks for: strict, unlike the decoding.
/// Never built: only its schema is used.
#[expect(dead_code, reason = "a schema shape, never constructed")]
mod shape {
    #[derive(schemars::JsonSchema)]
    #[schemars(deny_unknown_fields)]
    pub(super) struct Curated {
        notes: Vec<CuratedNote>,
    }

    #[derive(schemars::JsonSchema)]
    #[schemars(deny_unknown_fields)]
    struct CuratedNote {
        key: String,
        content: String,
        tags: Vec<String>,
    }
}

/// Reads `null` as an empty list, as Go decodes a nil slice.
fn null_as_empty<'de, D, T>(de: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(de)?.unwrap_or_default())
}

impl Consolidator {
    /// A consolidator that asks `llm` and stores into `store` (the store
    /// the agent's [memory](crate::AgentBuilder::memory) reads, in
    /// practice), with Go's prompt and defaults: at most 30 notes, a
    /// transcript of at least 6 messages besides system ones, and
    /// [`FirePolicy::default`].
    pub fn new(llm: Arc<dyn LlmProvider>, store: Arc<dyn NoteStore>) -> Self {
        Self {
            llm,
            store,
            prompt: None,
            max_notes: NonZeroUsize::MIN.saturating_add(29),
            min_messages: NonZeroUsize::MIN.saturating_add(5),
            policy: FirePolicy::default(),
            fired: Mutex::default(),
        }
    }

    /// Replaces the instruction; `{MAX_NOTES}` in it is replaced by the
    /// note cap.
    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    /// Caps the curated notes.
    #[must_use]
    pub const fn with_max_notes(mut self, notes: NonZeroUsize) -> Self {
        self.max_notes = notes;
        self
    }

    /// Skips transcripts with fewer messages than this, system messages
    /// aside: a short exchange rarely holds anything worth a model call.
    #[must_use]
    pub const fn with_min_messages(mut self, messages: NonZeroUsize) -> Self {
        self.min_messages = messages;
        self
    }

    /// Sets when the agent consolidates after a run.
    #[must_use]
    pub const fn with_fire_policy(mut self, policy: FirePolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Merges what `transcript` teaches into `scope`'s notes and stores the
    /// curated set. A transcript shorter than the
    /// [minimum](Self::with_min_messages) changes nothing. Duplicate keys
    /// and notes without a key or content in the model's answer are
    /// dropped; the first [`with_max_notes`](Self::with_max_notes) are
    /// kept, in the model's order, which is the order later runs read.
    ///
    /// # Errors
    ///
    /// [`ConsolidateError`], carrying the note count before, when the
    /// store fails ([`AgentError::Memory`]) or the model call fails or its
    /// answer does not decode (asked again once; the errors of
    /// [`generate_typed`](crate::generate_typed)). The stored notes are
    /// then unchanged.
    pub async fn consolidate(
        &self,
        scope: &str,
        transcript: &[Message],
    ) -> Result<Consolidation, ConsolidateError> {
        let span = spans::consolidation(scope);
        let work = self.consolidate_in(&span, scope, transcript);
        let result = work.instrument(span.clone()).await;
        if let Err(err) = &result {
            spans::fail(&span, || Failure::of_run(&err.source));
        }
        result
    }

    /// [`consolidate`](Self::consolidate), recording a success into `span`;
    /// the caller records a failure, which may be one this never sees.
    async fn consolidate_in(
        &self,
        span: &Span,
        scope: &str,
        transcript: &[Message],
    ) -> Result<Consolidation, ConsolidateError> {
        let said = transcript.iter().filter(|m| m.role != Role::System).count();
        let all = NoteQuery::default();
        let listed = self.store.list(scope, &all).await;
        if said < self.min_messages.get() {
            // Nothing to learn: a store that cannot list is no failure
            // here (Go ignores the error on this path too).
            let before = listed.map_or_else(
                |err| {
                    tracing::warn!(scope, error = %err, "agent: memory notes not listed");
                    0
                },
                |notes| notes.len(),
            );
            spans::notes_before(span, before);
            spans::end_consolidation(span, "skipped", before);
            return Ok(Consolidation {
                before,
                after: before,
                usage: TokenUsage::default(),
            });
        }
        let existing = listed.map_err(|err| ConsolidateError {
            before: 0,
            source: Box::new(AgentError::Memory(err)),
        })?;
        let before = existing.len();
        spans::notes_before(span, before);
        let failed = |source| ConsolidateError {
            before,
            source: Box::new(source),
        };
        let prompt = self
            .prompt
            .as_deref()
            .unwrap_or(DEFAULT_PROMPT)
            .replace("{MAX_NOTES}", &self.max_notes.to_string());
        let messages = [
            Message::system(prompt),
            Message::user(payload(&existing, transcript)),
        ];
        let request = TypedRequest::new(&messages)
            .with_name("consolidated_notes")
            .with_description("Curated full set of memory notes for the scope.");
        let curated = generate_typed::<Curated>(self.llm.as_ref(), request)
            .await
            .map_err(failed)?;
        let notes = self.curate(curated.value);
        let after = notes.len();
        self.store
            .replace_all(scope, notes)
            .await
            .map_err(|err| failed(AgentError::Memory(err)))?;
        spans::end_consolidation(span, "ok", after);
        Ok(Consolidation {
            before,
            after,
            usage: curated.usage,
        })
    }

    /// The model's notes, first of each key, without empty ones, capped.
    fn curate(&self, curated: Curated) -> Vec<Note> {
        let cap = self.max_notes.get();
        let mut notes: Vec<Note> = Vec::with_capacity(curated.notes.len().min(cap));
        for n in curated.notes {
            if notes.len() == cap {
                break;
            }
            if n.key.is_empty() || n.content.is_empty() || notes.iter().any(|m| m.key == n.key) {
                continue;
            }
            notes.push(Note::new(n.key, n.content).with_tags(n.tags));
        }
        notes
    }

    /// Whether a run that just ended on `scope` consolidates, per the
    /// policy; counts the run. Stamps the time at once, so a run ending
    /// while the last consolidation still runs does not start another.
    fn should_fire(&self, scope: &str) -> bool {
        let FirePolicy::Throttled { min_interval, runs } = self.policy else {
            return false;
        };
        let now = Instant::now();
        let mut fired = self.fired.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(last) = fired.get_mut(scope) else {
            // One entry per scope ever seen would grow without bound in a
            // long-lived multi-tenant agent. An entry whose interval has
            // passed, under a one-run policy, decides as no entry does.
            if runs.get() == 1 && fired.len() >= PRUNE_AT && fired.len().is_power_of_two() {
                fired.retain(|_, f| now.duration_since(f.at) < min_interval);
            }
            fired.insert(scope.to_owned(), Fired { at: now, runs: 0 });
            return true;
        };
        last.runs = last.runs.saturating_add(1);
        if now.duration_since(last.at) < min_interval || last.runs < runs.get() {
            return false;
        }
        *last = Fired { at: now, runs: 0 };
        true
    }
}

impl fmt::Debug for Consolidator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the provider and store are trait objects.
        f.debug_struct("Consolidator")
            .field("custom_prompt", &self.prompt.is_some())
            .field("max_notes", &self.max_notes)
            .field("min_messages", &self.min_messages)
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

/// Work that outlives the run that started it: an agent's consolidations
/// and behavior profiles, or the tasks of
/// [`AsyncTasks`](crate::AsyncTasks). For an agent,
/// [`Agent::shutdown`](crate::Agent::shutdown) waits for them, and
/// dropping the agent cancels those still running.
pub(crate) struct Background {
    tracker: TaskTracker,
    /// Made by the first consolidation: an agent without one never
    /// allocates it, nor locks it when dropped.
    cancel: OnceLock<CancellationToken>,
}

impl Default for Background {
    fn default() -> Self {
        let tracker = TaskTracker::new();
        // Closed for good: `wait` then returns whenever nothing runs, and
        // spawning still works.
        tracker.close();
        Self {
            tracker,
            cancel: OnceLock::new(),
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        if let Some(cancel) = self.cancel.get() {
            cancel.cancel();
        }
    }
}

impl fmt::Debug for Background {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Background")
            .field("running", &self.tracker.len())
            .finish_non_exhaustive()
    }
}

impl Background {
    /// Waits until no background work runs.
    pub(crate) async fn idle(&self) {
        self.tracker.wait().await;
    }

    /// Runs `job` on `runtime`, tracked, until the owner is dropped.
    pub(crate) fn spawn<F>(&self, job: F, runtime: &tokio::runtime::Handle)
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let cancel = self.cancel.get_or_init(CancellationToken::new).clone();
        let job = async move {
            // A dropped agent reports nothing: nobody is left to hear it.
            cancel.run_until_cancelled(job).await;
        };
        self.tracker.spawn_on(job, runtime);
    }
}

/// What a background consolidation needs, owned: it outlives the run.
pub(crate) struct Job {
    pub(crate) consolidator: Arc<Consolidator>,
    pub(crate) sessions: Arc<dyn SessionManager>,
    pub(crate) hooks: Arc<[Box<dyn EventHook>]>,
    pub(crate) session_key: String,
    pub(crate) scope: String,
}

impl Job {
    /// Starts the consolidation of what `run` stored in the background,
    /// if its policy allows.
    /// Needs a tokio runtime; without one it is skipped with a warning.
    pub(crate) fn fire(self, background: &Background, run: &Span) {
        if matches!(self.consolidator.policy, FirePolicy::Manual) {
            return;
        }
        // Checked first, so a run without a runtime does not use up the
        // policy's interval.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                scope = self.scope,
                "agent: no tokio runtime; memory consolidation skipped"
            );
            return;
        };
        if !self.consolidator.should_fire(&self.scope) {
            return;
        }
        let span = spans::background_consolidation(run, &self.session_key, &self.scope);
        background.spawn(async move { self.run(&span).await }, &runtime);
    }

    /// Reads the transcript, consolidates and reports the outcome to the
    /// event hooks, possibly before the run's stream has delivered its
    /// last event.
    async fn run(self, span: &Span) {
        // A panicking provider or store fails this consolidation, not the
        // runtime's worker, and the hooks still hear of it: nobody joins
        // the task to see the panic.
        let work = AssertUnwindSafe(async {
            let transcript = self
                .sessions
                .history(&self.session_key)
                .await
                .map_err(|err| ConsolidateError {
                    before: 0,
                    source: Box::new(AgentError::LoadHistory(err)),
                })?;
            self.consolidator
                .consolidate_in(span, &self.scope, &transcript)
                .await
        });
        let outcome = work.catch_unwind().instrument(span.clone()).await;
        let mut event = MemoryConsolidatedEvent {
            scope: self.scope,
            ..MemoryConsolidatedEvent::default()
        };
        // The event quotes the error whole; the trace and the log do not
        // quote the model's reply (`spans::describe`).
        let failure = match outcome {
            Ok(Ok(done)) => {
                event.before = done.before;
                event.after = done.after;
                None
            }
            Ok(Err(err)) => {
                // `after` stays 0 with the error set, as in Go.
                event.before = err.before;
                event.error = Some(ErrorEvent::message_for(&err.source));
                Some(Failure::of_run(&err.source))
            }
            Err(_) => {
                event.error = Some(PANICKED.to_owned());
                Some(Failure::new("panic", PANICKED))
            }
        };
        if let Some(failure) = failure {
            span.in_scope(|| {
                tracing::warn!(
                    session_key = self.session_key,
                    scope = event.scope,
                    error = failure.text(),
                    "agent: memory consolidation failed"
                );
            });
            spans::fail(span, || failure);
        }
        observe(&self.hooks, &self.session_key, &Event::new(event));
    }
}

/// What the hooks are told of a consolidation that panicked.
const PANICKED: &str = "agent: memory consolidation panicked";

/// The user message of a consolidation: the scope's notes, then the
/// transcript (Go's `buildConsolidatorUserPayload`).
fn payload(existing: &[Note], transcript: &[Message]) -> String {
    let mut out = String::from("EXISTING NOTES:\n");
    if existing.is_empty() {
        out.push_str("(none — this is the first consolidation for this scope)\n");
    }
    for note in existing {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "- key={}: {}", note.key, note.content);
    }
    out.push_str("\nNEW TRANSCRIPT:\n");
    for m in transcript.iter().filter(|m| m.role != Role::System) {
        out.push_str(m.role.as_str());
        out.push_str(": ");
        out.push_str(&m.content);
        for call in &m.tool_calls {
            let _ = write!(out, "\n[tool_call {} {}]", call.name, call.arguments);
        }
        if m.is_error {
            out.push_str(" [error]");
        }
        out.push('\n');
    }
    out
}

/// Go's consolidator instruction.
const DEFAULT_PROMPT: &str = r#"You are a memory consolidator for an AI agent. You receive two inputs:

1. EXISTING notes from prior sessions with this user — they may be stale, duplicated, slightly worded differently, or contradicted by what happened in the new transcript.
2. NEW TRANSCRIPT from the latest session.

Your job is to produce the CURATED FULL SET of at most {MAX_NOTES} notes that should persist as memory for future sessions. The output replaces the existing notes entirely — anything you omit is forgotten.

Curation rules:
- DROP notes the transcript contradicts (e.g. "user prefers metric" but they explicitly asked for imperial in this transcript).
- MERGE notes that overlap (same fact, different wording → one note with the clearest phrasing).
- ADD new durable facts, preferences, corrections, or learned mistakes the transcript reveals.
- DROP notes that are session-specific or unlikely to apply again.
- Prefer fewer, denser, higher-signal notes over many overlapping ones.
- Use STABLE, descriptive keys ("jira.default_workspace", not "pref_2026_05_20"). Prefer to overwrite an existing key by reusing it rather than inventing a new one for the same fact.

Each note must be:
- A single self-contained fact, preference, correction, or learned mistake.
- Phrased in present tense, third person ("user prefers X", "the foo table uses column bar").
- Concrete (no "agent should be careful").
- Useful in a future session even without this transcript.

Respond as JSON matching the schema."#;

#[cfg(test)]
mod tests {
    use super::*;

    fn note(content: &str) -> Note {
        Note::new(content, content)
    }

    #[test]
    fn the_budget_keeps_the_longest_prefix_that_fits() {
        // 50 tokens = 200 bytes; the heading takes 145, leaving 55.
        assert_eq!(NOTES_HEADER.len(), 145);
        let tokens = NonZeroU32::new(50).unwrap();
        let a = "a".repeat(30); // costs 33, 22 left
        let b = "b".repeat(19); // costs 22, 0 left
        let c = "c"; // costs 4: does not fit
        let notes = [note(&a), note(""), note(&b), note(c)];
        assert_eq!(within_budget(&notes, tokens).len(), 3);
        // Even the heading does not fit 36 tokens (144 bytes), nor 145
        // bytes exactly (Go: `budget <= header` loads nothing).
        assert_eq!(within_budget(&notes, NonZeroU32::new(36).unwrap()).len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_policy_fires_first_then_waits_for_both_throttles() {
        let llm = Arc::new(suada_llm::fake::ScriptedProvider::new([]));
        let store = Arc::new(suada_memory::InMemoryNotes::new());
        let c = Consolidator::new(llm, store).with_fire_policy(FirePolicy::Throttled {
            min_interval: Duration::from_secs(60),
            runs: NonZeroU32::new(2).unwrap(),
        });
        assert!(c.should_fire("s"), "a scope's first run fires");
        assert!(!c.should_fire("s"), "1 run, too soon");
        tokio::time::advance(Duration::from_secs(61)).await;
        assert!(c.should_fire("s"), "2 runs and the interval passed");
        tokio::time::advance(Duration::from_secs(61)).await;
        assert!(!c.should_fire("s"), "the interval passed, but 1 run");
        assert!(c.should_fire("other"), "scopes are throttled apart");
        let manual = Consolidator::new(
            Arc::new(suada_llm::fake::ScriptedProvider::new([])),
            Arc::new(suada_memory::InMemoryNotes::new()),
        )
        .with_fire_policy(FirePolicy::Manual);
        assert!(!manual.should_fire("s"));
    }
}
