//! Behavior profiles: what a model learns about a session's user over its
//! runs, merged into one paragraph the agent's requests carry.

use std::collections::HashSet;
use std::fmt::{self, Write as _};
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::{FutureExt as _, StreamExt as _};
use suada_core::{
    BehaviorProfile, Delta, GenerateRequest, IncompleteKind, LlmError, LlmProvider, Message, Role,
    SessionError, SessionManager, TokenUsage,
};
use tracing::{Instrument as _, Span};

use crate::memory::Background;
use crate::spans::{self, Failure, ModelCall};
use crate::text;

/// The most characters of one message a summary reads (Go: 300 bytes).
const MESSAGE_CHARS: usize = 300;

/// How many times a summary looks again for messages that came due while
/// it ran, so a run that saved meanwhile is not left for the next one.
const PASSES: usize = 2;

/// Learns about a session's user in the background and keeps what it
/// learned as the session's [`BehaviorProfile`]: their style, technical
/// depth, interests and the answers they prefer, one paragraph merged
/// across runs. Set it with
/// [`AgentBuilder::profile_summarizer`](crate::AgentBuilder::profile_summarizer).
///
/// Once a session's history reaches 20 messages, and then every 10 new
/// ones (see [`with_schedule`](Self::with_schedule)), a run that saved it
/// starts a summary: the model reads the messages the profile has not
/// read (the newest 100 at most), with the profile so far, and writes the
/// merged profile, which the store keeps at once. A cheap, fast model
/// does: the call is short and off the run's path. One summary runs per
/// session at a time; one that fails or times out is tried again by the
/// session's next run.
///
/// ```
/// use std::sync::Arc;
/// use suada_agent::{Agent, ProfileSummarizer};
/// use suada_history::InMemorySessions;
/// use suada_llm::fake::ScriptedProvider;
///
/// let cheap = Arc::new(ScriptedProvider::new([]));
/// let agent = Agent::builder(Arc::new(ScriptedProvider::new([])), Arc::new(InMemorySessions::new()))
///     .profile_summarizer(ProfileSummarizer::new(cheap))
///     .build();
/// # drop(agent);
/// ```
pub struct ProfileSummarizer {
    llm: Arc<dyn LlmProvider>,
    prompt: Option<String>,
    first_at: NonZeroUsize,
    every: NonZeroUsize,
    max_messages: NonZeroUsize,
    max_tokens: NonZeroU32,
    timeout: Duration,
    /// The sessions a summary runs for: one at a time each, so two never
    /// merge into the same old profile and one overwrites the other.
    running: Mutex<HashSet<String>>,
    /// Set once a store without profiles has been reported.
    warned_unsupported: AtomicBool,
}

impl ProfileSummarizer {
    /// A summarizer on `llm` with Go's schedule (20 messages, then every
    /// 10), prompt and 200-token reply; a summary reads the newest 100
    /// messages at most and gets 60 seconds.
    pub fn new(llm: Arc<dyn LlmProvider>) -> Self {
        Self {
            llm,
            prompt: None,
            first_at: NonZeroUsize::MIN.saturating_add(19),
            every: NonZeroUsize::MIN.saturating_add(9),
            max_messages: NonZeroUsize::MIN.saturating_add(99),
            max_tokens: NonZeroU32::MIN.saturating_add(199),
            timeout: Duration::from_secs(60),
            running: Mutex::default(),
            warned_unsupported: AtomicBool::new(false),
        }
    }

    /// Replaces the system prompt of the summary call. It gets the profile
    /// so far (if any) and the new messages, and must answer with the
    /// merged profile alone.
    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    /// Summarizes a session once its history holds `first_at` messages,
    /// then whenever it holds `every` more than the profile has read.
    #[must_use]
    pub const fn with_schedule(mut self, first_at: NonZeroUsize, every: NonZeroUsize) -> Self {
        self.first_at = first_at;
        self.every = every;
        self
    }

    /// Caps the messages one summary reads to the newest `max`, so a long
    /// session met for the first time (an agent given a summarizer later,
    /// a profile Go wrote, which records nothing read) stays one short
    /// call. Go reads them all.
    #[must_use]
    pub const fn with_max_messages(mut self, max: NonZeroUsize) -> Self {
        self.max_messages = max;
        self
    }

    /// Caps the summary call's reply; a reply cut by the cap is kept.
    #[must_use]
    pub const fn with_max_tokens(mut self, tokens: NonZeroU32) -> Self {
        self.max_tokens = tokens;
        self
    }

    /// Bounds a summary call in the background, so a model that stops
    /// answering cannot hold [`Agent::shutdown`](crate::Agent::shutdown).
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The messages the next summary reads from a history of `len`
    /// messages whose profile has read `covered`, if one is due: those
    /// not read, the newest [`max_messages`](Self::with_max_messages) at
    /// most.
    ///
    /// A history cut below what the profile read (a regenerate) waits
    /// until it holds `every` more than that again, as in Go. A store that
    /// trims its oldest messages to a fixed length never grows past what
    /// was read, so its sessions get no summary after the first.
    #[must_use]
    pub fn pending(&self, len: usize, covered: usize) -> Option<Range<usize>> {
        let due = len >= self.first_at.get()
            && len
                .checked_sub(covered)
                .is_some_and(|new| new >= self.every.get());
        let start = covered.max(len.saturating_sub(self.max_messages.get()));
        due.then_some(start..len)
    }

    /// Merges what `messages` show of the user into `previous`, returning
    /// the new profile; `None` when there is nothing to read (no message
    /// but system ones) or the model wrote nothing, so the profile stays.
    ///
    /// # Errors
    ///
    /// The model call's error.
    pub async fn summarize(
        &self,
        messages: &[Message],
        previous: Option<&str>,
    ) -> Result<Option<String>, LlmError> {
        let Some(user) = request_text(messages, previous) else {
            return Ok(None);
        };
        let prompt = self.prompt.as_deref().unwrap_or(text::PROFILE_PROMPT);
        let messages = [Message::system(prompt), Message::user(user)];
        let request = GenerateRequest::new(&messages).with_max_tokens(self.max_tokens);
        let call = ModelCall {
            source: Some("profile"),
            ..ModelCall::default()
        };
        let span = call.open(&Span::current(), &*self.llm, &request);
        let mut usage = TokenUsage::default();
        let work = self.write(&request, &mut usage).instrument(span.clone());
        let reply = work.await;
        call.end(
            span,
            usage,
            reply.as_ref().err().map(|e| || Failure::of_call(e)),
        );
        let reply = reply?;
        let reply = reply.trim();
        Ok((!reply.is_empty()).then(|| reply.to_owned()))
    }

    /// The text `request` asks for, adding what it uses to `usage`.
    async fn write(
        &self,
        request: &GenerateRequest<'_>,
        usage: &mut TokenUsage,
    ) -> Result<String, LlmError> {
        let mut stream = self.llm.stream(request);
        let mut reply = String::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(Delta::Text(text)) => reply.push_str(&text),
                Ok(Delta::Usage(u)) => *usage += u,
                Ok(_) => {}
                // Cut by the cap: kept, as in Go.
                Err(LlmError::Incomplete {
                    kind: IncompleteKind::Truncated,
                    ..
                }) if !reply.is_empty() => break,
                Err(err) => return Err(err),
            }
        }
        Ok(reply)
    }

    /// Claims the summary of `key`, if none runs.
    fn claim(self: &Arc<Self>, key: &str) -> Option<Claim> {
        let mut running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        running.insert(key.to_owned()).then(|| Claim {
            summarizer: Arc::clone(self),
            key: key.to_owned(),
        })
    }

    /// Reports a store without profiles, once per summarizer rather than
    /// once per run.
    pub(crate) fn warn_unsupported(&self) {
        if !self.warned_unsupported.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "agent: the session store keeps no behavior profiles; the profile summarizer does nothing"
            );
        }
    }
}

impl fmt::Debug for ProfileSummarizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the provider is a trait object.
        f.debug_struct("ProfileSummarizer")
            .field("custom_prompt", &self.prompt.is_some())
            .field("first_at", &self.first_at)
            .field("every", &self.every)
            .field("max_messages", &self.max_messages)
            .field("max_tokens", &self.max_tokens)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// The user message of a summary (Go's): the profile so far, then the
/// messages, system ones left out, each cut at [`MESSAGE_CHARS`]. `None`
/// when no message is left.
fn request_text(messages: &[Message], previous: Option<&str>) -> Option<String> {
    let mut read = messages
        .iter()
        .filter(|m| m.role != Role::System)
        .peekable();
    read.peek()?;
    let mut out = String::new();
    // Writing to a String cannot fail.
    if let Some(previous) = previous.filter(|p| !p.is_empty()) {
        let _ = write!(out, "EXISTING PROFILE:\n{previous}\n\n");
    }
    out.push_str("NEW MESSAGES TO ANALYZE:\n");
    for m in read {
        let role = match m.role {
            Role::Assistant => "AI",
            Role::Tool => "TOOL",
            _ => "USER",
        };
        let _ = write!(out, "[{role}]: ");
        // Cut on a character boundary; Go cuts bytes and can split one.
        match m.content.char_indices().nth(MESSAGE_CHARS) {
            Some((cut, _)) => {
                out.push_str(m.content.get(..cut).unwrap_or_default());
                out.push_str("...");
            }
            None => out.push_str(&m.content),
        }
        out.push('\n');
    }
    Some(out)
}

/// The text a profile adds to the system prompt (Go's).
pub(crate) fn prompt_block(profile: &BehaviorProfile) -> String {
    format!("{}{}", text::PROFILE_HEADER, profile.text)
}

/// Whether `err` says the store keeps no profiles.
pub(crate) const fn is_unsupported(err: &SessionError) -> bool {
    matches!(err, SessionError::Unsupported { .. })
}

/// A session's summary running; dropping it lets the next one start.
struct Claim {
    summarizer: Arc<ProfileSummarizer>,
    key: String,
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut running = self
            .summarizer
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        running.remove(&self.key);
    }
}

/// What a background summary needs from the run that starts it.
pub(crate) struct Job<'r> {
    pub(crate) summarizer: &'r Arc<ProfileSummarizer>,
    pub(crate) sessions: &'r Arc<dyn SessionManager>,
    pub(crate) session_key: &'r str,
    /// How many messages the run's last save stored.
    pub(crate) saved: usize,
    /// How many the profile had read when the run started.
    pub(crate) covered: usize,
}

impl Job<'_> {
    /// Starts the summary in the background, if one is due and none runs
    /// for the session. Needs a tokio runtime; without one it is skipped
    /// with a warning.
    pub(crate) fn fire(self, background: &Background, run: &Span) {
        let key = self.session_key;
        if self.summarizer.pending(self.saved, self.covered).is_none() {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                session_key = key,
                "agent: no tokio runtime; behavior profile skipped"
            );
            return;
        };
        let Some(claim) = self.summarizer.claim(key) else {
            return;
        };
        let span = spans::background_profile(run, key);
        let sessions = Arc::clone(self.sessions);
        let job = async move {
            // A panicking provider or store fails this summary, not the
            // runtime's worker; the claim is dropped either way.
            let work = AssertUnwindSafe(async { summarize(&claim, &*sessions).await });
            match work.catch_unwind().await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => tracing::warn!(
                    session_key = claim.key,
                    error = &*err as &dyn std::error::Error,
                    "agent: behavior profile failed"
                ),
                Err(_) => {
                    tracing::warn!(session_key = claim.key, "agent: behavior profile panicked");
                }
            }
        };
        background.spawn(job.instrument(span), &runtime);
    }
}

/// Reads the session's history and profile afresh (a run may have saved
/// since), and stores the merged profile while a summary is due: once,
/// and once more for messages a run saved meanwhile.
async fn summarize(claim: &Claim, sessions: &dyn SessionManager) -> Result<(), BoxError> {
    let key = claim.key.as_str();
    let summarizer = &claim.summarizer;
    for _ in 0..PASSES {
        let history = sessions.history(key).await?;
        let profile = sessions.profile(key).await?;
        let covered = profile.as_ref().map_or(0, |p| p.covered);
        let Some(range) = summarizer.pending(history.len(), covered) else {
            return Ok(());
        };
        let previous = profile.map(|p| p.text);
        let read = history.get(range).unwrap_or_default();
        let call = summarizer.summarize(read, previous.as_deref());
        let merged = tokio::time::timeout(summarizer.timeout, call)
            .await
            .map_err(|_| "the summary call timed out")??;
        // Nothing new learned: the profile stays, marked as having read on
        // (a store keeps no empty profile, so a first summary that learned
        // nothing is tried again).
        let Some(text) = merged.or(previous) else {
            return Ok(());
        };
        let updated = BehaviorProfile::new(text, history.len());
        sessions.save_profile(key, &updated).await?;
    }
    Ok(())
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[cfg(test)]
mod tests;
