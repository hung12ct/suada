//! [`ToolCache`]: answers a repeated tool call with the earlier result.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use serde_json::value::RawValue;
use suada_core::BoxFuture;
use tokio::time::Instant;

use crate::error::ToolError;
use crate::middleware::Middleware;
use crate::tool::{Tool, ToolCx, ToolDescriptor, ToolOutput};

/// Middleware that keeps the results of [cacheable](ToolDescriptor::cacheable)
/// tools and answers the same call again without running the tool. Other
/// tools are left as they are.
///
/// Two calls are the same when they are of the same tool with the same JSON
/// arguments, whatever their key order, spacing or escapes. The same tool
/// means the same object, so two tools that only have a name in common, such
/// as one built for each customer, do not share results. To share them
/// between agents, layer the [`Registry`] once and build the agents from it:
/// middleware that each agent adds below the cache makes other objects. The
/// results of an object that is gone, and those whose time is up, are
/// dropped as others are stored. For a tool that takes a search
/// phrase, [`with_similar`](Self::with_similar) also accepts
/// a phrase that is nearly the same.
///
/// Errors, [degraded](ToolOutput::degraded) and [pending](ToolOutput::pending)
/// results are not kept. A result is shared by every session using the
/// cache, so mark a tool cacheable only if its answer does not depend on
/// who asks. Clones share one cache.
///
/// The least recently used results make room for new ones. The bound is
/// on the number of results, not their size. Two equal calls that run at
/// the same time both run the tool.
///
/// Give it to an agent with `AgentBuilder::tool_layer`, or layer a registry;
/// place it outside rate limits and timeouts, so a hit waits for neither.
/// Approvals are asked for before any layer runs, hit or not.
///
/// [`Registry`]: crate::Registry
///
/// ```
/// use std::num::NonZeroUsize;
/// use std::time::Duration;
///
/// use suada_tools::{Registry, ToolCache};
///
/// let cache = ToolCache::new(NonZeroUsize::MIN.saturating_add(255), Duration::from_secs(600))
///     .with_similar("web_search", "query");
/// let mut tools = Registry::builder();
/// // … register the tools, then:
/// tools.layer(&cache);
/// ```
#[derive(Clone)]
pub struct ToolCache {
    store: Arc<Store>,
    /// Tool name to the text field matched by similarity.
    similar: Arc<BTreeMap<String, String>>,
}

impl ToolCache {
    /// A cache of at most `capacity` results, each answering for `ttl`
    /// after it was stored.
    pub fn new(capacity: NonZeroUsize, ttl: Duration) -> Self {
        Self {
            store: Arc::new(Store {
                capacity: capacity.get(),
                ttl,
                state: Mutex::default(),
            }),
            similar: Arc::default(),
        }
    }

    /// Lets calls of `tool` share a result when the text in their top-level
    /// argument `field` is nearly the same and every other argument is
    /// equal.
    ///
    /// Texts are compared without case and outer spaces, by the three-letter
    /// sequences they share (a Jaccard index of at least 0.7), and must hold
    /// the same words with digits in the same order: "flights on May 12"
    /// never answers for "flights on May 13". A text over 128 characters is
    /// only matched exactly, and a call is compared with the 64 latest ones. Use it
    /// for searches, never for names or IDs, and only where the results of a
    /// close question will do: it reads letters, not meaning, so "hanoi to
    /// saigon" is like "saigon to hanoi", and "with a pool" like "without a
    /// pool", and a sign apart from its number ("> 5") is not seen.
    /// Clones made earlier, and tools already wrapped, are not affected.
    #[must_use]
    pub fn with_similar(mut self, tool: impl Into<String>, field: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.similar).insert(tool.into(), field.into());
        self
    }

    /// Forgets every result, those of calls still running included.
    pub fn clear(&self) {
        let mut state = self.store.lock();
        state.entries.clear();
        state.len = 0;
        state.cleared += 1;
    }
}

impl fmt::Debug for ToolCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the results are user data.
        f.debug_struct("ToolCache")
            .field("capacity", &self.store.capacity)
            .field("ttl", &self.store.ttl)
            .field("similar", &self.similar)
            .field("results", &self.store.lock().len)
            .finish()
    }
}

impl Middleware for ToolCache {
    fn wrap(&self, next: Arc<dyn Tool>) -> Arc<dyn Tool> {
        if !next.descriptor().cacheable {
            return next;
        }
        let similar = self.similar.get(&next.descriptor().name).cloned();
        Arc::new(CachedTool {
            id: format!("{:p}\0", Arc::as_ptr(&next).cast::<()>()),
            next,
            store: Arc::clone(&self.store),
            similar,
        })
    }
}

struct CachedTool {
    /// Names `next` among all tools alive: its address. Each entry holds a
    /// [`Weak`] to its tool, so the address is not used again meanwhile.
    id: String,
    next: Arc<dyn Tool>,
    store: Arc<Store>,
    /// The argument matched by similarity.
    similar: Option<String>,
}

impl Tool for CachedTool {
    fn descriptor(&self) -> &ToolDescriptor {
        self.next.descriptor()
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        cx: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let key = Key::new(&self.id, args, self.similar.as_deref());
            let cleared = match self.store.get(&key) {
                Ok(hit) => {
                    cx.report_progress("answered from the cache");
                    return Ok((*hit).clone());
                }
                Err(cleared) => cleared,
            };
            let output = self.next.call(args, cx).await?;
            if output.degraded.is_none() && !output.pending {
                self.store.put(
                    key,
                    Arc::downgrade(&self.next),
                    Arc::new(output.clone()),
                    cleared,
                );
            }
            Ok(output)
        })
    }
}

/// What a call is looked up by.
struct Key {
    /// The tool's ID, and its arguments in canonical form, without the phrase.
    call: String,
    phrase: Option<Phrase>,
}

impl Key {
    fn new(tool: &str, args: &RawValue, similar: Option<&str>) -> Self {
        let mut call = String::with_capacity(tool.len() + args.get().len());
        call.push_str(tool);
        let mut phrase = None;
        if let Some(field) = similar
            && let Ok(mut fields) = serde_json::from_str::<Fields<'_>>(args.get())
            && let Some(text) = fields.get(field).and_then(|v| text_of(v))
            && let Some(found) = Phrase::new(&text)
        {
            fields.remove(field);
            phrase = Some(found);
            // Clones of one cache may match different fields.
            write_string(&mut call, field);
            write_object(&mut call, &fields, 0);
        } else {
            write_canonical(&mut call, args.get(), 0);
        }
        Self { call, phrase }
    }
}

type Fields<'a> = BTreeMap<Cow<'a, str>, &'a RawValue>;

/// The text of a JSON string.
fn text_of(value: &RawValue) -> Option<Cow<'_, str>> {
    serde_json::from_str(value.get()).ok()
}

/// How deep values are put in canonical form; below it their text is used
/// as is. Bounds the recursion on model-written input.
const MAX_DEPTH: usize = 32;

/// Appends `json` with sorted keys and no spacing. Numbers keep their
/// digits: read as `f64`, two long IDs would look the same, and one would
/// be answered with the other's result.
fn write_canonical(out: &mut String, json: &str, depth: usize) {
    let json = json.trim_ascii();
    if depth < MAX_DEPTH {
        match json.as_bytes().first() {
            Some(b'{') => {
                if let Ok(fields) = serde_json::from_str::<Fields<'_>>(json) {
                    return write_object(out, &fields, depth);
                }
            }
            Some(b'[') => {
                if let Ok(items) = serde_json::from_str::<Vec<&RawValue>>(json) {
                    out.push('[');
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        write_canonical(out, item.get(), depth + 1);
                    }
                    out.push(']');
                    return;
                }
            }
            Some(b'"') => {
                if let Ok(text) = serde_json::from_str::<Cow<'_, str>>(json) {
                    return write_string(out, &text);
                }
            }
            _ => {}
        }
    }
    out.push_str(json);
}

fn write_object(out: &mut String, fields: &Fields<'_>, depth: usize) {
    out.push('{');
    for (i, (name, value)) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_string(out, name);
        out.push(':');
        write_canonical(out, value.get(), depth + 1);
    }
    out.push('}');
}

/// Appends `text` as a JSON string, escaped one way only.
fn write_string(out: &mut String, text: &str) {
    // `{:?}` is not JSON, but it is one-to-one and stays inside quotes,
    // which is all a key needs; writing to a `String` cannot fail.
    let _ = fmt::Write::write_fmt(out, format_args!("{text:?}"));
}

/// A text matched by similarity.
#[derive(PartialEq)]
struct Phrase {
    text: String,
    /// Its three-letter sequences, sorted, each once.
    trigrams: Vec<[char; 3]>,
    /// Its words with a digit in them, in order, each followed by a space:
    /// `a2`, `-5`, `12`.
    numbers: String,
}

/// The share of trigrams two phrases must have in common, as Go has it.
const SIMILARITY: f64 = 0.7;
/// Bounds on the comparisons, which are made under the lock on text a
/// model wrote.
const MAX_PHRASE: usize = 128;
const MAX_COMPARED: usize = 64;
/// The fewest lookups and stores between two sweeps.
const MIN_SWEEP: usize = 64;

impl Phrase {
    /// `None` for a text too long to compare.
    fn new(text: &str) -> Option<Self> {
        let text = text.trim();
        if text.chars().nth(MAX_PHRASE).is_some() {
            return None;
        }
        let text = text.to_lowercase();
        let chars: Vec<char> = text.chars().collect();
        let mut trigrams: Vec<[char; 3]> = chars
            .windows(3)
            .filter_map(|w| <[char; 3]>::try_from(w).ok())
            .collect();
        trigrams.sort_unstable();
        trigrams.dedup();
        let mut numbers = String::new();
        for word in text.split_whitespace() {
            // Only what cannot change the number: not a sign, a currency, a
            // decimal point, or the mark of feet or inches.
            let open = word.trim_start_matches(['(', '[', '{', '"', '\'', '“', '‘']);
            let quoted = open.len() < word.len();
            let word = open.trim_end_matches(|c| match c {
                '"' | '\'' => quoted,
                c => matches!(
                    c,
                    ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '”' | '’'
                ),
            });
            if word.contains(char::is_numeric) {
                numbers.push_str(word);
                numbers.push(' ');
            }
        }
        Some(Self {
            text,
            trigrams,
            numbers,
        })
    }

    /// How alike two phrases are, 0 to 1; 0 when their numbers differ.
    fn similarity(&self, other: &Self) -> f64 {
        let count = |t: &[_]| f64::from(u32::try_from(t.len()).unwrap_or(u32::MAX));
        let (own, others) = (count(&self.trigrams), count(&other.trigrams));
        // Sets of such different sizes cannot be alike enough.
        if own.min(others) < SIMILARITY * own.max(others) || self.numbers != other.numbers {
            return 0.0;
        }
        let (mut a, mut b) = (self.trigrams.iter(), other.trigrams.iter());
        let (mut x, mut y) = (a.next(), b.next());
        let mut shared = 0_u32;
        while let (Some(l), Some(r)) = (x, y) {
            match l.cmp(r) {
                std::cmp::Ordering::Less => x = a.next(),
                std::cmp::Ordering::Greater => y = b.next(),
                std::cmp::Ordering::Equal => {
                    shared += 1;
                    (x, y) = (a.next(), b.next());
                }
            }
        }
        let all = own + others - f64::from(shared);
        // Two texts too short to compare are not alike.
        if all > 0.0 {
            f64::from(shared) / all
        } else {
            0.0
        }
    }
}

struct Store {
    capacity: usize,
    ttl: Duration,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// By [`Key::call`]. A tool matched by similarity has several phrases
    /// under one key; any other call has one entry.
    entries: HashMap<String, Vec<Entry>>,
    /// How many entries there are.
    len: usize,
    /// The tick of the last sweep.
    swept: u64,
    /// Counts lookups and stores, to tell which entry was used last.
    tick: u64,
    /// Counts calls of [`ToolCache::clear`].
    cleared: u64,
}

struct Entry {
    phrase: Option<Phrase>,
    /// Keeps the address in [`Key::call`] from being used again.
    tool: Weak<dyn Tool>,
    output: Arc<ToolOutput>,
    stored: Instant,
    used: u64,
}

impl State {
    /// Drops the entries `keep` refuses.
    fn retain(&mut self, keep: impl Fn(&Entry) -> bool) {
        self.entries.retain(|_, same| {
            same.retain(&keep);
            !same.is_empty()
        });
        self.len = self.entries.values().map(Vec::len).sum();
    }

    /// Drops the entries that answer nothing any more.
    fn sweep(&mut self, fresh: impl Fn(&Entry) -> bool) {
        self.swept = self.tick;
        self.retain(|e| fresh(e) && e.tool.strong_count() > 0);
    }

    /// Drops the least recently used eighth. As it goes through all of
    /// them, it is better done rarely than for one entry at a time.
    fn make_room(&mut self, capacity: usize) {
        let mut used: Vec<u64> = self.entries.values().flatten().map(|e| e.used).collect();
        // Capacity is at least 1, and so is the length.
        let (_, &mut last, _) = used.select_nth_unstable((capacity / 8).saturating_sub(1));
        self.retain(|e| e.used > last);
    }
}

impl Store {
    fn lock(&self) -> MutexGuard<'_, State> {
        // No critical section leaves the map half-edited, so a poisoned
        // lock still guards a usable cache.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The result for `key`; if there is none, how often the cache has
    /// been cleared, for [`put`](Self::put).
    fn get(&self, key: &Key) -> Result<Arc<ToolOutput>, u64> {
        let now = Instant::now();
        let mut state = self.lock();
        state.tick += 1;
        let (tick, cleared) = (state.tick, state.cleared);
        let same = state.entries.get_mut(&key.call).ok_or(cleared)?;
        let fresh = |e: &Entry| now.duration_since(e.stored) < self.ttl;
        // The very phrase first: most repeats are exact.
        let exact = same.iter().position(|e| e.phrase == key.phrase && fresh(e));
        let similar = || {
            let phrase = key.phrase.as_ref()?;
            // The latest are last.
            let recent = same.iter().enumerate().rev().take(MAX_COMPARED);
            recent
                .filter(|(_, e)| fresh(e))
                .filter_map(|(i, e)| Some((e.phrase.as_ref()?.similarity(phrase), i)))
                .filter(|(alike, _)| *alike >= SIMILARITY)
                // Of equals the latest.
                .max_by(|(a, i), (b, j)| a.total_cmp(b).then(i.cmp(j)))
                .map(|(_, i)| i)
        };
        let at = exact.or_else(similar).ok_or(cleared)?;
        let entry = same.get_mut(at).ok_or(cleared)?;
        entry.used = tick;
        Ok(Arc::clone(&entry.output))
    }

    /// Keeps `output`, unless the cache was cleared after the call began:
    /// it may be made from what has changed since.
    fn put(&self, key: Key, tool: Weak<dyn Tool>, output: Arc<ToolOutput>, cleared: u64) {
        let now = Instant::now();
        let mut state = self.lock();
        if state.cleared != cleared {
            return;
        }
        state.tick += 1;
        let used = state.tick;
        if let Some(same) = state.entries.get_mut(&key.call) {
            let before = same.len();
            same.retain(|e| e.phrase != key.phrase);
            let gone = before - same.len();
            state.len -= gone;
        }
        let fresh = |e: &Entry| now.duration_since(e.stored) < self.ttl;
        // Often enough that data nobody can ask for is not kept for long,
        // and rarely enough to cost nothing per call.
        let due = state.len.max(MIN_SWEEP);
        if state.len >= self.capacity || used - state.swept >= due as u64 {
            state.sweep(fresh);
        }
        if state.len >= self.capacity {
            state.make_room(self.capacity);
        }
        state.len += 1;
        state.entries.entry(key.call).or_default().push(Entry {
            phrase: key.phrase,
            tool,
            output,
            stored: now,
            used,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};

    use suada_core::event::{Event, EventKind};

    use super::*;

    use crate::middleware::chain;
    use crate::schema::ToolSchema;
    use crate::tool::{Degradation, EventSink};

    /// Answers with how many times it ran.
    struct Counter {
        descriptor: ToolDescriptor,
        runs: AtomicUsize,
        output: fn(usize) -> Result<ToolOutput, ToolError>,
    }

    impl Tool for Counter {
        fn descriptor(&self) -> &ToolDescriptor {
            &self.descriptor
        }

        fn call<'a>(
            &'a self,
            _: &'a RawValue,
            _: &'a ToolCx,
        ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
            Box::pin(async move { (self.output)(self.runs.fetch_add(1, Ordering::Relaxed) + 1) })
        }
    }

    fn counter(name: &str, cacheable: bool) -> Arc<dyn Tool> {
        counter_with(name, cacheable, |n| Ok(ToolOutput::text(n.to_string())))
    }

    fn counter_with(
        name: &str,
        cacheable: bool,
        output: fn(usize) -> Result<ToolOutput, ToolError>,
    ) -> Arc<dyn Tool> {
        Arc::new(Counter {
            descriptor: ToolDescriptor::new(name, "", ToolSchema::object())
                .with_cacheable(cacheable),
            runs: AtomicUsize::new(0),
            output,
        })
    }

    fn cache(capacity: usize) -> ToolCache {
        ToolCache::new(
            NonZeroUsize::new(capacity).unwrap(),
            Duration::from_secs(60),
        )
    }

    async fn call(tool: &Arc<dyn Tool>, args: &str) -> String {
        let args = RawValue::from_string(args.to_owned()).unwrap();
        match tool.call(&args, &ToolCx::default()).await {
            Ok(out) => out.text,
            Err(err) => err.to_string(),
        }
    }

    #[tokio::test]
    async fn the_same_arguments_run_once_however_they_are_written() {
        let tool = chain(counter("t", true), &[&cache(8)]);
        assert_eq!(call(&tool, r#"{"a":1,"b":{"c":"é","d":[1,2]}}"#).await, "1");
        let again = r#" { "b" : {"d":[1, 2],"c":"\u00e9"}, "a":1 }"#;
        assert_eq!(call(&tool, again).await, "1");
        assert_eq!(call(&tool, r#"{"a":1,"b":{"c":"e","d":[1,2]}}"#).await, "2");
    }

    /// Go matches the whole call by similarity, without case.
    #[tokio::test]
    async fn arguments_that_only_look_alike_are_different_calls() {
        let tool = chain(counter("t", true), &[&cache(8)]);
        assert_eq!(
            call(&tool, r#"{"customer_account_id":"ACC-1001"}"#).await,
            "1"
        );
        assert_eq!(
            call(&tool, r#"{"customer_account_id":"ACC-1002"}"#).await,
            "2"
        );
        assert_eq!(
            call(&tool, r#"{"customer_account_id":"acc-1001"}"#).await,
            "3"
        );
        // Beyond `f64` and `u64` alike.
        assert_eq!(call(&tool, r#"{"n":36893488147419103232}"#).await, "4");
        assert_eq!(call(&tool, r#"{"n":36893488147419103233}"#).await, "5");
    }

    #[tokio::test]
    async fn two_tools_do_not_share_results() {
        let cache = cache(8);
        let a = chain(counter("get_user", true), &[&cache]);
        let b = chain(counter("get_user_2", true), &[&cache]);
        assert_eq!(call(&a, "{}").await, "1");
        assert_eq!(call(&a, "{}").await, "1");
        assert_eq!(call(&b, "{}").await, "1");
        assert_eq!(call(&b, "{}").await, "1");
        cache.clear();
        assert_eq!(call(&a, "{}").await, "2");
    }

    /// Tools of one name can be bound to different data, such as a
    /// customer's.
    #[tokio::test]
    async fn only_the_same_tool_object_shares_results() {
        let cache = cache(8);
        let alice = counter("get_order", true);
        let first = chain(Arc::clone(&alice), &[&cache]);
        let again = chain(Arc::clone(&alice), &[&cache]);
        let bob = chain(
            counter_with("get_order", true, |_| Ok(ToolOutput::text("bob's"))),
            &[&cache],
        );
        assert_eq!(call(&first, "{}").await, "1");
        assert_eq!(call(&again, "{}").await, "1");
        assert_eq!(call(&bob, "{}").await, "bob's");
        // Tools that come and go at one address do not inherit results.
        for _ in 0..100 {
            let tool = chain(counter("get_order", true), &[&cache]);
            assert_eq!(call(&tool, "{}").await, "1");
        }
        // What answers nothing any more is the first to make room.
        assert_eq!(call(&first, "{}").await, "1");
        assert!(cache.store.lock().len <= 8);
    }

    #[tokio::test]
    async fn of_two_phrases_as_similar_the_latest_answers() {
        let cache = cache(8).with_similar("search", "q");
        let tool = chain(counter("search", true), &[&cache]);
        let args = |text: &str| format!(r#"{{"q":"{text}"}}"#);
        // 27 of 33 sequences are in common with the third, 24 of 36 with
        // each other.
        let phrases = [
            "___defghijklmnopqrstuvwxyzçđêôơư",
            "abcdefghijklmnopqrstuvwxyzçđê+++",
        ];
        assert_eq!(call(&tool, &args(phrases[0])).await, "1");
        assert_eq!(call(&tool, &args(phrases[1])).await, "2");
        let third = "abcdefghijklmnopqrstuvwxyzçđêôơư";
        assert_eq!(call(&tool, &args(third)).await, "2");
    }

    #[tokio::test]
    async fn results_nobody_can_ask_for_are_not_kept() {
        let cache = cache(1000);
        for _ in 0..500 {
            call(&chain(counter("t", true), &[&cache]), "{}").await;
        }
        // Two ticks a call, so a sweep every 32 calls.
        assert!(cache.store.lock().len <= 32, "{cache:?}");
    }

    struct Progress(Mutex<Vec<String>>);

    impl EventSink for Progress {
        fn offer(&self, ev: Event) {
            if let EventKind::ToolProgress(progress) = ev.kind {
                self.0.lock().unwrap().push(progress.message);
            }
        }

        fn push(&self, ev: Event) -> Option<u64> {
            self.offer(ev);
            None
        }

        fn poll_taken(&self, _: u64, _: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }

    /// Its answer may be of the data the clearing was for.
    #[tokio::test]
    async fn a_call_running_while_the_cache_is_cleared_is_not_kept() {
        let cache = cache(8);
        let key = || Key::new("t", &RawValue::from_string("{}".to_owned()).unwrap(), None);
        let cleared = cache.store.get(&key()).unwrap_err();
        cache.clear();
        let tool = counter("t", true);
        let stale = Arc::new(ToolOutput::text("stale"));
        cache
            .store
            .put(key(), Arc::downgrade(&tool), stale, cleared);
        assert!(cache.store.get(&key()).is_err());
        assert_eq!(cache.store.lock().len, 0);
    }

    #[tokio::test]
    async fn clones_matching_other_fields_do_not_mix() {
        let cache = cache(8);
        let tool = counter("search", true);
        let by_q = chain(
            Arc::clone(&tool),
            &[&cache.clone().with_similar("search", "q")],
        );
        let by_title = chain(tool, &[&cache.with_similar("search", "title")]);
        assert_eq!(call(&by_q, r#"{"q":"hanoi hotels"}"#).await, "1");
        assert_eq!(call(&by_title, r#"{"title":"hanoi hotels"}"#).await, "2");
    }

    #[tokio::test]
    async fn the_length_is_right_whatever_is_dropped() {
        let cache = cache(20).with_similar("t", "q");
        let tool = chain(counter("t", true), &[&cache]);
        for n in 0..200 {
            call(&tool, &format!(r#"{{"q":"{}","n":{}}}"#, n % 30, n % 3)).await;
            let state = cache.store.lock();
            let len = state.entries.values().map(Vec::len).sum::<usize>();
            assert_eq!(state.len, len);
            assert!(len <= 20);
        }
    }

    #[tokio::test]
    async fn a_hit_says_so() {
        let sink = Arc::new(Progress(Mutex::default()));
        let cx = ToolCx::new("c").with_events(sink.clone());
        let tool = chain(counter("t", true), &[&cache(8)]);
        let args = RawValue::from_string("{}".to_owned()).unwrap();
        tool.call(&args, &cx).await.unwrap();
        assert!(sink.0.lock().unwrap().is_empty());
        tool.call(&args, &cx).await.unwrap();
        assert_eq!(*sink.0.lock().unwrap(), ["answered from the cache"]);
    }

    #[test]
    fn storing_a_call_again_replaces_its_result() {
        let cache = cache(8);
        let tool = counter("t", true);
        for n in ["1", "2"] {
            let args = RawValue::from_string("{}".to_owned()).unwrap();
            let output = Arc::new(ToolOutput::text(n));
            let key = Key::new("t", &args, None);
            cache.store.put(key, Arc::downgrade(&tool), output, 0);
        }
        let args = RawValue::from_string("{}".to_owned()).unwrap();
        let hit = cache.store.get(&Key::new("t", &args, None)).unwrap();
        assert_eq!(hit.text, "2");
        assert_eq!(cache.store.lock().len, 1);
    }

    #[tokio::test]
    async fn a_phrase_is_compared_with_the_latest_ones_only() {
        let cache = cache(1000).with_similar("search", "q");
        let tool = chain(counter("search", true), &[&cache]);
        let args = |text: &str| format!(r#"{{"q":"{text}"}}"#);
        assert_eq!(call(&tool, &args("weather in da nang")).await, "1");
        assert_eq!(call(&tool, &args("weather in da nangs")).await, "1");
        for n in 0..MAX_COMPARED {
            call(&tool, &args(&n.to_string())).await;
        }
        assert_eq!(call(&tool, &args("weather in da nang")).await, "1");
        let next = (MAX_COMPARED + 2).to_string();
        assert_eq!(call(&tool, &args("weather in da nangs")).await, next);
    }

    #[tokio::test]
    async fn a_long_phrase_is_matched_exactly_only() {
        let cache = cache(8).with_similar("search", "q");
        let tool = chain(counter("search", true), &[&cache]);
        let args = |text: &str| format!(r#"{{"q":"{text}"}}"#);
        let long = "wörd ".repeat(26);
        assert_eq!(call(&tool, &args(&long)).await, "1");
        assert_eq!(call(&tool, &args(&long)).await, "1");
        assert_eq!(call(&tool, &args(&format!("{long}s"))).await, "2");
    }

    #[test]
    fn a_tool_that_is_not_cacheable_is_left_alone() {
        let tool = counter("t", false);
        assert!(Arc::ptr_eq(&tool, &cache(8).wrap(Arc::clone(&tool))));
    }

    #[tokio::test]
    async fn failed_degraded_and_pending_results_are_not_kept() {
        let outputs: [fn(usize) -> Result<ToolOutput, ToolError>; 3] = [
            |n| Err(ToolError::other(n.to_string())),
            |n| Ok(ToolOutput::text(n.to_string()).with_degradation(Degradation::new("half"))),
            |n| Ok(ToolOutput::text(n.to_string()).with_pending(true)),
        ];
        for output in outputs {
            let tool = chain(counter_with("t", true, output), &[&cache(8)]);
            assert_eq!(call(&tool, "{}").await, "1");
            assert_eq!(call(&tool, "{}").await, "2");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_result_answers_until_its_time_is_up() {
        let tool = chain(counter("t", true), &[&cache(8)]);
        assert_eq!(call(&tool, "{}").await, "1");
        tokio::time::advance(Duration::from_secs(59)).await;
        assert_eq!(call(&tool, "{}").await, "1");
        // A hit does not extend it.
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(call(&tool, "{}").await, "2");
    }

    #[tokio::test]
    async fn the_least_recently_used_result_makes_room() {
        let tool = chain(counter("t", true), &[&cache(2)]);
        assert_eq!(call(&tool, "[1]").await, "1");
        assert_eq!(call(&tool, "[2]").await, "2");
        assert_eq!(call(&tool, "[1]").await, "1");
        assert_eq!(call(&tool, "[3]").await, "3"); // drops [2]
        assert_eq!(call(&tool, "[1]").await, "1");
        assert_eq!(call(&tool, "[2]").await, "4");
    }

    #[tokio::test]
    async fn a_similar_phrase_answers_only_with_every_other_argument_equal() {
        let cache = cache(8).with_similar("search", "q");
        let tool = chain(counter("search", true), &[&cache]);
        let first = r#"{"q":"best vietnamese coffee in hanoi","n":5}"#;
        assert_eq!(call(&tool, first).await, "1");
        let near = r#"{"n":5,"q":"Best Vietnamese coffees in Hanoi"}"#;
        assert_eq!(call(&tool, near).await, "1");
        let more = r#"{"q":"best vietnamese coffee in hanoi","n":6}"#;
        assert_eq!(call(&tool, more).await, "2");
        let other = r#"{"q":"weather in da nang tomorrow","n":5}"#;
        assert_eq!(call(&tool, other).await, "3");
        assert_eq!(call(&tool, first).await, "1");
    }

    #[tokio::test]
    async fn phrases_with_different_numbers_are_never_similar() {
        let cache = cache(8).with_similar("search", "q");
        let tool = chain(counter("search", true), &[&cache]);
        assert_eq!(
            call(&tool, r#"{"q":"flights to hue on may 12"}"#).await,
            "1"
        );
        assert_eq!(
            call(&tool, r#"{"q":"flights to hue on may 13"}"#).await,
            "2"
        );
        assert_eq!(call(&tool, r#"{"q":"flight to hue on may 13"}"#).await, "2");
        // The sign and the letters of a word with digits count.
        for (n, text) in [
            "-5 degrees",
            "5 degrees",
            "product A5",
            "product B5",
            ".5",
            "$5",
            "€5",
            ">5",
            "<5",
            "−5",
            "5'",
            r#"5\""#,
        ]
        .into_iter()
        .enumerate()
        {
            let args = format!(r#"{{"q":"is it colder in the cities than {text}"}}"#);
            assert_eq!(call(&tool, &args).await, (n + 3).to_string(), "{text}");
        }
    }

    #[tokio::test]
    async fn a_missing_or_non_text_field_falls_back_to_an_exact_match() {
        let cache = cache(8).with_similar("search", "q");
        let tool = chain(counter("search", true), &[&cache]);
        assert_eq!(call(&tool, r#"{"q":7}"#).await, "1");
        assert_eq!(call(&tool, r#"{"q":7}"#).await, "1");
        assert_eq!(call(&tool, "{}").await, "2");
        // The phrase is left out of the key: it must not match "no phrase".
        assert_eq!(call(&tool, r#"{"q":"abc"}"#).await, "3");
        assert_eq!(call(&tool, "{}").await, "2");
    }

    #[test]
    fn deep_nesting_does_not_overflow() {
        let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
        let mut out = String::new();
        write_canonical(&mut out, &deep, 0);
        assert_eq!(out.len(), deep.len());
    }
}
