//! [`Trajectory`]: checks which tools were called.

use std::sync::Arc;

use regex::Regex;
use serde_json::{Map, Number, Value};
use suada_core::BoxFuture;

use crate::Error;
use crate::grader::{Grade, Grader, compile};
use crate::transcript::{ToolCallRecord, Transcript};

/// How the calls made are compared with those expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CallMatch {
    /// The same calls in the same order, and no others.
    Strict,
    /// The expected calls in order; others may come between them.
    InOrder,
    /// The same calls in any order, and no others.
    Unordered,
    /// The expected calls in any order, others allowed.
    Subset,
    /// No calls but the expected ones; some may be missing, and one may
    /// repeat.
    Superset,
}

impl CallMatch {
    const fn grader_name(self) -> &'static str {
        match self {
            Self::Strict => "trajectory:strict",
            Self::InOrder => "trajectory:in_order",
            Self::Unordered => "trajectory:unordered",
            Self::Subset => "trajectory:subset",
            Self::Superset => "trajectory:superset",
        }
    }
}

/// A grader of the tool calls a turn made.
///
/// Under [`InOrder`](CallMatch::InOrder) and [`Subset`](CallMatch::Subset),
/// and under [`Unordered`](CallMatch::Unordered) when the number of calls is
/// right, the score is the share of expected calls found. Expecting no
/// calls says something under the other modes; under these two it is an
/// error.
///
/// ```
/// use suada_eval::{Args, CallMatch, ExpectedCall, Trajectory};
///
/// let looked_up_first = Trajectory::new(
///     CallMatch::InOrder,
///     [
///         ExpectedCall::new("find_order"),
///         ExpectedCall::new("refund").with_args(Args::subset([("amount", 12.5)])),
///     ],
/// );
/// ```
#[derive(Debug, Clone)]
pub struct Trajectory {
    mode: CallMatch,
    expected: Vec<ExpectedCall>,
    sub_agents: bool,
    ignore_reused: bool,
}

impl Trajectory {
    /// Compares the agent's own calls with `expected`.
    pub fn new(mode: CallMatch, expected: impl IntoIterator<Item = ExpectedCall>) -> Self {
        Self {
            mode,
            expected: expected.into_iter().collect(),
            sub_agents: false,
            ignore_reused: false,
        }
    }

    /// Looks at the calls of sub-agents too.
    #[must_use]
    pub const fn with_sub_agents(mut self, yes: bool) -> Self {
        self.sub_agents = yes;
        self
    }

    /// Leaves out the calls started while the model was still writing
    /// ([`ToolCallRecord::reused`]).
    #[must_use]
    pub const fn ignoring_reused(mut self, yes: bool) -> Self {
        self.ignore_reused = yes;
        self
    }

    fn check(&self, transcript: &Transcript) -> Grade {
        let expected = &self.expected;
        if expected.is_empty() && matches!(self.mode, CallMatch::InOrder | CallMatch::Subset) {
            return Grade::no_check();
        }
        let actual: Vec<Made<'_>> = transcript
            .tool_calls
            .iter()
            .filter(|c| self.sub_agents || c.source.is_none())
            .filter(|c| !(self.ignore_reused && c.reused))
            .map(Made::new)
            .collect();
        match self.mode {
            CallMatch::Strict | CallMatch::Unordered if actual.len() != expected.len() => {
                Grade::fail(format!(
                    "got {} calls ({}), want {}",
                    actual.len(),
                    names(actual.iter().map(|made| made.call.name.as_str())),
                    expected.len()
                ))
            }
            CallMatch::Strict => strict(&actual, expected),
            CallMatch::InOrder => in_order(&actual, expected),
            CallMatch::Unordered | CallMatch::Subset => any_order(&actual, expected),
            CallMatch::Superset => superset(&actual, expected),
        }
    }
}

/// A call that was made, its arguments parsed once for all comparisons.
struct Made<'a> {
    call: &'a ToolCallRecord,
    /// As text, `{}` if it was blank.
    text: &'a str,
    /// `None` when it is not JSON.
    args: Option<Value>,
}

impl<'a> Made<'a> {
    fn new(call: &'a ToolCallRecord) -> Self {
        let text = if call.args.trim().is_empty() {
            "{}"
        } else {
            &call.args
        };
        Self {
            call,
            text,
            args: serde_json::from_str(text).ok(),
        }
    }
}

impl From<Trajectory> for Arc<dyn Grader> {
    fn from(trajectory: Trajectory) -> Self {
        Arc::new(trajectory)
    }
}

impl Grader for Trajectory {
    fn name(&self) -> &str {
        self.mode.grader_name()
    }

    fn grade<'a>(&'a self, transcript: &'a Transcript) -> BoxFuture<'a, Grade> {
        Box::pin(async move { self.check(transcript) })
    }
}

fn names<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let names: Vec<_> = names.collect();
    if names.is_empty() {
        "none".to_owned()
    } else {
        names.join(", ")
    }
}

fn strict(actual: &[Made<'_>], expected: &[ExpectedCall]) -> Grade {
    let mismatch = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find_map(|(i, (got, want))| (!want.accepts(got)).then(|| (i, want.mismatch(got))));
    mismatch.map_or_else(Grade::pass, |(i, why)| {
        Grade::fail(format!("step {i}: {why}"))
    })
}

/// Finds the longest run of expected calls present in order.
fn in_order(actual: &[Made<'_>], expected: &[ExpectedCall]) -> Grade {
    // The longest common subsequence: `best[j]` is that of the calls seen
    // so far and the first `j` expected ones.
    let mut best = vec![0_usize; expected.len() + 1];
    for got in actual {
        let mut diagonal = 0;
        let mut left = 0;
        for (want, cell) in expected.iter().zip(best.iter_mut().skip(1)) {
            let above = *cell;
            *cell = if want.accepts(got) {
                diagonal + 1
            } else {
                above.max(left)
            };
            (diagonal, left) = (above, *cell);
        }
    }
    let matched = best.last().copied().unwrap_or_default();
    credit(matched, expected.len(), || {
        // The first that a reader following the calls would miss.
        let mut wanted = expected.iter().peekable();
        for got in actual {
            wanted.next_if(|want| want.accepts(got));
        }
        let first = wanted.next().map_or("", |want| &want.name);
        format!(
            "matched {matched} of {} expected in order; first unmatched: {first}",
            expected.len()
        )
    })
}

/// Pairs expected calls with calls made, each used once. The largest
/// pairing (Kuhn's algorithm), not the first found: a loose expectation
/// must not take the call a strict one needs.
fn any_order(actual: &[Made<'_>], expected: &[ExpectedCall]) -> Grade {
    let edges: Vec<Vec<usize>> = expected
        .iter()
        .map(|want| {
            (0..actual.len())
                .filter(|&i| actual.get(i).is_some_and(|got| want.accepts(got)))
                .collect()
        })
        .collect();
    let mut taken: Vec<Option<usize>> = vec![None; actual.len()];
    let mut missing = None;
    let mut matched = 0;
    for (e, want) in expected.iter().enumerate() {
        if assign(e, &edges, &mut taken, &mut vec![false; actual.len()]) {
            matched += 1;
        } else {
            missing.get_or_insert(&want.name);
        }
    }
    credit(matched, expected.len(), || {
        format!(
            "matched {matched} of {} expected; missing: {}",
            expected.len(),
            missing.map_or("", String::as_str)
        )
    })
}

/// Gives expected call `e` a call of its own, moving others if need be.
fn assign(e: usize, edges: &[Vec<usize>], taken: &mut [Option<usize>], seen: &mut [bool]) -> bool {
    for &a in edges.get(e).into_iter().flatten() {
        if seen.get_mut(a).is_none_or(|s| std::mem::replace(s, true)) {
            continue;
        }
        let holder = taken.get(a).copied().flatten();
        if holder.is_none_or(|other| assign(other, edges, taken, seen)) {
            if let Some(slot) = taken.get_mut(a) {
                *slot = Some(e);
            }
            return true;
        }
    }
    false
}

fn superset(actual: &[Made<'_>], expected: &[ExpectedCall]) -> Grade {
    let stray = actual
        .iter()
        .enumerate()
        .find(|(_, got)| !expected.iter().any(|want| want.accepts(got)));
    stray.map_or_else(Grade::pass, |(i, got)| {
        Grade::fail(format!(
            "step {i}: unexpected call {} (outside expected set)",
            got.call.name
        ))
    })
}

fn credit(matched: usize, total: usize, why: impl FnOnce() -> String) -> Grade {
    if matched == total {
        return Grade::pass();
    }
    let count = |n| f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    Grade::fail(why()).with_score(count(matched) / count(total))
}

/// A call a [`Trajectory`] expects.
#[derive(Debug, Clone)]
pub struct ExpectedCall {
    name: String,
    args: Args,
}

impl ExpectedCall {
    /// A call of the tool `name`, with any arguments.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            args: Args::any(),
        }
    }

    /// Sets what the arguments must be.
    #[must_use]
    pub fn with_args(mut self, args: Args) -> Self {
        self.args = args;
        self
    }

    fn accepts(&self, got: &Made<'_>) -> bool {
        got.call.name == self.name && self.args.accept(got)
    }

    /// Why `got`, which is not accepted, is not this call.
    fn mismatch(&self, got: &Made<'_>) -> String {
        if got.call.name == self.name {
            format!("{}: {}", self.name, self.args.mismatch(got))
        } else {
            format!("got {}, want {}", got.call.name, self.name)
        }
    }
}

/// What the arguments of an [`ExpectedCall`] must be. Numbers are equal by
/// value (`1` and `1.0`), integers of up to 64 bits by every digit.
#[derive(Clone)]
pub struct Args(Rule);

#[derive(Clone)]
enum Rule {
    Any,
    Exact { want: Option<Value>, text: String },
    Subset(Map<String, Value>),
    Regex { key: String, pattern: Regex },
    Check(Arc<dyn Fn(&Value) -> bool + Send + Sync>),
}

impl std::fmt::Debug for Args {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Hand-written: a closure is not `Debug`.
        match &self.0 {
            Rule::Any => f.write_str("Any"),
            Rule::Exact { text, .. } => write!(f, "Exact({text})"),
            Rule::Subset(want) => f.debug_tuple("Subset").field(want).finish(),
            Rule::Regex { key, pattern } => write!(f, "Regex({key}: /{pattern}/)"),
            Rule::Check(_) => f.write_str("Check"),
        }
    }
}

impl Args {
    /// Anything.
    pub const fn any() -> Self {
        Self(Rule::Any)
    }

    /// The JSON value `json`, however written. Text that is not JSON is
    /// compared as it is.
    pub fn exact(json: impl Into<String>) -> Self {
        let mut text = json.into();
        if text.trim().is_empty() {
            // How a call without parameters may be written.
            "{}".clone_into(&mut text);
        }
        Self(Rule::Exact {
            want: serde_json::from_str(&text).ok(),
            text,
        })
    }

    /// An object with these fields, and any others.
    pub fn subset(fields: impl IntoIterator<Item = (impl Into<String>, impl Into<Value>)>) -> Self {
        Self(Rule::Subset(
            fields
                .into_iter()
                .map(|(key, value)| (key.into(), value.into()))
                .collect(),
        ))
    }

    /// An object whose field `key` is a text that `pattern` matches.
    ///
    /// # Errors
    ///
    /// [`Error::Pattern`] when it is not a regular expression.
    pub fn regex(key: impl Into<String>, pattern: &str) -> Result<Self, Error> {
        Ok(Self(Rule::Regex {
            key: key.into(),
            pattern: compile(pattern)?,
        }))
    }

    /// JSON that `check` accepts.
    pub fn check(check: impl Fn(&Value) -> bool + Send + Sync + 'static) -> Self {
        Self(Rule::Check(Arc::new(check)))
    }

    fn accept(&self, got: &Made<'_>) -> bool {
        match (&self.0, &got.args) {
            (Rule::Any, _) => true,
            (Rule::Exact { want: None, text }, _) => got.text == text,
            (
                Rule::Exact {
                    want: Some(want), ..
                },
                Some(args),
            ) => same(args, want),
            (Rule::Subset(want), Some(Value::Object(args))) => want
                .iter()
                .all(|(key, want)| args.get(key).is_some_and(|got| same(got, want))),
            (_, None) | (Rule::Subset(_), _) => false,
            (Rule::Regex { key, pattern }, Some(args)) => args
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|text| pattern.is_match(text)),
            (Rule::Check(check), Some(args)) => check(args),
        }
    }

    /// Why `got`, which is not accepted, is not.
    fn mismatch(&self, got: &Made<'_>) -> String {
        let text = got.text;
        let args = match (&self.0, &got.args) {
            (Rule::Exact { want: None, .. }, _) => &Value::Null,
            (_, Some(args)) => args,
            (_, None) => return format!("args not JSON: {text:?}"),
        };
        match &self.0 {
            Rule::Exact { text: want, .. } => format!("args {text} != {want}"),
            Rule::Subset(_) if !args.is_object() => format!("args {text} are not an object"),
            Rule::Subset(want) => want
                .iter()
                .find_map(|(key, want)| match args.get(key) {
                    None => Some(format!("args missing key {key:?}")),
                    Some(got) if same(got, want) => None,
                    Some(got) => Some(format!("args[{key:?}] = {got}, want {want}")),
                })
                .unwrap_or_default(),
            Rule::Regex { key, pattern } => match args.get(key).and_then(Value::as_str) {
                None => format!("args[{key:?}] is not a string"),
                Some(text) => format!("args[{key:?}]={text:?} does not match /{pattern}/"),
            },
            Rule::Any | Rule::Check(_) => format!("args {text} not accepted"),
        }
    }
}

/// Whether two JSON values are equal, numbers by value.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a == b || same_float(a, b),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, a)| b.get(k).is_some_and(|b| same(a, b)))
        }
        _ => a == b,
    }
}

/// `1` and `1.0`. Two integers are not compared as floats, where two long
/// IDs could look the same.
fn same_float(a: &Number, b: &Number) -> bool {
    (a.is_f64() || b.is_f64()) && a.as_f64() == b.as_f64()
}
