//! Tool chaining: one call's arguments may reference the output of another
//! call in the same turn as `<output_of:ID>` (the whole output) or
//! `<output_of:ID.a.b>` (a field path into it). [`schedule`] orders the
//! calls into waves so every reference points at an earlier wave, and
//! [`substitute`] replaces each reference with the output once it exists.
//!
//! Substitution understands JSON strings, where the Go reference treats
//! the arguments as plain text: a reference that is a whole string value
//! (`"<output_of:t1>"`) or bare (`<output_of:t1>`) becomes the JSON value,
//! and one embedded in a longer string (`"user <output_of:t1.name>"`)
//! becomes string content. Go's pattern also swallows the closing quote of
//! the embedded case, so those arguments reach the tool as broken JSON.
//! Values are re-encoded compactly with sorted keys, as Go encodes them,
//! but integers keep their precision (Go decodes them as `float64`).

use std::fmt;

use serde_json::Value;
use suada_core::ToolCall;

/// Opens every reference.
const OPEN: &str = "<output_of:";

/// Whether `arguments` holds any reference.
pub(crate) fn has_refs(arguments: &str) -> bool {
    arguments.contains(OPEN)
}

/// One reference in an argument string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ref<'a> {
    /// Byte range of the token, `<` through `>`.
    start: usize,
    end: usize,
    /// The referenced call ID.
    id: &'a str,
    /// Dot-separated field path; empty for the whole output.
    path: &'a str,
}

/// Whether a byte may appear in a call ID (`[A-Za-z0-9_-]`); a path also
/// allows `.`.
const fn is_id_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Parses the token starting at `start` (at `<output_of:`), if well formed.
fn parse_ref(text: &str, start: usize) -> Option<Ref<'_>> {
    let rest = text.get(start + OPEN.len()..)?;
    let id_len = rest.bytes().take_while(|&b| is_id_byte(b)).count();
    if id_len == 0 {
        return None;
    }
    let id = rest.get(..id_len)?;
    let mut after = rest.get(id_len..)?;
    let mut path = "";
    if let Some(tail) = after.strip_prefix('.') {
        let path_len = tail
            .bytes()
            .take_while(|&b| is_id_byte(b) || b == b'.')
            .count();
        if path_len == 0 {
            return None;
        }
        path = tail.get(..path_len)?;
        after = tail.get(path_len..)?;
    }
    after.strip_prefix('>')?;
    let end = text.len() - after.len() + 1;
    Some(Ref {
        start,
        end,
        id,
        path,
    })
}

/// Every well-formed reference in `arguments`, in order, with whether it
/// sits inside a JSON string.
fn refs(arguments: &str) -> Vec<(Ref<'_>, bool)> {
    let bytes = arguments.as_bytes();
    let mut out = Vec::new();
    let mut in_string = false;
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        match b {
            b'\\' if in_string => i += 2,
            b'"' => {
                in_string = !in_string;
                i += 1;
            }
            b'<' => match parse_ref(arguments, i) {
                Some(r) => {
                    out.push((r, in_string));
                    i = r.end;
                }
                None => i += 1,
            },
            _ => i += 1,
        }
    }
    out
}

/// The IDs `arguments` references, in order, repeats included.
fn referenced_ids(arguments: &str) -> impl Iterator<Item = &str> {
    refs(arguments).into_iter().map(|(r, _)| r.id)
}

/// Why a turn's calls could not be ordered by their references. The text
/// matches the Go reference, which the loop shows the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ScheduleError {
    DuplicateId(String),
    UnknownId { call: String, target: String },
    SelfReference(String),
    Cycle,
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("agent: scheduleToolCalls: ")?;
        match self {
            Self::DuplicateId(id) => write!(f, "duplicate tool-call ID {id:?}"),
            Self::UnknownId { call, target } => {
                write!(f, "call {call:?} references unknown ID {target:?}")
            }
            Self::SelfReference(call) => write!(f, "call {call:?} references itself"),
            Self::Cycle => f.write_str("cycle detected among tool calls"),
        }
    }
}

/// Orders `calls` into waves: every call of a wave references only calls
/// of earlier waves, and each wave keeps the calls' order. Calls without
/// references, the common case, are one wave with no work done.
pub(crate) fn schedule(calls: &[ToolCall]) -> Result<Vec<Vec<usize>>, ScheduleError> {
    let all = || (0..calls.len()).collect::<Vec<_>>();
    if !calls.iter().any(|c| has_refs(&c.arguments)) {
        return Ok(vec![all()]);
    }
    let index_of = |id: &str| calls.iter().position(|c| c.id == id);
    for (i, call) in calls.iter().enumerate() {
        if index_of(&call.id).is_some_and(|first| first != i) {
            return Err(ScheduleError::DuplicateId(call.id.clone()));
        }
    }
    // deps[i]: the distinct calls call i waits for.
    let mut deps: Vec<Vec<usize>> = Vec::with_capacity(calls.len());
    for call in calls {
        let mut wait = Vec::new();
        for target in referenced_ids(&call.arguments) {
            let Some(t) = index_of(target) else {
                return Err(ScheduleError::UnknownId {
                    call: call.id.clone(),
                    target: target.to_owned(),
                });
            };
            if t == deps.len() {
                return Err(ScheduleError::SelfReference(call.id.clone()));
            }
            if !wait.contains(&t) {
                wait.push(t);
            }
        }
        deps.push(wait);
    }
    layer(&deps).ok_or(ScheduleError::Cycle)
}

/// Kahn's algorithm in layers; `None` on a cycle.
fn layer(deps: &[Vec<usize>]) -> Option<Vec<Vec<usize>>> {
    let mut wave_of: Vec<Option<usize>> = vec![None; deps.len()];
    let mut waves: Vec<Vec<usize>> = Vec::new();
    let mut placed = 0;
    while placed < deps.len() {
        let ready: Vec<usize> = (0..deps.len())
            .filter(|&i| wave_of.get(i).is_some_and(Option::is_none))
            // Ready once everything it waits for sits in an earlier wave;
            // this wave is assigned only after the scan.
            .filter(|&i| {
                deps.get(i)
                    .is_some_and(|d| d.iter().all(|&t| placed_at(&wave_of, t)))
            })
            .collect();
        if ready.is_empty() {
            return None;
        }
        for &i in &ready {
            if let Some(slot) = wave_of.get_mut(i) {
                *slot = Some(waves.len());
            }
        }
        placed += ready.len();
        waves.push(ready);
    }
    Some(waves)
}

fn placed_at(wave_of: &[Option<usize>], i: usize) -> bool {
    wave_of.get(i).is_some_and(Option::is_some)
}

/// A reference that cannot be resolved: the call is unknown, or it did not
/// succeed. Worded as the Go reference words it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UnknownReference(pub(crate) String);

impl fmt::Display for UnknownReference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "agent: substituteRefs: unknown tool-call reference {:?}",
            self.0
        )
    }
}

/// `arguments` with every reference replaced by the output `resolve`
/// returns for its call: the result text of a call that succeeded.
pub(crate) fn substitute<'r>(
    arguments: &str,
    mut resolve: impl FnMut(&str) -> Option<&'r str>,
) -> Result<String, UnknownReference> {
    let mut out = String::with_capacity(arguments.len());
    let mut cursor = 0;
    for (r, in_string) in refs(arguments) {
        let raw = resolve(r.id).ok_or_else(|| UnknownReference(r.id.to_owned()))?;
        let value = extract(raw, r.path);
        let whole_string = in_string
            && arguments.get(..r.start).is_some_and(|s| s.ends_with('"'))
            && arguments.get(r.end..).is_some_and(|s| s.starts_with('"'));
        if whole_string {
            // Replace the quotes too: the value takes the string's place.
            out.push_str(arguments.get(cursor..r.start - 1).unwrap_or_default());
            out.push_str(&value.to_string());
            cursor = r.end + 1;
        } else if in_string {
            out.push_str(arguments.get(cursor..r.start).unwrap_or_default());
            push_string_content(&mut out, &value);
            cursor = r.end;
        } else {
            out.push_str(arguments.get(cursor..r.start).unwrap_or_default());
            out.push_str(&value.to_string());
            cursor = r.end;
        }
    }
    out.push_str(arguments.get(cursor..).unwrap_or_default());
    Ok(out)
}

/// The node at `path` in `raw`. Output that is not JSON is a string for
/// the whole-output reference and has no fields; a missing field is
/// `null`, so chaining degrades instead of failing the call.
fn extract(raw: &str, path: &str) -> Value {
    let parsed = serde_json::from_str::<Value>(raw);
    if path.is_empty() {
        return parsed.unwrap_or_else(|_| Value::String(raw.to_owned()));
    }
    let Ok(mut node) = parsed else {
        return Value::Null;
    };
    for segment in path.split('.') {
        let Value::Object(mut map) = node else {
            return Value::Null;
        };
        let Some(next) = map.remove(segment) else {
            return Value::Null;
        };
        node = next;
    }
    node
}

/// Writes `value` as the content of a JSON string: a string's own text,
/// anything else as its JSON text, escaped either way.
fn push_string_content(out: &mut String, value: &Value) {
    let text = match value {
        Value::String(s) => Value::String(s.clone()),
        other => Value::String(other.to_string()),
    };
    let quoted = text.to_string();
    out.push_str(
        quoted
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or_default(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calls(specs: &[(&str, &str)]) -> Vec<ToolCall> {
        specs
            .iter()
            .map(|(id, args)| ToolCall::new(*id, "t", *args))
            .collect()
    }

    fn user(id: &str) -> Option<&'static str> {
        (id == "t1").then_some(r#"{"id":"abc","name":"Jane","n":12345678901234567890}"#)
    }

    #[test]
    fn references_parse_with_and_without_a_path() {
        let found: Vec<_> =
            refs(r#"{"a":<output_of:t1.x.y>,"b":"<output_of:t-2>","c":"<output_of:>"}"#)
                .into_iter()
                .map(|(r, s)| (r.id, r.path, s))
                .collect();
        assert_eq!(found, [("t1", "x.y", false), ("t-2", "", true)]);
        assert_eq!(refs("<output_of:t1.>").len(), 0);
        assert_eq!(refs("<output_of:t1").len(), 0);
    }

    #[test]
    fn bare_and_whole_string_references_become_json_values() {
        let args = r#"{"id":<output_of:t1.id>,"user":"<output_of:t1>","none":<output_of:t1.nope>}"#;
        assert_eq!(
            substitute(args, user).unwrap(),
            r#"{"id":"abc","user":{"id":"abc","n":12345678901234567890,"name":"Jane"},"none":null}"#
        );
    }

    #[test]
    fn a_reference_inside_a_longer_string_becomes_string_content() {
        let args = r#"{"q":"orders of <output_of:t1.name> (<output_of:t1.n>)"}"#;
        let out = substitute(args, user).unwrap();
        assert_eq!(out, r#"{"q":"orders of Jane (12345678901234567890)"}"#);
        serde_json::from_str::<Value>(&out).unwrap();
    }

    #[test]
    fn escaped_quotes_do_not_confuse_string_tracking() {
        let args = r#"{"q":"say \"<output_of:t1.name>\"","id":<output_of:t1.id>}"#;
        let out = substitute(args, user).unwrap();
        assert_eq!(out, r#"{"q":"say \"Jane\"","id":"abc"}"#);
    }

    #[test]
    fn non_json_output_is_a_string_and_has_no_fields() {
        let plain = |_: &str| Some("just text");
        assert_eq!(
            substitute("<output_of:x>", plain).unwrap(),
            r#""just text""#
        );
        assert_eq!(substitute("<output_of:x.a>", plain).unwrap(), "null");
    }

    #[test]
    fn an_unresolved_reference_names_the_call() {
        let err = substitute("<output_of:t9>", user).unwrap_err();
        assert_eq!(
            err.to_string(),
            r#"agent: substituteRefs: unknown tool-call reference "t9""#
        );
    }

    #[test]
    fn calls_without_references_form_one_wave() {
        let c = calls(&[("a", "{}"), ("b", "{}")]);
        assert_eq!(schedule(&c).unwrap(), [vec![0, 1]]);
    }

    #[test]
    fn references_order_calls_into_waves_keeping_call_order() {
        let c = calls(&[
            ("c", "<output_of:b>"),
            ("a", "{}"),
            ("b", "<output_of:a><output_of:a>"),
            ("d", "{}"),
        ]);
        assert_eq!(schedule(&c).unwrap(), [vec![1, 3], vec![2], vec![0]]);
    }

    #[test]
    fn bad_references_are_scheduling_errors() {
        let dup = calls(&[("a", "{}"), ("a", "<output_of:a>")]);
        assert_eq!(
            schedule(&dup).unwrap_err().to_string(),
            r#"agent: scheduleToolCalls: duplicate tool-call ID "a""#
        );
        let unknown = calls(&[("a", "<output_of:z>")]);
        assert_eq!(
            schedule(&unknown).unwrap_err().to_string(),
            r#"agent: scheduleToolCalls: call "a" references unknown ID "z""#
        );
        let selfish = calls(&[("a", "<output_of:a>")]);
        assert_eq!(
            schedule(&selfish).unwrap_err(),
            ScheduleError::SelfReference("a".into())
        );
        let cycle = calls(&[("a", "<output_of:b>"), ("b", "<output_of:a>")]);
        assert_eq!(schedule(&cycle).unwrap_err(), ScheduleError::Cycle);
    }
}
