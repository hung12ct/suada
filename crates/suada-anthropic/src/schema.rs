//! Rewrites a JSON Schema into the dialect `output_config.format` accepts.

use serde_json::{Map, Value};

/// Constraints the structured-output grammar rejects with a 400. They move
/// into the field's description so the model still sees the intent.
const UNSUPPORTED_KEYWORDS: &[&str] = &[
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
];

/// The only `format` values the grammar accepts.
const SUPPORTED_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// Keywords whose value maps names to subschemas.
const CHILD_MAPS: &[&str] = &["properties", "$defs", "definitions"];
/// Keywords whose value lists subschemas.
const CHILD_LISTS: &[&str] = &["anyOf", "allOf", "oneOf", "prefixItems"];
/// Keywords whose value is one subschema.
const CHILD_SCHEMAS: &[&str] = &["items", "not", "additionalProperties"];

/// A copy of `schema` that the API accepts: every object closed with
/// `additionalProperties: false`, unsupported constraints moved into the
/// description as `{keyword: value, …}` (sorted), unsupported string
/// formats dropped the same way. Callers relying on a moved constraint
/// must validate the answer themselves. Non-object input is returned as
/// is.
pub(crate) fn structured_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => Value::Object(rewrite(map)),
        other => other.clone(),
    }
}

fn rewrite(schema: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    let mut moved = Vec::new();
    for (key, value) in schema {
        if is_moved(key, value) {
            moved.push(format!("{key}: {}", go_display(value)));
        } else {
            out.insert(key.clone(), child(key, value));
        }
    }
    if is_object_schema(&out) {
        out.insert("additionalProperties".to_owned(), Value::Bool(false));
    }
    if !moved.is_empty() {
        moved.sort_unstable();
        let mut note = format!("{{{}}}", moved.join(", "));
        if let Some(Value::String(desc)) = out.get("description")
            && !desc.is_empty()
        {
            note = format!("{desc} {note}");
        }
        out.insert("description".to_owned(), Value::String(note));
    }
    out
}

#[expect(
    clippy::float_cmp,
    reason = "exact JSON literals 0 and 1, as Go compares them"
)]
fn is_moved(key: &str, value: &Value) -> bool {
    match key {
        "minItems" => !matches!(value.as_f64(), Some(n) if n == 0.0 || n == 1.0),
        "format" => !value
            .as_str()
            .is_some_and(|f| SUPPORTED_FORMATS.contains(&f)),
        _ => UNSUPPORTED_KEYWORDS.contains(&key),
    }
}

/// Rewrites the subschemas held under `key`; other values are copied.
fn child(key: &str, value: &Value) -> Value {
    let sub = |v: &Value| match v {
        Value::Object(m) => Value::Object(rewrite(m)),
        other => other.clone(),
    };
    match value {
        Value::Object(map) if CHILD_MAPS.contains(&key) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), sub(v))).collect())
        }
        Value::Object(map) if CHILD_SCHEMAS.contains(&key) => Value::Object(rewrite(map)),
        Value::Array(items) if CHILD_LISTS.contains(&key) => {
            Value::Array(items.iter().map(sub).collect())
        }
        other => other.clone(),
    }
}

/// Whether `schema` describes an object, by `type` or by declaring
/// `properties`.
fn is_object_schema(schema: &Map<String, Value>) -> bool {
    if schema.contains_key("properties") {
        return true;
    }
    match schema.get("type") {
        Some(Value::String(t)) => t == "object",
        Some(Value::Array(types)) => types.iter().any(|t| t == "object"),
        _ => false,
    }
}

/// Formats a value the way Go's `%v` prints decoded JSON, so the moved
/// constraint notes read the same as the reference: numbers without a
/// trailing `.0`, strings unquoted, arrays as `[a b]`.
fn go_display(value: &Value) -> String {
    match value {
        Value::Null => "<nil>".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if f.fract() == 0.0 && f.abs() < 1e21 => format!("{f:.0}"),
            Some(f) => f.to_string(),
            None => n.to_string(),
        },
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().map(go_display).collect();
            format!("[{}]", inner.join(" "))
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            let inner: Vec<String> = entries
                .iter()
                .map(|(k, v)| format!("{k}:{}", go_display(v)))
                .collect();
            format!("map[{}]", inner.join(" "))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn closes_objects_and_moves_constraints() {
        let got = structured_schema(&json!({
            "type": "object",
            "properties": {
                "n": {"type": "integer", "minimum": 1, "maximum": 2.5},
                "tags": {"type": "array", "minItems": 1, "items": {"type": "string", "format": "iri"}}
            }
        }));
        assert_eq!(
            got,
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "n": {"type": "integer", "description": "{maximum: 2.5, minimum: 1}"},
                    "tags": {"type": "array", "minItems": 1,
                             "items": {"type": "string", "description": "{format: iri}"}}
                }
            })
        );
    }

    #[test]
    fn go_display_matches_percent_v() {
        assert_eq!(go_display(&json!(150.0)), "150");
        assert_eq!(go_display(&json!(0.5)), "0.5");
        assert_eq!(go_display(&json!([1, "a", true])), "[1 a true]");
        assert_eq!(go_display(&json!({"b": 1, "a": null})), "map[a:<nil> b:1]");
    }
}
