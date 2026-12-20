//! Rewrites a JSON Schema into the subset Gemini documents for
//! `parametersJsonSchema` and `responseJsonSchema`.
//!
//! An allowlist, not a denylist: what Google lists is kept, what it does
//! not is left out, so a keyword nobody thought of cannot fail a request.
//! Constraints Gemini does not enforce move into the description, so the
//! model still reads them. Key order is kept: the model writes an object's
//! fields in the order its schema lists them.

use std::fmt::{self, Write as _};

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, Serializer};
use serde_json::Value;
use serde_json::value::RawValue;

/// Keywords Gemini documents, kept as they are or rewritten below.
const KEPT: &[&str] = &[
    "$id",
    "$defs",
    "$ref",
    "$anchor",
    "type",
    "format",
    "title",
    "description",
    "enum",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "anyOf",
    "oneOf",
    "properties",
    "additionalProperties",
    "required",
    "propertyOrdering",
];

/// Constraints left out but quoted in the description, so the model still
/// aims for them. Anything else not [`KEPT`] is dropped silently: metadata
/// (`$schema`, `examples`) and combinators Gemini does not take (`allOf`,
/// `not`, `if`), whose meaning a note would not carry.
const NOTED: &[&str] = &[
    "pattern",
    "minLength",
    "maxLength",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "default",
];

/// A JSON value with objects in source order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    Object(Vec<(String, Json)>),
    Array(Vec<Json>),
    Scalar(Value),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Scalar(Value::String(s)) => Some(s),
            _ => None,
        }
    }

    fn is_string_or_number(&self) -> bool {
        matches!(self, Self::Scalar(Value::String(_) | Value::Number(_)))
    }
}

/// `schema` as Gemini accepts it. Input that does not parse as JSON is
/// returned as is, for the API to judge.
pub(crate) fn sanitize(schema: &RawValue) -> Json {
    match serde_json::from_str::<Json>(schema.get()) {
        Ok(json) => rewrite(json),
        Err(_) => Json::Scalar(serde_json::from_str(schema.get()).unwrap_or(Value::Null)),
    }
}

/// One schema, and through it every subschema.
fn rewrite(schema: Json) -> Json {
    let Json::Object(fields) = schema else {
        return schema; // `true`, `false`
    };
    // A reference may carry no sibling but `$` keywords.
    let has_ref = fields.iter().any(|(k, _)| k == "$ref");
    let required = if has_ref { None } else { required(&fields) };
    let mut out = Vec::with_capacity(fields.len());
    let mut notes = Vec::new();
    for (key, value) in fields {
        if has_ref && !key.starts_with('$') && key != "definitions" {
            continue;
        }
        match key.as_str() {
            "properties" => out.push((key, rewrite_map(value))),
            // `definitions` is an older name for `$defs`; with both, one
            // `$defs` holds all (references to either are rewritten).
            "$defs" | "definitions" => add_defs(&mut out, rewrite_map(value)),
            "$ref" => out.push((key, reference(value))),
            // A list of `items` is a tuple, in the older drafts' spelling.
            "items" if matches!(value, Json::Array(_)) => {
                out.push(("prefixItems".to_owned(), rewrite_list(value)));
            }
            "items" | "additionalProperties" => out.push((key, rewrite(value))),
            "anyOf" | "oneOf" | "prefixItems" => out.push((key, rewrite_list(value))),
            "enum" => {
                if let Some(values) = enum_values(value) {
                    out.push((key, values));
                }
            }
            // One allowed value: an enum of one, when Gemini can hold it.
            "const" if value.is_string_or_number() => {
                out.push(("enum".to_owned(), Json::Array(vec![value])));
            }
            "required" => {} // filtered above, written last
            k if KEPT.contains(&k) => out.push((key, value)),
            k if NOTED.contains(&k) => notes.push((key, value)),
            _ => {}
        }
    }
    if let Some(required) = required {
        out.push(("required".to_owned(), required));
    }
    if !notes.is_empty() {
        describe(&mut out, notes);
    }
    Json::Object(out)
}

/// Adds definitions to the schema's one `$defs`.
fn add_defs(out: &mut Vec<(String, Json)>, defs: Json) {
    let existing = out.iter_mut().find(|(k, _)| k == "$defs");
    match (existing, defs) {
        (Some((_, Json::Object(have))), Json::Object(more)) => {
            for (name, schema) in more {
                if !have.iter().any(|(n, _)| *n == name) {
                    have.push((name, schema));
                }
            }
        }
        (Some(_), _) => {}
        (None, defs) => out.push(("$defs".to_owned(), defs)),
    }
}

fn rewrite_map(value: Json) -> Json {
    match value {
        Json::Object(fields) => Json::Object(
            fields
                .into_iter()
                .map(|(name, schema)| (name, rewrite(schema)))
                .collect(),
        ),
        other => other,
    }
}

fn rewrite_list(value: Json) -> Json {
    match value {
        Json::Array(items) => Json::Array(items.into_iter().map(rewrite).collect()),
        other => other,
    }
}

/// A reference with each `definitions` step spelled `$defs`, as the
/// definitions themselves are; a property named `definitions` keeps its
/// name.
fn reference(value: Json) -> Json {
    let Some(path) = value.as_str() else {
        return value;
    };
    if !path.contains("/definitions") {
        return value;
    }
    let mut out = String::with_capacity(path.len() + 8);
    let mut previous = "";
    for (i, step) in path.split('/').enumerate() {
        if i > 0 {
            out.push('/');
        }
        let renamed = step == "definitions"
            && i > 0
            && !matches!(previous, "properties" | "$defs" | "definitions");
        out.push_str(if renamed { "$defs" } else { step });
        previous = step;
    }
    Json::Scalar(Value::String(out))
}

/// The strings and numbers of an enum, which is all Gemini takes; `None`
/// when that leaves nothing. A `null` among them (an optional enum) is
/// carried by the `type` list instead.
fn enum_values(value: Json) -> Option<Json> {
    let Json::Array(values) = value else {
        return None;
    };
    let kept: Vec<Json> = values
        .into_iter()
        .filter(Json::is_string_or_number)
        .collect();
    (!kept.is_empty()).then_some(Json::Array(kept))
}

/// The required names that have a property: Gemini refuses a request
/// naming one that does not. `None` when none is left.
fn required(fields: &[(String, Json)]) -> Option<Json> {
    let field = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let Some(Json::Array(names)) = field("required") else {
        return None;
    };
    let props = field("properties");
    let kept: Vec<Json> = names
        .iter()
        .filter(|name| {
            name.as_str()
                .is_some_and(|n| props.and_then(|p| p.get(n)).is_some())
        })
        .cloned()
        .collect();
    (!kept.is_empty()).then_some(Json::Array(kept))
}

/// Appends `{keyword: value, …}` to the description, sorted by keyword.
fn describe(out: &mut Vec<(String, Json)>, mut notes: Vec<(String, Json)>) {
    notes.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    let mut text = String::from("{");
    for (i, (key, value)) in notes.iter().enumerate() {
        if i > 0 {
            text.push_str(", ");
        }
        let value = serde_json::to_string(value).unwrap_or_default();
        let _ = write!(text, "{key}: {value}");
    }
    text.push('}');
    match out.iter_mut().find(|(k, _)| k == "description") {
        Some((_, Json::Scalar(Value::String(desc)))) => {
            desc.push_str("\n\n");
            desc.push_str(&text);
        }
        _ => out.push(("description".to_owned(), Json::Scalar(Value::String(text)))),
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Object(fields) => s.collect_map(fields.iter().map(|(k, v)| (k, v))),
            Self::Array(items) => s.collect_seq(items),
            Self::Scalar(value) => value.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct InOrder;

        impl<'de> Visitor<'de> for InOrder {
            type Value = Json;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("JSON")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut fields = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some(entry) = map.next_entry()? {
                    fields.push(entry);
                }
                Ok(Json::Object(fields))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }

            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Scalar(v.into()))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Scalar(v.into()))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Scalar(v.into()))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(Json::Scalar(v.into()))
            }

            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::Scalar(v.into()))
            }

            fn visit_string<E>(self, v: String) -> Result<Json, E> {
                Ok(Json::Scalar(v.into()))
            }

            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Scalar(Value::Null))
            }
        }

        d.deserialize_any(InOrder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(schema: &str) -> String {
        let raw = RawValue::from_string(schema.to_owned()).unwrap();
        serde_json::to_string(&sanitize(&raw)).unwrap()
    }

    #[test]
    fn required_names_without_a_property_are_dropped_everywhere() {
        let got = run(r#"{"type":"object","properties":{"a":{"type":"string"},
            "o":{"type":"object","properties":{"x":{}},"required":["x","gone"]}},"required":["ghost","a"]}"#);
        assert_eq!(
            got,
            r#"{"type":"object","properties":{"a":{"type":"string"},"o":{"type":"object","properties":{"x":{}},"required":["x"]}},"required":["a"]}"#
        );
        let none = run(r#"{"type":"object","required":["ghost"]}"#);
        assert_eq!(none, r#"{"type":"object"}"#);
    }

    #[test]
    fn a_reference_keeps_no_required_list() {
        let got = run(
            r##"{"$ref":"#/$defs/A","properties":{"a":{}},"required":["a"],"$defs":{"A":{"type":"string"}}}"##,
        );
        assert_eq!(
            got,
            r##"{"$ref":"#/$defs/A","$defs":{"A":{"type":"string"}}}"##
        );
    }

    #[test]
    fn both_spellings_of_definitions_join_one_defs() {
        let got = run(
            r##"{"definitions":{"A":{"type":"string"}},"$defs":{"B":{"type":"integer"}},"anyOf":[{"$ref":"#/definitions/A"},{"$ref":"#/$defs/B"}]}"##,
        );
        assert_eq!(
            got,
            r##"{"$defs":{"A":{"type":"string"},"B":{"type":"integer"}},"anyOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/B"}]}"##
        );
    }

    #[test]
    fn nested_definitions_are_referenced_by_their_new_name() {
        let got = run(
            r##"{"type":"object","properties":{"p":{"definitions":{"X":{"type":"string"}},"$ref":"#/properties/p/definitions/X"},"definitions":{"$ref":"#/properties/definitions"}}}"##,
        );
        assert_eq!(
            got,
            r##"{"type":"object","properties":{"p":{"$defs":{"X":{"type":"string"}},"$ref":"#/properties/p/$defs/X"},"definitions":{"$ref":"#/properties/definitions"}}}"##
        );
    }

    #[test]
    fn a_tuple_of_items_is_sanitized_as_prefix_items() {
        let got =
            run(r#"{"type":"array","items":[{"type":"string","pattern":"^a"},{"const":true}]}"#);
        assert_eq!(
            got,
            r#"{"type":"array","prefixItems":[{"type":"string","description":"{pattern: \"^a\"}"},{}]}"#
        );
    }

    #[test]
    fn untyped_and_any_of_properties_are_kept_in_source_order() {
        let got = run(
            r#"{"type":"object","properties":{"z":{"description":"anything"},
            "a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["z","a"]}"#,
        );
        assert_eq!(
            got,
            r#"{"type":"object","properties":{"z":{"description":"anything"},"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["z","a"]}"#
        );
    }

    #[test]
    fn unlisted_keywords_go_and_constraints_become_notes() {
        let got = run(
            r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"string",
            "description":"A slug","pattern":"^[a-z]+$","maxLength":20,"examples":["ab"],"not":{"const":"x"}}"#,
        );
        assert_eq!(
            got,
            r#"{"type":"string","description":"A slug\n\n{maxLength: 20, pattern: \"^[a-z]+$\"}"}"#
        );
        let bare = run(r#"{"type":"integer","multipleOf":5}"#);
        assert_eq!(
            bare,
            r#"{"type":"integer","description":"{multipleOf: 5}"}"#
        );
    }

    #[test]
    fn references_lose_their_siblings_and_definitions_become_defs() {
        let got = run(
            r##"{"type":"object","properties":{"p":{"$ref":"#/definitions/P","description":"who"}},
            "definitions":{"P":{"type":"object","properties":{"n":{"type":"string","const":"x"}}}}}"##,
        );
        assert_eq!(
            got,
            r##"{"type":"object","properties":{"p":{"$ref":"#/$defs/P"}},"$defs":{"P":{"type":"object","properties":{"n":{"type":"string","enum":["x"]}}}}}"##
        );
    }

    #[test]
    fn enums_keep_strings_and_numbers_only() {
        let got = run(r#"{"type":["string","null"],"enum":["a",null,2,true]}"#);
        assert_eq!(got, r#"{"type":["string","null"],"enum":["a",2]}"#);
        assert_eq!(run(r#"{"enum":[null]}"#), "{}");
        assert_eq!(
            run(r#"{"type":"boolean","const":true}"#),
            r#"{"type":"boolean"}"#
        );
    }

    #[test]
    fn subschemas_everywhere_are_rewritten() {
        let got = run(
            r#"{"type":"array","items":{"type":"object","additionalProperties":{"type":"string","pattern":"x"}},
            "prefixItems":[{"type":"string","minLength":1}]}"#,
        );
        assert_eq!(
            got,
            r#"{"type":"array","items":{"type":"object","additionalProperties":{"type":"string","description":"{pattern: \"x\"}"}},"prefixItems":[{"type":"string","description":"{minLength: 1}"}]}"#
        );
        assert_eq!(run("true"), "true");
        assert_eq!(
            run(r#"{"type":"object","additionalProperties":false}"#),
            r#"{"type":"object","additionalProperties":false}"#
        );
    }
}
