//! Names and input schemas as every supported provider accepts them.

use serde_json::{Map, Value};
use suada_tools::ToolSchema;

use crate::content::clip;
use crate::error::SkipReason;

/// The tightest tool-name limit among the supported providers.
const MAX_NAME: usize = 64;

/// The plan-mode tool the agent crate offers (not a dependency here). A
/// remote tool of that name would be taken for the agent's own.
const EXIT_PLAN_MODE: &str = "exit_plan_mode";

/// Deepest nesting of subschemas.
const MAX_DEPTH: usize = 32;

/// Keywords Anthropic refuses at the root of an input schema.
const ROOT_REFUSED: [&str; 8] = [
    "allOf", "anyOf", "oneOf", "not", "enum", "if", "then", "else",
];

/// The name the model calls a remote tool by: every character outside
/// `[a-zA-Z0-9_-]` becomes `_`, and a name that starts with neither a letter
/// nor `_` gets a `_` in front.
pub(crate) fn tool_name(prefix: &str, remote: &str) -> Result<String, SkipReason> {
    if remote.is_empty() {
        return Err(SkipReason::EmptyName);
    }
    let mut name = String::with_capacity(prefix.len() + remote.len() + 1);
    for c in prefix.chars().chain(remote.chars()) {
        if name.is_empty() && (c == '-' || c.is_ascii_digit()) {
            name.push('_');
        }
        let valid = c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
        name.push(if valid { c } else { '_' });
    }
    if name.len() > MAX_NAME {
        return Err(SkipReason::NameTooLong(clip(&name)));
    }
    if name == EXIT_PLAN_MODE {
        return Err(SkipReason::ReservedName(name));
    }
    Ok(name)
}

/// The server's input schema, checked against what providers refuse. One
/// refused tool fails the whole request, so it is better left out.
pub(crate) fn input_schema(mut root: Map<String, Value>) -> Result<ToolSchema, SkipReason> {
    match root.get("type") {
        None => {
            root.insert("type".to_owned(), "object".into());
        }
        Some(Value::String(t)) if t == "object" => {}
        Some(_) => return Err(SkipReason::InvalidSchema(r#"type is not "object""#)),
    }
    // Absent or null, OpenAI refuses the root of an object schema.
    let properties = root.entry("properties").or_insert(Value::Null);
    if properties.is_null() {
        *properties = Value::Object(Map::new());
    }
    let Value::Object(properties) = properties else {
        return Err(SkipReason::InvalidSchema("properties is not an object"));
    };
    // Anthropic's rule for parameter names; nested ones are not checked.
    if let Some(name) = properties.keys().find(|k| !is_parameter_name(k)) {
        return Err(SkipReason::ParameterName(clip(name)));
    }
    if let Some(keyword) = ROOT_REFUSED.into_iter().find(|k| root.contains_key(*k)) {
        return Err(SkipReason::RootKeyword(keyword));
    }
    keep_required_names(&mut root);
    give_arrays_items(&mut root, 0)?;
    ToolSchema::from_value(&Value::Object(root))
        .map_err(|_| SkipReason::InvalidSchema("not a JSON Schema object"))
}

fn is_parameter_name(name: &str) -> bool {
    (1..=MAX_NAME).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Drops what is not a name from `required`, or all of it when it is not a
/// list.
fn keep_required_names(root: &mut Map<String, Value>) {
    match root.get_mut("required") {
        None => {}
        Some(Value::Array(names)) => names.retain(Value::is_string),
        Some(_) => {
            root.remove("required");
        }
    }
}

/// Walks the subschemas, giving an array schema without `items`, which
/// `OpenAI` refuses, `"items": {}`: any item, as before.
fn give_arrays_items(schema: &mut Map<String, Value>, depth: usize) -> Result<(), SkipReason> {
    if depth > MAX_DEPTH {
        return Err(SkipReason::SchemaTooDeep);
    }
    if !schema.contains_key("items") && schema.get("type").is_some_and(is_array_type) {
        schema.insert("items".to_owned(), Value::Object(Map::new()));
    }
    for (keyword, value) in schema.iter_mut() {
        match (keyword.as_str(), value) {
            (
                "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas",
                Value::Object(named),
            ) => walk(named.values_mut(), depth)?,
            (
                "items"
                | "additionalProperties"
                | "propertyNames"
                | "contains"
                | "not"
                | "if"
                | "then"
                | "else"
                | "unevaluatedItems"
                | "unevaluatedProperties",
                value @ Value::Object(_),
            ) => walk(std::iter::once(value), depth)?,
            // `items` may be a list up to draft 2019-09.
            ("allOf" | "anyOf" | "oneOf" | "prefixItems" | "items", Value::Array(list)) => {
                walk(list.iter_mut(), depth)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn walk<'a>(schemas: impl Iterator<Item = &'a mut Value>, depth: usize) -> Result<(), SkipReason> {
    schemas
        .filter_map(Value::as_object_mut)
        .try_for_each(|s| give_arrays_items(s, depth + 1))
}

fn is_array_type(ty: &Value) -> bool {
    match ty {
        Value::String(t) => t == "array",
        Value::Array(types) => types.iter().any(|t| t == "array"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn schema(value: Value) -> Result<Value, SkipReason> {
        let Value::Object(root) = value else {
            panic!("not an object")
        };
        input_schema(root).map(|s| s.to_value())
    }

    #[test]
    fn names_are_made_safe_for_every_provider() {
        for (prefix, remote, want) in [
            ("", "read_file", "read_file"),
            ("fs_", "read.file", "fs_read_file"),
            ("", "1st", "_1st"),
            ("", "-x", "_-x"),
            ("", "tìm", "t_m"),
            ("9", "a", "_9a"),
        ] {
            assert_eq!(tool_name(prefix, remote).as_deref(), Ok(want));
        }
        assert_eq!(tool_name("a_", ""), Err(SkipReason::EmptyName));
        assert!(tool_name("", &"a".repeat(64)).is_ok());
        assert!(matches!(
            tool_name("", &"a".repeat(65)),
            Err(SkipReason::NameTooLong(_))
        ));
        assert!(matches!(
            tool_name("exit_", "plan mode"),
            Err(SkipReason::ReservedName(_))
        ));
    }

    #[test]
    fn a_bare_schema_becomes_an_object_with_no_parameters() {
        let want = json!({"type": "object", "properties": {}});
        assert_eq!(schema(json!({})), Ok(want.clone()));
        assert_eq!(schema(json!({"properties": null})), Ok(want));
    }

    #[test]
    fn arrays_without_items_get_any_item_at_every_level() {
        let got = schema(json!({
            "type": "object",
            "properties": {
                "a": {"type": ["array", "null"]},
                "b": {"anyOf": [{"type": "array"}, {"type": "string"}]},
                "c": {"if": {"type": "array"}},
            },
            "$defs": {"d": {"items": [{"type": "array"}]}},
        }))
        .unwrap();
        assert_eq!(got["properties"]["a"]["items"], json!({}));
        assert_eq!(got["properties"]["b"]["anyOf"][0]["items"], json!({}));
        assert_eq!(got["properties"]["c"]["if"]["items"], json!({}));
        assert_eq!(got["$defs"]["d"]["items"][0]["items"], json!({}));
    }

    #[test]
    fn what_a_provider_would_refuse_is_skipped() {
        for (value, want) in [
            (
                json!({"type": "string"}),
                SkipReason::InvalidSchema(r#"type is not "object""#),
            ),
            (
                json!({"properties": [1]}),
                SkipReason::InvalidSchema("properties is not an object"),
            ),
            (json!({"anyOf": []}), SkipReason::RootKeyword("anyOf")),
            (
                json!({"properties": {"uids[]": {}}}),
                SkipReason::ParameterName("uids[]".to_owned()),
            ),
        ] {
            assert_eq!(schema(value), Err(want));
        }
    }

    #[test]
    fn nesting_is_bounded() {
        // `levels` schemas under the root's own (depth 0).
        let nested = |levels: usize| {
            let mut value = json!({});
            for _ in 0..levels {
                value = json!({"not": value});
            }
            // The outermost is the property's schema, at depth 1.
            schema(json!({"properties": {"p": value}}))
        };
        assert!(nested(MAX_DEPTH - 1).is_ok());
        assert_eq!(nested(MAX_DEPTH), Err(SkipReason::SchemaTooDeep));
    }

    #[test]
    fn required_keeps_only_names() {
        let got = schema(json!({"required": ["a", 1]})).unwrap();
        assert_eq!(got["required"], json!(["a"]));
        let got = schema(json!({"required": "a"})).unwrap();
        assert!(got.get("required").is_none());
    }
}
