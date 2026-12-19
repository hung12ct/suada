//! Structured output: the schema both APIs take, rewritten into the subset
//! strict mode enforces.

use std::borrow::Cow;
use std::fmt;

use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_core::{LlmError, StructuredOutput};

use crate::config::{JsonMode, Settings};

/// The `json_schema` format, as both APIs spell it.
#[derive(Debug, Serialize)]
pub(crate) struct OutputFormat<'a> {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    schema: Cow<'a, RawValue>,
    /// Always sent: left out, the Responses API takes it as true and
    /// refuses a schema with no strict form.
    strict: bool,
}

impl<'a> OutputFormat<'a> {
    /// The format to ask for `output` in, or `None` when the endpoint takes
    /// only the `json_object` one.
    pub(crate) fn new(
        settings: &Settings,
        output: &'a StructuredOutput,
    ) -> Result<Option<Self>, LlmError> {
        match settings.json_mode {
            JsonMode::Schema => {}
            JsonMode::Object => return Ok(None),
            JsonMode::Unsupported => {
                let detail = "structured output was requested, but this endpoint declares no JSON \
                              mode: set OpenAiBuilder::json_mode to the one it implements";
                return Err(settings.invalid_request(detail.to_owned()));
            }
        }
        let strict = output.strict.then(|| strict(&output.schema)).flatten();
        Ok(Some(Self {
            name: schema_name(&output.name),
            description: output.description.as_deref(),
            strict: strict.is_some(),
            schema: strict.map_or(Cow::Borrowed(&*output.schema), Cow::Owned),
        }))
    }
}

/// A JSON object in source order, its values unparsed. `serde_json::Map`
/// would sort it, and the model writes an object's fields in the order the
/// schema lists them: reasoning declared before the answer has to come first.
#[derive(Debug, Default)]
struct Object(Vec<(String, Json)>);

/// One unparsed value.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
struct Json(Box<RawValue>);

impl Json {
    /// `value` as JSON; `None` only for what JSON cannot hold.
    fn new(value: &impl Serialize) -> Option<Self> {
        serde_json::value::to_raw_value(value).ok().map(Self)
    }

    fn read<'a, T: Deserialize<'a>>(&'a self) -> Option<T> {
        serde_json::from_str(self.0.get()).ok()
    }
}

impl Object {
    fn parse(json: &RawValue) -> Option<Self> {
        serde_json::from_str(json.get()).ok()
    }

    fn get(&self, key: &str) -> Option<&Json> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn has(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Replaces `key` in place, or adds it at the end.
    fn set(&mut self, key: &str, value: &impl Serialize) -> Option<()> {
        let value = Json::new(value)?;
        match self.0.iter_mut().find(|(k, _)| k == key) {
            Some((_, old)) => *old = value,
            None => self.0.push((key.to_owned(), value)),
        }
        Some(())
    }

    fn remove(&mut self, key: &str) -> Option<Json> {
        let at = self.0.iter().position(|(k, _)| k == key)?;
        Some(self.0.remove(at).1)
    }

    /// The names in `type`, which is one or a list.
    fn types(&self) -> Vec<String> {
        match self.get("type").and_then(Json::read::<Value>) {
            Some(Value::String(one)) => vec![one],
            Some(Value::Array(many)) => many
                .iter()
                .filter_map(|t| t.as_str().map(str::to_owned))
                .collect(),
            _ => Vec::new(),
        }
    }
}

impl Serialize for Object {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().map(|(k, v)| (k, v)))
    }
}

impl<'de> Deserialize<'de> for Object {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct InOrder;

        impl<'de> Visitor<'de> for InOrder {
            type Value = Object;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Object, A::Error> {
                let mut out = Vec::new();
                while let Some((key, value)) = map.next_entry()? {
                    out.push((key, value));
                }
                Ok(Object(out))
            }
        }

        d.deserialize_map(InOrder)
    }
}

/// The string formats strict mode knows; others say nothing it enforces.
const FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
];

/// Keywords that describe a schema without constraining it, and that strict
/// mode does not document.
const ANNOTATIONS: &[&str] = &[
    "$comment",
    "$id",
    "deprecated",
    "examples",
    "readOnly",
    "writeOnly",
];

/// `schema` as strict mode accepts it, or `None` when it has no strict
/// form: a map with free keys, a field of any type, a union at the root, or
/// a keyword the mode does not document (`uniqueItems`, a tuple's
/// `prefixItems`). Such a schema is sent without strict mode instead of
/// failing the request.
///
/// Strict mode wants every property required, so an optional one becomes
/// nullable, as `OpenAI` documents; one with a `default` stays as it is,
/// since its type need not take a null, and the default moves to the
/// description.
fn strict(schema: &RawValue) -> Option<Box<RawValue>> {
    let root = Object::parse(schema)?;
    let is_object = root.types() == ["object"];
    if !is_object || root.has("anyOf") || root.has("oneOf") {
        return None;
    }
    Json::new(&rewrite(&root)?).map(|json| json.0)
}

fn rewrite(schema: &Object) -> Option<Object> {
    if schema.has("$ref") {
        return reference(schema);
    }
    let mut out = Object::default();
    for (key, value) in &schema.0 {
        match key.as_str() {
            // Written below, for objects.
            "required" => {}
            "additionalProperties" if value.read() == Some(false) => {}
            "default" => note_default(&mut out, schema, value)?,
            "description" if schema.has("default") => {}
            "format" => {
                let known = value.read::<String>();
                if known.is_some_and(|f| FORMATS.contains(&f.as_str())) {
                    out.0.push((key.clone(), value.clone()));
                }
            }
            "properties" => out.set(key, &properties(schema, &value.read()?)?)?,
            "$defs" | "definitions" => {
                let mut defs = Object::default();
                for (name, def) in &value.read::<Object>()?.0 {
                    defs.set(name, &rewrite(&def.read()?)?)?;
                }
                out.set(key, &defs)?;
            }
            "anyOf" | "oneOf" => {
                let options = value.read::<Vec<Object>>()?;
                let options = options.iter().map(rewrite).collect::<Option<Vec<_>>>()?;
                out.set("anyOf", &options)?;
            }
            "items" => out.set(key, &rewrite(&value.read()?)?)?,
            "type" | "enum" | "const" | "title" | "description" | "$schema" | "pattern"
            | "minLength" | "maxLength" | "multipleOf" | "minimum" | "maximum"
            | "exclusiveMinimum" | "exclusiveMaximum" | "minItems" | "maxItems" => {
                out.0.push((key.clone(), value.clone()));
            }
            key if ANNOTATIONS.contains(&key) => {}
            _ => return None,
        }
    }
    if !out.has("type") && !out.has("anyOf") {
        let types = literal_types(schema)?;
        out.set("type", &types)?;
    }
    let types = out.types();
    if types.iter().any(|t| t == "array") && !out.has("items") {
        return None;
    }
    if types.iter().any(|t| t == "object") {
        // An object with no declared properties takes any: there is
        // nothing for strict mode to enforce but emptiness.
        let props = out.get("properties")?.read::<Object>()?;
        let names: Vec<&str> = props.0.iter().map(|(name, _)| name.as_str()).collect();
        out.set("required", &names)?;
        out.set("additionalProperties", &false)?;
    }
    Some(out)
}

/// A `$ref`, which takes no keyword beside it: what a field adds to a named
/// type (its description, a default) goes around it.
fn reference(schema: &Object) -> Option<Object> {
    let mut target = Object::default();
    let mut out = Object::default();
    for (key, value) in &schema.0 {
        match key.as_str() {
            "$ref" => target.0.push((key.clone(), value.clone())),
            "default" => note_default(&mut out, schema, value)?,
            "description" if schema.has("default") => {}
            "description" | "title" => out.0.push((key.clone(), value.clone())),
            key if ANNOTATIONS.contains(&key) => {}
            _ => return None,
        }
    }
    if out.0.is_empty() {
        return Some(target);
    }
    out.set("anyOf", &[target])?;
    Some(out)
}

/// The type of the values an `enum` or `const` lists, which strict mode
/// wants spelled out. `None` when they have none in common, or there are no
/// values: strict mode has no "anything".
fn literal_types(schema: &Object) -> Option<Value> {
    let values = match schema.get("enum") {
        Some(list) => list.read::<Vec<Value>>()?,
        None => vec![schema.get("const")?.read()?],
    };
    let mut types: Vec<&str> = Vec::new();
    for value in &values {
        let name = match value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::String(_) => "string",
            Value::Number(n) if n.is_f64() => "number",
            Value::Number(_) => "integer",
            Value::Array(_) | Value::Object(_) => return None,
        };
        if !types.contains(&name) {
            types.push(name);
        }
    }
    match types[..] {
        [one] => Some(one.into()),
        [_, "null"] | ["null", _] => Some(json!(types)),
        _ => None,
    }
}

fn properties(schema: &Object, props: &Object) -> Option<Object> {
    let required = match schema.get("required") {
        Some(names) => names.read::<Vec<String>>()?,
        None => Vec::new(),
    };
    let mut out = Object::default();
    for (name, prop) in &props.0 {
        let prop = prop.read::<Object>()?;
        let mut rewritten = rewrite(&prop)?;
        let no_default = prop.get("default").is_none_or(|d| d.0.get() == "null");
        if !required.contains(name) && no_default {
            rewritten = nullable(rewritten)?;
        }
        out.set(name, &rewritten)?;
    }
    Some(out)
}

/// `schema`, also accepting null.
fn nullable(mut schema: Object) -> Option<Object> {
    let null = json!({"type": "null"});
    if let Some(options) = schema.get("anyOf") {
        let mut options = options.read::<Vec<Json>>()?;
        if !options.iter().any(|o| o.read().as_ref() == Some(&null)) {
            options.push(Json::new(&null)?);
        }
        schema.set("anyOf", &options)?;
        return Some(schema);
    }
    if schema.has("$ref") || schema.has("const") {
        let description = schema.remove("description");
        let mut out = Object::default();
        out.set("anyOf", &[Json::new(&schema)?, Json::new(&null)?])?;
        out.0
            .extend(description.map(|d| ("description".to_owned(), d)));
        return Some(out);
    }
    if let Some(values) = schema.get("enum") {
        let mut values = values.read::<Vec<Json>>()?;
        if !values.iter().any(|v| v.0.get() == "null") {
            values.push(Json::new(&())?);
        }
        schema.set("enum", &values)?;
    }
    let mut types = schema.types();
    if !types.iter().any(|t| t == "null") {
        types.push("null".to_owned());
        schema.set("type", &types)?;
    }
    Some(schema)
}

/// Writes the description with the default in it: strict mode has no
/// `default`, and the model should still know what leaving a field alone
/// would have meant.
fn note_default(out: &mut Object, schema: &Object, default: &Json) -> Option<()> {
    let description = schema.get("description").and_then(Json::read::<String>);
    let note = match (description, default.0.get()) {
        (None, "null") => return Some(()),
        (Some(text), "null") => text,
        (None, value) => format!("Default: {value}."),
        (Some(text), value) => format!("{text} Default: {value}."),
    };
    out.set("description", &note)
}

/// A tool's parameters as the API takes them: it refuses a schema whose
/// root is not an object, or is one without `properties`, which is how a
/// tool with no arguments looks.
pub(crate) fn parameters(schema: &RawValue) -> Cow<'_, RawValue> {
    #[derive(Deserialize)]
    struct Root<'a> {
        #[serde(default, borrow, rename = "type")]
        kind: Option<&'a RawValue>,
        #[serde(default, borrow)]
        properties: Option<&'a RawValue>,
    }
    let root = serde_json::from_str::<Root<'_>>(schema.get());
    if root.is_ok_and(|r| r.kind.is_some() && r.properties.is_some()) {
        return Cow::Borrowed(schema);
    }
    completed(schema).map_or(Cow::Borrowed(schema), Cow::Owned)
}

fn completed(schema: &RawValue) -> Option<Box<RawValue>> {
    let mut root = Object::parse(schema)?;
    if !root.has("type") {
        root.set("type", &"object")?;
    }
    if !root.has("properties") {
        root.set("properties", &json!({}))?;
    }
    Json::new(&root).map(|json| json.0)
}

/// `name` as the API allows it: `[A-Za-z0-9_-]`, 1 to 64 characters.
fn schema_name(name: &str) -> String {
    let allowed = |c: &char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
    let name: String = name.chars().filter(allowed).take(64).collect();
    if name.is_empty() {
        "response".to_owned()
    } else {
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(schema: &Value) -> Box<RawValue> {
        serde_json::value::to_raw_value(schema).unwrap()
    }

    /// [`super::strict`], compared as a value: its order is tested apart.
    fn strict(schema: &Value) -> Option<Value> {
        let schema = super::strict(&raw(schema))?;
        Some(serde_json::from_str(schema.get()).unwrap())
    }

    #[test]
    fn optional_fields_become_required_and_nullable() {
        let got = strict(&json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Full name"},
                "age": {"type": "integer", "format": "uint32", "minimum": 0},
                "mood": {"type": "string", "enum": ["up", "down"]},
                "pet": {"$ref": "#/$defs/pet", "description": "A pet"},
                "limit": {"type": "integer", "default": 10, "description": "Page size."},
                "when": {"type": "string", "format": "date", "default": null},
                "either": {"oneOf": [{"type": "string"}, {"type": "number"}]}
            },
            "required": ["name"],
            "$defs": {"pet": {"type": "object", "properties": {"kind": {"const": "cat"}}}}
        }))
        .unwrap();
        let nil = json!({"type": "null"});
        assert_eq!(
            got["properties"],
            json!({
                "name": {"type": "string", "description": "Full name"},
                "age": {"type": ["integer", "null"], "minimum": 0},
                "mood": {"type": ["string", "null"], "enum": ["up", "down", null]},
                "pet": {"anyOf": [{"$ref": "#/$defs/pet"}, nil], "description": "A pet"},
                "limit": {"type": "integer", "description": "Page size. Default: 10."},
                "when": {"type": ["string", "null"], "format": "date"},
                "either": {"anyOf": [{"type": "string"}, {"type": "number"}, nil]}
            })
        );
        let mut required: Vec<_> = got["required"].as_array().unwrap().clone();
        required.sort_by_key(ToString::to_string);
        let want = ["age", "either", "limit", "mood", "name", "pet", "when"];
        assert_eq!(required, want);
        assert_eq!(got["additionalProperties"], false);
        assert_eq!(
            got["$defs"]["pet"],
            json!({
                "type": "object",
                "properties": {"kind": {"anyOf": [{"const": "cat", "type": "string"}, nil]}},
                "required": ["kind"],
                "additionalProperties": false
            })
        );
    }

    #[test]
    fn a_strict_schema_is_left_alone() {
        let schema = json!({
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["tags"],
            "additionalProperties": false
        });
        assert_eq!(strict(&schema), Some(schema));
    }

    #[test]
    fn fields_keep_the_order_the_schema_lists_them_in() {
        let schema = r#"{"type":"object","properties":{"why":{"type":"string"},"answer":{"type":"string"}},"required":["why","answer"],"additionalProperties":false}"#;
        let schema = RawValue::from_string(schema.to_owned()).unwrap();
        assert_eq!(super::strict(&schema).unwrap().get(), schema.get());
        let lax = r#"{"properties":{"why":{"type":"string"},"answer":{"type":"string"}},"required":["why"],"type":"object"}"#;
        let lax = RawValue::from_string(lax.to_owned()).unwrap();
        let sent = super::strict(&lax).unwrap();
        assert!(
            sent.get().contains(r#""required":["why","answer"]"#),
            "{sent}"
        );
        assert!(sent.get().find("why") < sent.get().find("answer"));
    }

    #[test]
    fn a_reference_stands_alone() {
        let got = strict(&json!({
            "type": "object",
            "properties": {
                "plain": {"$ref": "#/$defs/p"},
                "said": {"$ref": "#/$defs/p", "description": "A pet."},
                "set": {"$ref": "#/$defs/p", "default": "cat"}
            },
            "required": ["plain", "said"],
            "$defs": {"p": {"enum": ["cat", "dog"]}}
        }))
        .unwrap();
        let pet = json!({"$ref": "#/$defs/p"});
        assert_eq!(
            got["properties"],
            json!({
                "plain": pet,
                "said": {"anyOf": [pet], "description": "A pet."},
                "set": {"anyOf": [pet], "description": "Default: \"cat\"."}
            })
        );
        assert_eq!(
            got["$defs"]["p"],
            json!({"enum": ["cat", "dog"], "type": "string"})
        );
    }

    #[test]
    fn tool_parameters_are_always_an_object_with_properties() {
        let sent = |schema: Value| {
            let schema = raw(&schema);
            serde_json::from_str::<Value>(parameters(&schema).get()).unwrap()
        };
        let empty = json!({"type": "object", "properties": {}});
        assert_eq!(sent(json!({})), empty);
        assert_eq!(sent(json!({"type": "object"})), empty);
        assert_eq!(sent(empty.clone()), empty);
        let map =
            json!({"type": "object", "additionalProperties": {"type": "object", "properties": {}}});
        assert_eq!(sent(map)["properties"], json!({}));
    }

    #[test]
    fn schemas_without_a_strict_form_are_refused() {
        let with = |prop: Value| json!({"type": "object", "properties": {"x": prop}});
        for schema in [
            json!({"type": "string"}),
            json!({"type": "object", "anyOf": []}),
            json!({"type": "object"}),
            with(json!({"type": "object", "additionalProperties": {"type": "string"}})),
            with(json!({"type": "object"})),
            with(json!({})),
            with(json!(true)),
            with(json!({"allOf": [{"type": "string"}]})),
            with(json!({"type": "array", "items": {}})),
            with(json!({"type": "array"})),
            with(json!({"type": "array", "prefixItems": [{"type": "string"}]})),
            with(json!({"type": "array", "items": {"type": "string"}, "uniqueItems": true})),
            with(json!({"enum": ["a", 1]})),
        ] {
            assert_eq!(strict(&schema), None, "{schema}");
        }
    }

    #[test]
    fn names_keep_only_what_the_api_allows() {
        assert_eq!(schema_name("my.answer v2"), "myanswerv2");
        assert_eq!(schema_name("…"), "response");
        assert_eq!(schema_name(&"x".repeat(80)).len(), 64);
    }
}
