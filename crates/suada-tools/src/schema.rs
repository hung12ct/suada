//! Parameter schemas: JSON Schema objects describing a tool's arguments.

use std::collections::BTreeMap;
use std::fmt;

use schemars::JsonSchema;
use schemars::generate::SchemaSettings;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::error::Error;

/// A tool's parameter schema: a JSON Schema object of type `object`.
///
/// Stored as raw JSON, validated once at construction, so providers send it
/// unchanged and the registry never re-serializes it.
///
/// ```
/// use suada_tools::ToolSchema;
///
/// /// Arguments of a web search.
/// #[derive(schemars::JsonSchema, serde::Deserialize)]
/// struct SearchArgs {
///     /// The search query.
///     query: String,
///     /// Days of history to search.
///     days: Option<u32>,
/// }
///
/// let schema = ToolSchema::for_type::<SearchArgs>()?;
/// let value = schema.to_value();
/// assert_eq!(value["required"], serde_json::json!(["query"]));
/// # Ok::<(), suada_tools::Error>(())
/// ```
#[derive(Clone)]
pub struct ToolSchema {
    raw: Box<RawValue>,
}

impl ToolSchema {
    /// `{"type":"object"}`: a tool that takes no arguments.
    pub fn object() -> Self {
        Self::from_json_unchecked(r#"{"type":"object"}"#)
    }

    /// Derives the schema of `T`'s fields, in the shape the Go reference's
    /// `SchemaFor` emits: subschemas inlined, `Option<T>` fields optional
    /// with the plain type of `T` (no `null` union), no `$schema`/`title`,
    /// no numeric `format`. Doc comments become descriptions; unit-variant
    /// enums become `enum` lists.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSchema`] when `T` does not derive an object schema
    /// (it is not a struct), or is recursive: a recursive type cannot be
    /// inlined, and the `$ref` it needs is rejected by Gemini and by
    /// `OpenAI`'s strict mode. Write such a schema by hand and pass it to
    /// [`from_value`](Self::from_value).
    pub fn for_type<T: JsonSchema>() -> Result<Self, Error> {
        let mut settings = SchemaSettings::draft07();
        settings.inline_subschemas = true;
        settings.meta_schema = None;
        let mut value = settings
            .into_generator()
            .into_root_schema_for::<T>()
            .to_value();
        if let Some(root) = value.as_object_mut() {
            root.remove("title");
        }
        tidy(&mut value);
        if has_ref(&value) {
            return Err(Error::InvalidSchema(
                "a recursive type needs a $ref, which providers reject; write the schema by hand",
            ));
        }
        Self::from_value(&value)
    }

    /// Wraps a hand-written or remote schema (`$defs`, `anyOf` and the like
    /// pass through untouched).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSchema`] unless `value` is an object whose `type` is
    /// `"object"`.
    pub fn from_value(value: &Value) -> Result<Self, Error> {
        let Some(obj) = value.as_object() else {
            return Err(Error::InvalidSchema("not a JSON object"));
        };
        if obj.get("type").and_then(Value::as_str) != Some("object") {
            return Err(Error::InvalidSchema(r#"type is not "object""#));
        }
        serde_json::value::to_raw_value(value)
            .map(|raw| Self { raw })
            .map_err(|_| Error::InvalidSchema("not serializable"))
    }

    /// The schema as raw JSON.
    pub fn as_raw(&self) -> &RawValue {
        &self.raw
    }

    /// The schema as a mutable JSON value (parses; not for hot paths).
    pub fn to_value(&self) -> Value {
        // `raw` was produced from a `Value` or a literal, so it parses.
        serde_json::from_str(self.raw.get()).unwrap_or(Value::Null)
    }

    /// The raw JSON, boxed, for building a provider-facing tool spec.
    pub(crate) fn to_raw_box(&self) -> Box<RawValue> {
        self.raw.clone()
    }

    /// Parses the parts validation and selection read.
    pub(crate) fn view(&self) -> SchemaView {
        serde_json::from_str(self.raw.get()).unwrap_or_default()
    }

    /// For literals known to be valid; an invalid one degrades to `null`
    /// rather than panicking.
    fn from_json_unchecked(json: &str) -> Self {
        Self {
            raw: RawValue::from_string(json.to_owned()).unwrap_or_default(),
        }
    }
}

impl Default for ToolSchema {
    fn default() -> Self {
        Self::object()
    }
}

impl fmt::Debug for ToolSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.raw.get())
    }
}

// `RawValue` has no `PartialEq`; schemas compare by their JSON text.
impl PartialEq for ToolSchema {
    fn eq(&self, other: &Self) -> bool {
        self.raw.get() == other.raw.get()
    }
}

impl Eq for ToolSchema {}

/// Whether a `$ref` is left anywhere in `value`.
fn has_ref(value: &Value) -> bool {
    match value {
        Value::Object(obj) => obj.contains_key("$ref") || obj.values().any(has_ref),
        Value::Array(items) => items.iter().any(has_ref),
        _ => false,
    }
}

/// Rewrites a schemars schema into the Go reference's shape, recursively.
fn tidy(value: &mut Value) {
    match value {
        Value::Object(obj) => {
            collapse_nullable(obj);
            if matches!(
                obj.get("type").and_then(Value::as_str),
                Some("integer" | "number")
            ) {
                obj.remove("format");
            }
            obj.values_mut().for_each(tidy);
        }
        Value::Array(items) => items.iter_mut().for_each(tidy),
        _ => {}
    }
}

/// `Option<T>` derives as `{"type":["T","null"]}` (scalars) or
/// `{"anyOf":[<T>,{"type":"null"}]}` (structs). Optional fields are already
/// absent from `required`, so the null branch adds nothing a model needs.
/// An optional enum also lists `null` among its values; that goes too, or
/// the model is told `null` is a valid choice.
fn collapse_nullable(obj: &mut Map<String, Value>) {
    if let Some(Value::Array(types)) = obj.get_mut("type") {
        let nullable = types.iter().any(|t| t == "null");
        types.retain(|t| t != "null");
        if let [only] = types.as_mut_slice() {
            let only = only.take();
            obj.insert("type".to_owned(), only);
        }
        if nullable && let Some(Value::Array(values)) = obj.get_mut("enum") {
            values.retain(|v| !v.is_null());
        }
    }
    let Some(Value::Array(branches)) = obj.get("anyOf") else {
        return;
    };
    let is_null = |b: &Value| b.get("type").and_then(Value::as_str) == Some("null");
    if branches.len() != 2 || !branches.iter().any(is_null) {
        return;
    }
    let Some(Value::Array(branches)) = obj.remove("anyOf") else {
        return;
    };
    if let Some(Value::Object(inner)) = branches.into_iter().find(|b| !is_null(b)) {
        for (k, v) in inner {
            obj.entry(k).or_insert(v);
        }
    }
}

/// The parts of a schema that validation and selection read. Missing or
/// oddly typed keywords read as absent, never as an error.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SchemaView {
    #[serde(default)]
    pub(crate) properties: BTreeMap<String, PropertyView>,
    #[serde(default)]
    pub(crate) required: Vec<String>,
}

/// One property's declared type.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct PropertyView {
    #[serde(default, rename = "type")]
    pub(crate) ty: Option<Value>,
}

impl PropertyView {
    /// The declared primitive type, when it is a single known name.
    pub(crate) fn json_type(&self) -> Option<JsonType> {
        self.ty
            .as_ref()
            .and_then(Value::as_str)
            .and_then(JsonType::parse)
    }
}

/// A JSON Schema primitive type name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JsonType {
    String,
    Number,
    Integer,
    Boolean,
    Array,
    Object,
    Null,
}

impl JsonType {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "string" => Self::String,
            "number" => Self::Number,
            "integer" => Self::Integer,
            "boolean" => Self::Boolean,
            "array" => Self::Array,
            "object" => Self::Object,
            "null" => Self::Null,
            _ => return None,
        })
    }

    /// The type of an already-validated JSON value, read from its first
    /// byte, so checking needs no parse.
    pub(crate) fn of_raw(raw: &RawValue) -> Self {
        match raw.get().as_bytes().first() {
            Some(b'"') => Self::String,
            Some(b't' | b'f') => Self::Boolean,
            Some(b'n') => Self::Null,
            Some(b'[') => Self::Array,
            Some(b'{') => Self::Object,
            _ => Self::Number,
        }
    }

    /// Whether a value of type `actual` satisfies this declared type.
    /// `integer` accepts any number, as the Go reference does: the
    /// whole-number check is left to the tool.
    pub(crate) fn accepts(self, actual: Self) -> bool {
        match self {
            Self::Integer | Self::Number => actual == Self::Number,
            other => other == actual,
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Number => "number",
            Self::Integer => "integer",
            Self::Boolean => "boolean",
            Self::Array => "array",
            Self::Object => "object",
            Self::Null => "null",
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[derive(schemars::JsonSchema)]
    #[expect(dead_code, reason = "only its schema is derived")]
    struct Tree {
        label: String,
        children: Vec<Tree>,
    }

    #[test]
    fn a_recursive_type_is_rejected_not_sent_with_a_ref() {
        assert!(matches!(
            ToolSchema::for_type::<Tree>(),
            Err(Error::InvalidSchema(_))
        ));
    }

    #[test]
    fn rejects_non_object_schemas() {
        assert!(ToolSchema::from_value(&json!({"type": "string"})).is_err());
        assert!(ToolSchema::from_value(&json!([1])).is_err());
        assert!(ToolSchema::for_type::<String>().is_err());
    }

    #[test]
    fn raw_passthrough_keeps_unknown_keywords() {
        let v = json!({"type": "object", "$defs": {"a": {}}, "anyOf": [{}, {}]});
        assert_eq!(ToolSchema::from_value(&v).unwrap().to_value(), v);
    }

    #[test]
    fn option_of_struct_collapses_to_the_struct() {
        #[derive(JsonSchema)]
        #[expect(dead_code)] // only the schema is used
        struct Inner {
            x: i32,
        }
        #[derive(JsonSchema)]
        #[expect(dead_code, reason = "only the schema is used")]
        struct Outer {
            /// Optional nested.
            inner: Option<Inner>,
        }
        let v = ToolSchema::for_type::<Outer>().unwrap().to_value();
        let inner = &v["properties"]["inner"];
        assert_eq!(inner["type"], "object");
        assert_eq!(inner["description"], "Optional nested.");
        assert!(inner.get("anyOf").is_none());
        assert_eq!(inner["properties"]["x"], json!({"type": "integer"}));
    }

    #[test]
    fn optional_enum_does_not_offer_null() {
        #[derive(JsonSchema)]
        #[expect(dead_code, reason = "only the schema is used")]
        enum Mode {
            Fast,
            Slow,
        }
        #[derive(JsonSchema)]
        #[expect(dead_code, reason = "only the schema is used")]
        struct Args {
            mode: Option<Mode>,
        }
        let v = ToolSchema::for_type::<Args>().unwrap().to_value();
        assert_eq!(
            v["properties"]["mode"],
            json!({"type": "string", "enum": ["Fast", "Slow"]})
        );
    }
}
