//! The YAML block at the top of a `SKILL.md`.

use std::collections::BTreeMap;
use std::fmt;

use serde::Deserialize;
use serde::de::{
    DeserializeOwned, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor,
};
use serde_json::{Map, Number, Value};
use serde_saphyr::Error;
use serde_saphyr::options::NonFiniteFloatPolicy;

use crate::skill::Skill;

/// Lengths the format sets, in characters.
const MAX_NAME: usize = 64;
const MAX_DESCRIPTION: usize = 1024;
const MAX_COMPATIBILITY: usize = 500;
/// The format leaves `metadata` unbounded; these limits are ours.
const MAX_METADATA_KEYS: usize = 32;
const MAX_METADATA_VALUE: usize = 256;

/// The fields the format has.
const FIELDS: [&str; 6] = [
    "name",
    "description",
    "license",
    "compatibility",
    "metadata",
    "allowed-tools",
];

/// The fields; one left empty counts as absent.
#[derive(Deserialize)]
struct Frontmatter {
    name: Option<String>,
    description: Option<String>,
    license: Option<String>,
    compatibility: Option<String>,
    metadata: Option<BTreeMap<String, Json>>,
    #[serde(rename = "allowed-tools")]
    allowed_tools: Option<AllowedTools>,
}

/// The format has a space-separated string; many skills write a list.
#[derive(Deserialize)]
#[serde(untagged, expecting = "allowed-tools is not a text or a list of texts")]
enum AllowedTools {
    Text(String),
    List(Vec<String>),
}

/// Reads a `SKILL.md`; location, files and trust are left to the caller.
/// The error is for the author of the skill.
pub(crate) fn parse(content: &str, allow_unknown: bool) -> Result<Skill, String> {
    let (block, body) = split(content)?;
    let skill = match yaml::<IgnoredAny>(block) {
        Ok(_) => read(block, body, allow_unknown)?,
        // Not to be guessed at: one of the two is a mistake.
        Err(err) if matches!(err.without_snippet(), Error::DuplicateMappingKey { .. }) => {
            return Err(message(&err));
        }
        // `description: Use when: the user asks …` is not YAML, nor is
        // `globs: *.ts`, and many published skills have such lines.
        Err(err) => {
            let (name, description) = recover(block).ok_or_else(|| message(&err))?;
            Skill {
                lenient: true,
                ..Skill::new(name, description, body)
            }
        }
    };
    validate(&skill)?;
    Ok(skill)
}

/// Reads `block`, where `.nan` is a value like any other.
fn yaml<T: DeserializeOwned>(block: &str) -> Result<T, Error> {
    let options = serde_saphyr::options! {
        non_finite_float_policy: NonFiniteFloatPolicy::AsString,
    };
    serde_saphyr::from_str_with_options(block, options)
}

fn message(err: &Error) -> String {
    err.without_snippet().to_string()
}

/// The skill in a block that is YAML.
fn read(block: &str, body: &str, allow_unknown: bool) -> Result<Skill, String> {
    let from_yaml = |err| message(&err);
    if !allow_unknown {
        let fields: BTreeMap<String, Json> = yaml(block).map_err(from_yaml)?;
        if let Some(key) = fields.keys().find(|key| !FIELDS.contains(&key.as_str())) {
            // Likely a typo in a field meant to do something.
            return Err(format!("unknown field {key:?}"));
        }
    }
    let fields: Frontmatter = yaml(block).map_err(from_yaml)?;
    // The format has only texts here; published skills nest settings, which
    // are kept as JSON.
    let mut metadata = BTreeMap::new();
    if let Some(values) = fields.metadata {
        let nested: BTreeMap<String, String> = values
            .into_iter()
            .filter(|(_, Json(v))| v.is_array() || v.is_object())
            .map(|(key, Json(v))| (key, v.to_string()))
            .collect();
        // The rest as it is written: a `Json` has read `1.10` as 1.1.
        metadata = plain_metadata(block, &nested).map_err(from_yaml)?;
        metadata.extend(nested);
    }
    let name = fields.name.unwrap_or_default();
    let description = fields.description.unwrap_or_default();
    Ok(Skill {
        license: fields.license,
        compatibility: fields.compatibility,
        metadata,
        allowed_tools: match fields.allowed_tools {
            None => Vec::new(),
            Some(AllowedTools::Text(text)) => split_tools(&text),
            Some(AllowedTools::List(list)) => list.iter().flat_map(|t| split_tools(t)).collect(),
        },
        ..Skill::new(name.trim(), description.trim(), body)
    })
}

/// Any YAML value as JSON; what JSON has no number for is a text.
struct Json(Value);

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        de.deserialize_any(JsonVisitor).map(Self)
    }
}

struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_i128<E>(self, v: i128) -> Result<Value, E> {
        Ok(v.to_string().into())
    }

    fn visit_u128<E>(self, v: u128) -> Result<Value, E> {
        Ok(v.to_string().into())
    }

    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(Number::from_f64(v).map_or_else(|| v.to_string().into(), Value::Number))
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(Json(item)) = seq.next_element()? {
            items.push(item);
        }
        Ok(items.into())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some((key, Json(value))) = map.next_entry::<String, Json>()? {
            fields.insert(key, value);
        }
        Ok(fields.into())
    }
}

/// The text between the `---` lines, and what follows them.
fn split(content: &str) -> Result<(&str, &str), String> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = content.split_inclusive('\n');
    let is_fence = |line: &str| line.trim_end_matches(['\r', '\n']) == "---";
    let Some(open) = lines.next().filter(|line| is_fence(line)) else {
        return Err("no opening --- line".to_owned());
    };
    let start = open.len();
    let mut end = start;
    for line in lines {
        if is_fence(line) {
            let block = content.get(start..end).unwrap_or_default();
            let body = content.get(end + line.len()..).unwrap_or_default();
            return Ok((block, body.trim_start_matches(['\r', '\n'])));
        }
        end += line.len();
    }
    Err("no closing --- line".to_owned())
}

/// Splits a list of tools at spaces, and at the commas many skills write,
/// but not inside parentheses: `Bash(git add:*)` is one.
fn split_tools(text: &str) -> Vec<String> {
    // One left open would take in all that follows.
    let closed = text.matches('(').count() == text.matches(')').count();
    let mut depth = 0_usize;
    text.split(|c: char| {
        match c {
            '(' if closed => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0 && (c == ',' || c.is_whitespace())
    })
    .filter(|tool| !tool.is_empty())
    .map(str::to_owned)
    .collect()
}

/// The values of `metadata` as they are written, but those `nested`.
fn plain_metadata(
    block: &str,
    nested: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, Error> {
    serde_saphyr::with_deserializer_from_str(block, |de| {
        PlainMetadata {
            nested,
            inside: false,
        }
        .deserialize(de)
    })
}

/// Reads the block, and `inside` its `metadata`, skipping what is `nested`.
struct PlainMetadata<'a> {
    nested: &'a BTreeMap<String, String>,
    inside: bool,
}

impl<'de> DeserializeSeed<'de> for PlainMetadata<'_> {
    type Value = BTreeMap<String, String>;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        de.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for PlainMetadata<'_> {
    type Value = BTreeMap<String, String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a map")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut texts = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            if self.inside && !self.nested.contains_key(&key) {
                let text = map.next_value::<Option<String>>()?;
                texts.insert(key, text.unwrap_or_default());
            } else if !self.inside && key == "metadata" {
                texts = map.next_value_seed(PlainMetadata {
                    inside: true,
                    ..self
                })?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(texts)
    }
}

/// The name and description of a block that is not YAML, read line by
/// line. Nothing else is taken from it: where values end is a guess.
fn recover(block: &str) -> Option<(String, String)> {
    let indented = |line: &&str| line.starts_with([' ', '\t']) || line.trim().is_empty();
    let field = |wanted: &str, long: bool| {
        // Not indented: part of the top level.
        let is_field = |line: &str| {
            line.split_once(':')
                .is_some_and(|(k, _)| k.trim_end() == wanted)
        };
        let mut lines = block.lines().skip_while(|line| !is_field(line));
        let mut value = lines.next()?.split_once(':')?.1.trim().to_owned();
        if long {
            // A long text goes on, indented.
            for line in lines.take_while(indented).filter(|l| !l.trim().is_empty()) {
                value.push(' ');
                value.push_str(line.trim());
            }
        }
        // `>` and `|` announce a text with rules of its own.
        let read = !value.starts_with(['>', '|']);
        // Quoted, it has escapes: `'it''s'`.
        let value = match serde_saphyr::from_str::<String>(&value) {
            Ok(text) if value.starts_with(['"', '\'']) => text,
            _ => unquote(value.trim()).to_owned(),
        };
        (read && !value.is_empty()).then_some(value)
    };
    Some((field("name", false)?, field("description", true)?))
}

/// `text` without the pair of quotes around it, if there is one.
fn unquote(text: &str) -> &str {
    ['"', '\'']
        .into_iter()
        .find_map(|q| text.strip_prefix(q)?.strip_suffix(q))
        .unwrap_or(text)
}

/// Checks the rules of the format that need no directory.
pub(crate) fn validate(skill: &Skill) -> Result<(), String> {
    let too_long = |what: &str, text: &str, max: usize| {
        (text.chars().count() > max).then(|| format!("{what} is longer than {max} characters"))
    };
    if skill.name.is_empty() {
        return Err("the name is empty".to_owned());
    }
    if let Some(c) = skill
        .name
        .chars()
        .find(|&c| !c.is_ascii_alphanumeric() && c != '-')
    {
        return Err(format!(
            "the name has {c:?}, only A-Z a-z 0-9 - are allowed"
        ));
    }
    if skill.description.is_empty() {
        return Err("the description is empty".to_owned());
    }
    if skill.metadata.len() > MAX_METADATA_KEYS {
        return Err(format!("metadata has more than {MAX_METADATA_KEYS} keys"));
    }
    let compatibility = skill.compatibility.as_deref().unwrap_or_default();
    let error = too_long("the name", &skill.name, MAX_NAME)
        .or_else(|| too_long("the description", &skill.description, MAX_DESCRIPTION))
        .or_else(|| too_long("compatibility", compatibility, MAX_COMPATIBILITY))
        .or_else(|| {
            skill
                .metadata
                .values()
                .find_map(|value| too_long("a metadata value", value, MAX_METADATA_VALUE))
        });
    error.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_is_read() {
        let doc = "\u{feff}---\r\nname: pdf\r\ndescription: \"Fill: forms\"\r\nlicense: MIT\r\ncompatibility: needs qpdf\r\nmetadata:\r\n  version: 1.10\r\nallowed-tools: Read Grep\r\n---\r\n\r\nBody\r\n---\r\nmore";
        let skill = parse(doc, false).unwrap();
        assert_eq!(
            (skill.name.as_str(), skill.description.as_str()),
            ("pdf", "Fill: forms")
        );
        assert_eq!(skill.license.as_deref(), Some("MIT"));
        assert_eq!(skill.compatibility.as_deref(), Some("needs qpdf"));
        assert_eq!(skill.metadata["version"], "1.10");
        assert_eq!(skill.allowed_tools, ["Read", "Grep"]);
        assert_eq!(skill.body, "Body\r\n---\r\nmore");
        assert!(!skill.lenient);
    }

    #[test]
    fn allowed_tools_may_be_a_list() {
        let doc = "---\nname: a\ndescription: b\nallowed-tools: [Read, Bash(git *)]\n---\n";
        let skill = parse(doc, false).unwrap();
        assert_eq!(skill.allowed_tools, ["Read", "Bash(git *)"]);
        assert_eq!(skill.body, "");
    }

    #[test]
    fn an_unknown_field_is_refused_unless_allowed() {
        let doc = "---\nname: a\ndescription: b\nalowed-tools: Read\n---\nx";
        assert_eq!(
            parse(doc, false).unwrap_err(),
            r#"unknown field "alowed-tools""#
        );
        assert_eq!(parse(doc, true).unwrap().body, "x");
    }

    #[test]
    fn a_name_and_description_survive_broken_yaml_and_nothing_else_does() {
        let doc = "---\nname: 'review'\n  name: nested\ndescription: Use when: asked to review\nallowed-tools: Bash\n---\nx";
        let skill = parse(doc, false).unwrap();
        assert!(skill.lenient);
        assert_eq!(skill.name, "review");
        assert_eq!(skill.description, "Use when: asked to review");
        assert_eq!(skill.allowed_tools, Vec::<String>::new());
        assert!(parse("---\nname: [a\n---\nx", false).is_err());
    }

    /// Go drops the fields it could read, and takes `>` for the text.
    #[test]
    fn an_unusual_value_in_valid_yaml_costs_no_other_field() {
        let doc = "---\nname: a\ndescription: >\n  Two\n  lines\nlicense: MIT\nallowed-tools:\nmetadata:\n  tags: [x, 1]\n  none:\n  text: t\n---\n";
        let skill = parse(doc, false).unwrap();
        assert!(!skill.lenient);
        assert_eq!(skill.description, "Two lines");
        assert_eq!(skill.license.as_deref(), Some("MIT"));
        assert_eq!(skill.metadata["tags"], r#"["x",1]"#);
        assert_eq!(
            (
                skill.metadata["none"].as_str(),
                skill.metadata["text"].as_str()
            ),
            ("", "t")
        );
        let empty = "---\nname: a\ndescription: b\nlicense: MIT\nmetadata:\n---\n";
        assert_eq!(parse(empty, false).unwrap().license.as_deref(), Some("MIT"));
        // Nor does it change how another is written, or what is wrong.
        let doc = "---\nname: a\ndescription: b\nmetadata: {t: [x], v: 1.10, sha: 0123, e: 1e3, q: '7'}\n---\n";
        let skill = parse(doc, false).unwrap();
        let got: Vec<_> = skill.metadata.values().map(String::as_str).collect();
        assert_eq!(got, ["1e3", "7", "0123", r#"["x"]"#, "1.10"]);
        let doc = "---\nname: a\ndescription: b\nmetadata: {t: [x]}\nlicense: [MIT]\n---\n";
        let err = parse(doc, false).unwrap_err();
        assert!(err.contains("line 4"), "{err}");
        // Nested settings hide no unknown field.
        let bogus = "---\nname: a\ndescription: b\nbogus: 1\nmetadata: {x: [1]}\n---\n";
        assert_eq!(parse(bogus, false).unwrap_err(), r#"unknown field "bogus""#);
        for wrong in [
            "description: b\nlicense: [MIT]",
            "description: ~",
            "description:",
        ] {
            let doc = format!("---\nname: a\n{wrong}\n---\n");
            assert!(parse(&doc, false).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_long_description_is_recovered_whole() {
        let doc = "---\nname: a\ndescription: Use when: the user\n  asks for\n  a refund\nlicense: MIT\n---\n";
        let skill = parse(doc, false).unwrap();
        assert!(skill.lenient);
        assert_eq!(skill.description, "Use when: the user asks for a refund");
    }

    #[test]
    fn a_recovered_description_reads_as_yaml_would_have_it() {
        for (written, want) in [
            ("'it''s ok'", "it's ok"),
            (r#""Say \"hi\"""#, r#"Say "hi""#),
            ("one\n\n  two\n", "one two"),
        ] {
            let doc = format!("---\nname: a\ndescription: {written}\nglobs: *.ts\n---\n");
            let skill = parse(&doc, false).unwrap();
            assert!(skill.lenient);
            assert_eq!(skill.description, want);
        }
    }

    #[test]
    fn a_field_given_twice_is_refused() {
        for twice in [
            "allowed-tools: Read\nallowed-tools: Bash",
            "metadata: {a: 1, a: 2}",
        ] {
            let doc = format!("---\nname: a\ndescription: b\n{twice}\n---\n");
            let err = parse(&doc, false).unwrap_err();
            assert!(err.contains("duplicate"), "{err}");
        }
    }

    #[test]
    fn values_json_cannot_have_cost_nothing() {
        let big = "123456789012345678901234567890";
        let doc = format!(
            "---\nname: a\ndescription: b\nmetadata: {{t: [{big}, .nan], n: {big}, m: .nan}}\nfoo: {big}\nhooks: {{1: x}}\n---\n"
        );
        let skill = parse(&doc, true).unwrap();
        assert_eq!(skill.metadata["n"], big);
        assert_eq!(skill.metadata["m"], ".nan");
        assert_eq!(skill.metadata["t"], format!(r#"["{big}",".nan"]"#));
        assert_eq!(parse(&doc, false).unwrap_err(), r#"unknown field "foo""#);
    }

    #[test]
    fn allowed_tools_may_have_commas() {
        let doc = "---\nname: a\ndescription: b\nallowed-tools: ['Read, Grep', Edit]\n---\n";
        assert_eq!(
            parse(doc, false).unwrap().allowed_tools,
            ["Read", "Grep", "Edit"]
        );
        assert_eq!(
            split_tools("Bash(git, Read Edit"),
            ["Bash(git", "Read", "Edit"]
        );
        let doc = "---\nname: a\ndescription: b\nallowed-tools: [Read, {a: 1}]\n---\n";
        let err = parse(doc, false).unwrap_err();
        assert!(err.contains("list of texts"), "{err}");
        let doc = "---\nname: a\ndescription: b\nallowed-tools: Read, Grep,Bash(git add:*, x) Edit\n---\n";
        let skill = parse(doc, false).unwrap();
        assert_eq!(
            skill.allowed_tools,
            ["Read", "Grep", "Bash(git add:*, x)", "Edit"]
        );
    }

    /// The text itself is on lines the recovery does not read.
    #[test]
    fn a_block_text_in_broken_yaml_is_not_recovered() {
        for mark in [">", "|", ">-"] {
            let doc = format!("---\nname: a\ndescription: {mark}\n  Text\nlicense: a: b\n---\n");
            assert!(parse(&doc, false).is_err(), "{mark}");
        }
    }

    #[test]
    fn fences_are_required() {
        assert_eq!(parse("# Hi", false).unwrap_err(), "no opening --- line");
        assert_eq!(
            parse("---\nname: a\n", false).unwrap_err(),
            "no closing --- line"
        );
        assert!(parse("", false).is_err());
    }

    /// Go counts bytes, so a Vietnamese description is cut off early.
    #[test]
    fn lengths_are_in_characters() {
        let skill = |len| Skill::new("a", "ệ".repeat(len), "");
        assert_eq!(validate(&skill(1024)), Ok(()));
        assert!(validate(&skill(1025)).is_err());
        let mut long = skill(1);
        long.compatibility = Some("ệ".repeat(500));
        assert_eq!(validate(&long), Ok(()));
        long.compatibility = Some("ệ".repeat(501));
        assert!(validate(&long).is_err());
        let mut many = skill(1);
        many.metadata = (0..33).map(|i| (i.to_string(), String::new())).collect();
        assert!(validate(&many).is_err());
        assert!(validate(&Skill::new("a".repeat(65), "d", "")).is_err());
        assert!(validate(&Skill::new("a_b", "d", "")).is_err());
        assert!(validate(&Skill::new("", "d", "")).is_err());
        assert!(validate(&Skill::new("a", "", "")).is_err());
    }
}
