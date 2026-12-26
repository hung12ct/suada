//! The YAML block at the top of a `SKILL.md`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Deserialize;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;

use crate::skill::Skill;

/// Lengths the format sets, in characters.
const MAX_NAME: usize = 64;
const MAX_DESCRIPTION: usize = 1024;
const MAX_COMPATIBILITY: usize = 500;
/// The format leaves `metadata` unbounded; these limits are ours.
const MAX_METADATA_KEYS: usize = 32;
const MAX_METADATA_VALUE: usize = 256;

/// The fields; one left empty counts as absent. `M` is what the values of
/// `metadata` are read as.
#[derive(Deserialize)]
struct Frontmatter<M> {
    name: Option<String>,
    description: Option<String>,
    license: Option<String>,
    compatibility: Option<String>,
    metadata: Option<BTreeMap<String, Option<M>>>,
    #[serde(rename = "allowed-tools")]
    allowed_tools: Option<AllowedTools>,
    #[serde(flatten)]
    unknown: BTreeMap<String, Value>,
}

/// The format has a space-separated string; many skills write a list.
#[derive(Deserialize)]
#[serde(untagged)]
enum AllowedTools {
    Text(String),
    List(Vec<String>),
}

impl<M> Frontmatter<M> {
    fn into_skill(
        self,
        body: &str,
        allow_unknown: bool,
        text: impl Fn(M) -> String,
    ) -> Result<Skill, String> {
        if let (Some(key), false) = (self.unknown.keys().next(), allow_unknown) {
            // Likely a typo in a field meant to do something.
            return Err(format!("unknown field {key:?}"));
        }
        let name = self.name.unwrap_or_default();
        let description = self.description.unwrap_or_default();
        Ok(Skill {
            license: self.license,
            compatibility: self.compatibility,
            metadata: self
                .metadata
                .unwrap_or_default()
                .into_iter()
                .map(|(key, value)| (key, value.map(&text).unwrap_or_default()))
                .collect(),
            allowed_tools: match self.allowed_tools {
                None => Vec::new(),
                Some(AllowedTools::Text(text)) => split_tools(&text),
                Some(AllowedTools::List(list)) => list,
            },
            ..Skill::new(name.trim(), description.trim(), body)
        })
    }
}

/// Reads a `SKILL.md`; location, files and trust are left to the caller.
/// The error is for the author of the skill.
pub(crate) fn parse(content: &str, allow_unknown: bool) -> Result<Skill, String> {
    let (block, body) = split(content)?;
    let read = serde_saphyr::from_str::<Frontmatter<String>>(block);
    let skill = match read {
        Ok(fields) => fields.into_skill(body, allow_unknown, |text| text)?,
        // Published skills nest settings in `metadata`, where the format
        // has only texts.
        Err(_) => match serde_saphyr::from_str::<Frontmatter<Value>>(block) {
            Ok(fields) => {
                let mut skill =
                    fields.into_skill(body, allow_unknown, |value| value.to_string())?;
                // A `Value` has read `1.10` as the number 1.1.
                let texts = plain_metadata(block).map_err(|e| e.without_snippet().to_string())?;
                skill.metadata.extend(texts);
                skill
            }
            // YAML, with a value of the wrong kind.
            Err(err) if serde_saphyr::from_str::<IgnoredAny>(block).is_ok() => {
                return Err(err.without_snippet().to_string());
            }
            // `description: Use when: the user asks …` is not YAML, nor is
            // `globs: *.ts`, and many published skills have such lines.
            Err(err) => {
                let (name, description) =
                    recover(block).ok_or_else(|| err.without_snippet().to_string())?;
                Skill {
                    lenient: true,
                    ..Skill::new(name, description, body)
                }
            }
        },
    };
    validate(&skill)?;
    Ok(skill)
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
    let mut depth = 0_usize;
    text.split(|c: char| {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0 && (c == ',' || c.is_whitespace())
    })
    .filter(|tool| !tool.is_empty())
    .map(str::to_owned)
    .collect()
}

/// The values of `metadata` that are texts, numbers and the like, as they
/// are written.
fn plain_metadata(block: &str) -> Result<BTreeMap<String, String>, serde_saphyr::Error> {
    let fields: Frontmatter<Value> = serde_saphyr::from_str(block)?;
    let nested: BTreeSet<String> = fields
        .metadata
        .unwrap_or_default()
        .into_iter()
        .filter(|(_, v)| matches!(v, Some(Value::Array(_) | Value::Object(_))))
        .map(|(key, _)| key)
        .collect();
    serde_saphyr::with_deserializer_from_str(block, |de| {
        PlainMetadata {
            nested: &nested,
            inside: false,
        }
        .deserialize(de)
    })
}

/// Reads the block, and `inside` its `metadata`, skipping what is `nested`.
struct PlainMetadata<'a> {
    nested: &'a BTreeSet<String>,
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
            if self.inside && !self.nested.contains(&key) {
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
    let indented = |line: &&str| line.starts_with([' ', '\t']) && !line.trim().is_empty();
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
            for line in lines.take_while(indented) {
                value.push(' ');
                value.push_str(line.trim());
            }
        }
        // `>` and `|` announce a text with rules of its own.
        let read = !value.starts_with(['>', '|']);
        let value = unquote(value.trim());
        (read && !value.is_empty()).then(|| value.to_owned())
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
    fn allowed_tools_may_have_commas() {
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
