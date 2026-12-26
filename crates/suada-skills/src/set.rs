//! [`SkillSet`]: the skills an agent has.

use std::fmt::{self, Write as _};
use std::sync::Arc;

use crate::Error;
use crate::load::{Limits, SkillSetBuilder};
use crate::skill::{Skill, Skipped, Trust};
use crate::source::SkillSource;

pub(crate) const CATALOG_OPEN: &str = "<available_skills>\n";
pub(crate) const CATALOG_CLOSE: &str = "</available_skills>\n";

/// The skills an agent has: immutable, cheap to clone, and safe to share.
/// Instructions are held in memory; other files are read when asked for.
#[derive(Clone)]
pub struct SkillSet {
    inner: Arc<Inner>,
}

struct Inner {
    /// Sorted by name.
    entries: Vec<Entry>,
    skipped: Vec<Skipped>,
    catalog: String,
    max_file_bytes: usize,
}

pub(crate) struct Entry {
    pub(crate) skill: Skill,
    /// Where its files are read from; a skill without a source has none.
    pub(crate) source: Option<Arc<dyn SkillSource>>,
}

/// A file read with [`SkillSet::file`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileContent {
    /// The text, up to the limit on file size.
    pub text: String,
    /// The file goes on past the limit.
    pub truncated: bool,
}

impl SkillSet {
    /// Starts configuring a set.
    pub fn builder() -> SkillSetBuilder {
        SkillSetBuilder::default()
    }

    pub(crate) fn new(mut entries: Vec<Entry>, skipped: Vec<Skipped>, limits: Limits) -> Self {
        entries.sort_unstable_by(|a, b| a.skill.name.cmp(&b.skill.name));
        let mut catalog = String::new();
        if !entries.is_empty() {
            catalog.push_str(CATALOG_OPEN);
            for entry in &entries {
                catalog.push_str(&catalog_entry(&entry.skill));
            }
            catalog.push_str(CATALOG_CLOSE);
        }
        Self {
            inner: Arc::new(Inner {
                entries,
                skipped,
                catalog,
                max_file_bytes: limits.file_bytes,
            }),
        }
    }

    /// The skills, by name.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &Skill> {
        self.inner.entries.iter().map(|entry| &entry.skill)
    }

    /// How many skills there are.
    pub fn len(&self) -> usize {
        self.inner.entries.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.inner.entries.is_empty()
    }

    /// The skill called `name`.
    pub fn get(&self, name: &str) -> Option<&Skill> {
        self.entry(name).map(|entry| &entry.skill)
    }

    fn entry(&self, name: &str) -> Option<&Entry> {
        let entries = &self.inner.entries;
        let at = entries
            .binary_search_by(|entry| entry.skill.name.as_str().cmp(name))
            .ok()?;
        entries.get(at)
    }

    /// The skills left out, in the order found. Log them at startup, or a
    /// skill that does not load goes unnoticed.
    pub fn skipped(&self) -> &[Skipped] {
        &self.inner.skipped
    }

    /// The names, descriptions and locations of the skills, for the system
    /// prompt; empty without skills. The same skills give the same text, so
    /// it does not break a prompt cache.
    pub fn catalog(&self) -> &str {
        &self.inner.catalog
    }

    /// `prompt` with the [catalog](Self::catalog) after it: the system
    /// prompt to give the session store.
    pub fn extend_prompt(&self, prompt: &str) -> String {
        match (prompt.trim_end(), self.catalog()) {
            (_, "") => prompt.to_owned(),
            ("", catalog) => catalog.to_owned(),
            (prompt, catalog) => format!("{prompt}\n\n{catalog}"),
        }
    }

    /// Reads the file `path` of the skill `name`, one of its
    /// [`files`](Skill::files): a path that was not there at load is
    /// refused without looking for it.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownSkill`] or [`Error::UnknownFile`];
    /// [`Error::NotText`] for an image or other binary file; [`Error::Read`]
    /// when the source fails.
    pub async fn file(&self, name: &str, path: &str) -> Result<FileContent, Error> {
        let entry = self
            .entry(name)
            .ok_or_else(|| Error::UnknownSkill(name.to_owned()))?;
        let skill = &entry.skill;
        let known = skill.files.binary_search_by(|f| f.as_str().cmp(path));
        let (Ok(_), Some(source)) = (known, &entry.source) else {
            return Err(Error::UnknownFile {
                skill: name.to_owned(),
                path: path.to_owned(),
            });
        };
        let limit = self.inner.max_file_bytes;
        let content = source
            .read(
                &format!("{}/{path}", skill.location),
                limit.saturating_add(1),
            )
            .await
            .map_err(|source| Error::Read {
                skill: name.to_owned(),
                path: path.to_owned(),
                source,
            })?;
        let truncated = content.len() > limit;
        let head = content.get(..limit).unwrap_or(&content);
        let text = match std::str::from_utf8(head) {
            Ok(text) => text,
            // The limit fell inside a character.
            Err(err) if truncated && err.error_len().is_none() => head
                .get(..err.valid_up_to())
                .and_then(|valid| std::str::from_utf8(valid).ok())
                .unwrap_or_default(),
            Err(_) => {
                return Err(Error::NotText {
                    skill: name.to_owned(),
                    path: path.to_owned(),
                });
            }
        };
        Ok(FileContent {
            text: text.to_owned(),
            truncated,
        })
    }
}

impl fmt::Debug for SkillSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: names say enough, and the sources are trait objects.
        let names: Vec<_> = self.iter().map(|skill| &skill.name).collect();
        f.debug_struct("SkillSet")
            .field("skills", &names)
            .field("skipped", &self.inner.skipped)
            .finish_non_exhaustive()
    }
}

/// One skill in the catalog. Text is escaped, so a description cannot
/// close its element and add a skill of its own.
pub(crate) fn catalog_entry(skill: &Skill) -> String {
    let mut out = String::with_capacity(
        96 + skill.name.len() + skill.description.len() + skill.location.len(),
    );
    out.push_str("<skill>\n<name>");
    out.push_str(&skill.name);
    out.push_str("</name>\n<description>");
    escape(&mut out, &skill.description);
    out.push_str("</description>\n<location>");
    escape(&mut out, &skill.location);
    out.push_str("</location>\n");
    if skill.trust == Trust::Untrusted {
        // Writing to a `String` cannot fail.
        let _ = writeln!(out, "<trust>{}</trust>", skill.trust);
    }
    out.push_str("</skill>\n");
    out
}

fn escape(out: &mut String, text: &str) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&#34;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
}
