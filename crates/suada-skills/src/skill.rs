//! [`Skill`] and what a load reports about those it left out.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

/// Whether you vouch for a source's content. You chose the source, so you
/// say; it is never guessed from a path.
///
/// Exhaustive on purpose: whether a person is asked has no third answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Trust {
    /// Reading the skill needs a person's approval.
    #[default]
    Untrusted,
    /// The model reads the skill freely.
    Trusted,
}

impl fmt::Display for Trust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Untrusted => "untrusted",
            Self::Trusted => "trusted",
        })
    }
}

/// One skill: a `SKILL.md`, and the paths of the files beside it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Skill {
    /// What the model asks for it by: 1 to 64 of `A-Z a-z 0-9 -`, the name
    /// of its directory.
    pub name: String,
    /// What it does and when to use it. All the model knows of the skill
    /// before reading it.
    pub description: String,
    /// The instructions: `SKILL.md` without its frontmatter.
    pub body: String,
    /// Its directory within its source; the name, for a skill added with
    /// [`SkillSetBuilder::skill`](crate::SkillSetBuilder::skill).
    pub location: String,
    /// Its other files, relative to `location`, sorted. Only these can be
    /// read.
    pub files: Vec<String>,
    /// As given for its source.
    pub trust: Trust,
    /// The `license` field.
    pub license: Option<String>,
    /// The `compatibility` field.
    pub compatibility: Option<String>,
    /// The `metadata` field.
    pub metadata: BTreeMap<String, String>,
    /// The `allowed-tools` field. Only a hint: use it to take tools away
    /// from a skill, never to give it any.
    pub allowed_tools: Vec<String>,
    /// The frontmatter was not valid YAML, and only the name and
    /// description could be recovered from it: the other fields are empty
    /// whatever it says.
    pub lenient: bool,
}

impl Skill {
    /// A skill without files, for content that is not in files: database
    /// rows, or text written in the program.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        let name = name.into();
        Self {
            location: name.clone(),
            name,
            description: description.into(),
            body: body.into(),
            ..Self::default()
        }
    }
}

/// Whether `c` can make text look other than it is: it breaks the line,
/// drives a terminal, or changes the reading direction.
pub(crate) fn misleads(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

/// A skill, or files of one, left out of a set, and why.
#[derive(Debug)]
#[non_exhaustive]
pub struct Skipped {
    /// Its directory (or a directory that could not be read) in its source.
    pub location: String,
    /// Why.
    pub reason: SkipReason,
}

impl fmt::Display for Skipped {
    /// One line for a startup log, with the cause.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut line = format!("{}: {}", self.location, self.reason);
        if let SkipReason::Unreadable(cause) = &self.reason {
            // Writing to a `String` cannot fail.
            let _ = write!(line, ": {cause}");
        }
        // A file name or a name in a skill could otherwise forge a line of
        // the log, or drive the terminal it is read in.
        for c in line.chars() {
            if misleads(c) {
                write!(f, "{}", c.escape_default())?;
            } else {
                f.write_char(c)?;
            }
        }
        Ok(())
    }
}

/// Why a skill was left out.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SkipReason {
    /// The frontmatter is missing, unreadable, or breaks a rule of the
    /// format.
    #[error("invalid frontmatter: {0}")]
    InvalidFrontmatter(String),
    /// The name in the frontmatter is not the directory's.
    #[error("its name {name:?} is not its directory's")]
    NameMismatch {
        /// The name in the frontmatter.
        name: String,
    },
    /// `SKILL.md` is at the root of the source, so no directory names it.
    #[error("SKILL.md is not in a directory of its own")]
    AtRoot,
    /// An earlier skill has the name.
    #[error("an earlier skill has the name {name:?}")]
    DuplicateName {
        /// The name.
        name: String,
    },
    /// `SKILL.md` is too large.
    #[error("SKILL.md is larger than {limit} bytes")]
    TooLarge {
        /// The limit it exceeds.
        limit: usize,
    },
    /// The set has as many skills as it may.
    #[error("the limit of {limit} skills is reached")]
    TooMany {
        /// The limit.
        limit: usize,
    },
    /// The skill is in the set, but not all of its files are.
    #[error("only {limit} of its {total} files are kept")]
    TooManyFiles {
        /// The limit.
        limit: usize,
        /// How many it has.
        total: usize,
    },
    /// The catalog has no room for it.
    #[error("the catalog's limit of {limit} bytes is reached")]
    CatalogFull {
        /// The limit.
        limit: usize,
    },
    /// `SKILL.md`, or a directory, could not be read.
    #[error("unreadable")]
    Unreadable(#[source] std::io::Error),
}
