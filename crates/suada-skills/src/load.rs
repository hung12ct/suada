//! Loading: from sources to a [`SkillSet`].

use std::collections::HashSet;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::{StreamExt as _, stream};

use crate::Error;
use crate::frontmatter;
use crate::set::{CATALOG_CLOSE, CATALOG_OPEN, Entry, SkillSet, catalog_entry};
use crate::skill::{Skill, SkipReason, Skipped, Trust, misleads};
use crate::source::{Listing, SkillSource};

/// The file that makes a directory a skill, in exactly this case.
pub(crate) const SKILL_FILE: &str = "SKILL.md";

/// How many `SKILL.md` files are read at once, for sources on a network.
const PARALLEL_READS: usize = 8;

const fn limit(n: usize) -> NonZeroUsize {
    NonZeroUsize::MIN.saturating_add(n - 1)
}

/// The most skills in a set, unless [set](SkillSetBuilder::max_skills).
pub const DEFAULT_MAX_SKILLS: NonZeroUsize = limit(128);
/// The largest `SKILL.md`, unless [set](SkillSetBuilder::max_skill_bytes):
/// 64 KiB, about 16k tokens. The format recommends less than 5k.
pub const DEFAULT_MAX_SKILL_BYTES: NonZeroUsize = limit(64 << 10);
/// The largest catalog, unless [set](SkillSetBuilder::max_catalog_bytes):
/// 32 KiB, about 8k tokens on every request.
pub const DEFAULT_MAX_CATALOG_BYTES: NonZeroUsize = limit(32 << 10);
/// How much of a skill's file is read, unless
/// [set](SkillSetBuilder::max_file_bytes): 256 KiB.
pub const DEFAULT_MAX_FILE_BYTES: NonZeroUsize = limit(256 << 10);
/// How many files a skill keeps, unless
/// [set](SkillSetBuilder::max_files_per_skill).
pub const DEFAULT_MAX_FILES_PER_SKILL: NonZeroUsize = limit(256);

/// Configures and loads a [`SkillSet`]; from [`SkillSet::builder`].
///
/// Sources are loaded in the order added, and the first skill to claim a
/// name keeps it. Add the sources you trust first, so that a skill in a
/// cloned repository cannot replace yours.
#[must_use]
pub struct SkillSetBuilder {
    origins: Vec<(Origin, Trust)>,
    limits: Limits,
    allow_unknown_fields: bool,
}

enum Origin {
    Source(Arc<dyn SkillSource>),
    Skill(Box<Skill>),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    skills: usize,
    skill_bytes: usize,
    catalog_bytes: usize,
    pub(crate) file_bytes: usize,
    files_per_skill: usize,
}

impl Default for SkillSetBuilder {
    fn default() -> Self {
        Self {
            origins: Vec::new(),
            limits: Limits {
                skills: DEFAULT_MAX_SKILLS.get(),
                skill_bytes: DEFAULT_MAX_SKILL_BYTES.get(),
                catalog_bytes: DEFAULT_MAX_CATALOG_BYTES.get(),
                file_bytes: DEFAULT_MAX_FILE_BYTES.get(),
                files_per_skill: DEFAULT_MAX_FILES_PER_SKILL.get(),
            },
            allow_unknown_fields: false,
        }
    }
}

impl SkillSetBuilder {
    /// Adds every skill of `source`.
    pub fn source(mut self, source: impl SkillSource + 'static, trust: Trust) -> Self {
        self.origins.push((Origin::Source(Arc::new(source)), trust));
        self
    }

    /// Adds one skill. It has no files, and `trust` replaces its own.
    pub fn skill(mut self, skill: Skill, trust: Trust) -> Self {
        self.origins.push((Origin::Skill(Box::new(skill)), trust));
        self
    }

    /// The most skills in the set; [`DEFAULT_MAX_SKILLS`] otherwise.
    pub const fn max_skills(mut self, max: NonZeroUsize) -> Self {
        self.limits.skills = max.get();
        self
    }

    /// The largest `SKILL.md` accepted; [`DEFAULT_MAX_SKILL_BYTES`]
    /// otherwise.
    pub const fn max_skill_bytes(mut self, max: NonZeroUsize) -> Self {
        self.limits.skill_bytes = max.get();
        self
    }

    /// The largest catalog, which every request pays for;
    /// [`DEFAULT_MAX_CATALOG_BYTES`] otherwise.
    pub const fn max_catalog_bytes(mut self, max: NonZeroUsize) -> Self {
        self.limits.catalog_bytes = max.get();
        self
    }

    /// How much of a skill's file the model gets;
    /// [`DEFAULT_MAX_FILE_BYTES`] otherwise.
    pub const fn max_file_bytes(mut self, max: NonZeroUsize) -> Self {
        self.limits.file_bytes = max.get();
        self
    }

    /// How many files each skill keeps, first by path;
    /// [`DEFAULT_MAX_FILES_PER_SKILL`] otherwise.
    pub const fn max_files_per_skill(mut self, max: NonZeroUsize) -> Self {
        self.limits.files_per_skill = max.get();
        self
    }

    /// Accepts frontmatter fields the format does not have. Refused by
    /// default: an unknown field is usually a typo in a known one.
    pub const fn allow_unknown_fields(mut self, allow: bool) -> Self {
        self.allow_unknown_fields = allow;
        self
    }

    /// Loads the skills. A broken skill does not fail the load; it is left
    /// out and reported by [`SkillSet::skipped`], which should be logged.
    ///
    /// # Errors
    ///
    /// [`Error::List`] when a source cannot be listed at all, such as a
    /// [`Directory`](crate::Directory) that does not exist.
    pub async fn load(self) -> Result<SkillSet, Error> {
        let mut loader = Loader {
            limits: self.limits,
            allow_unknown_fields: self.allow_unknown_fields,
            entries: Vec::new(),
            names: HashSet::new(),
            catalog_bytes: CATALOG_OPEN.len() + CATALOG_CLOSE.len(),
            skipped: Vec::new(),
        };
        for (origin, trust) in self.origins {
            match origin {
                Origin::Source(source) => loader.load(source, trust).await?,
                Origin::Skill(skill) => {
                    let mut skill = *skill;
                    skill.trust = trust;
                    skill.files.clear();
                    match frontmatter::validate(&skill) {
                        Ok(()) => {
                            loader.admit(skill, None);
                        }
                        Err(why) => {
                            loader.skip(skill.location, SkipReason::InvalidFrontmatter(why));
                        }
                    }
                }
            }
        }
        Ok(SkillSet::new(loader.entries, loader.skipped, loader.limits))
    }
}

impl fmt::Debug for SkillSetBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Hand-written: the sources are trait objects.
        f.debug_struct("SkillSetBuilder")
            .field("origins", &self.origins.len())
            .field("limits", &self.limits)
            .field("allow_unknown_fields", &self.allow_unknown_fields)
            .finish()
    }
}

struct Loader {
    limits: Limits,
    allow_unknown_fields: bool,
    entries: Vec<Entry>,
    names: HashSet<String>,
    catalog_bytes: usize,
    skipped: Vec<Skipped>,
}

impl Loader {
    async fn load(&mut self, source: Arc<dyn SkillSource>, trust: Trust) -> Result<(), Error> {
        let Listing {
            mut files,
            unreadable,
        } = source.list().await.map_err(Error::List)?;
        // A line break in a name would let it pose as text of ours.
        let odd = files.extract_if(.., |path| path.contains(misleads));
        for path in odd {
            let why = std::io::Error::other("its name has control characters");
            self.skip(path, SkipReason::Unreadable(why));
        }
        files.sort_unstable();
        files.dedup();
        for (location, cause) in unreadable {
            self.skip(location, SkipReason::Unreadable(cause));
        }
        let dirs = skill_dirs(&files);
        // One byte more than allowed tells a file that is too large.
        let head = self.limits.skill_bytes.saturating_add(1);
        let mut reads = stream::iter(&dirs)
            .map(|&dir| {
                let source = &source;
                async move {
                    let path = format!("{dir}/{SKILL_FILE}");
                    let content = match dir {
                        "" => Ok(Bytes::new()),
                        _ => source.read(&path, head).await,
                    };
                    (dir, content)
                }
            })
            .buffered(PARALLEL_READS);
        let mut done = 0;
        // A full set reads no further.
        while self.entries.len() < self.limits.skills
            && let Some((dir, content)) = reads.next().await
        {
            done += 1;
            match self.check(dir, content) {
                Ok(mut skill) => {
                    skill.trust = trust;
                    dir.clone_into(&mut skill.location);
                    let limit = self.limits.files_per_skill;
                    let (kept, total) = resources(&files, dir, limit);
                    skill.files = kept;
                    if self.admit(skill, Some(&source)) && total > limit {
                        self.skip(dir.to_owned(), SkipReason::TooManyFiles { limit, total });
                    }
                }
                Err(reason) => self.skip(dir.to_owned(), reason),
            }
        }
        drop(reads);
        for dir in dirs.iter().skip(done) {
            self.skip((*dir).to_owned(), self.too_many());
        }
        Ok(())
    }

    /// The skill in `content`, the `SKILL.md` of the directory `dir`.
    fn check(&self, dir: &str, content: std::io::Result<Bytes>) -> Result<Skill, SkipReason> {
        if dir.is_empty() {
            return Err(SkipReason::AtRoot);
        }
        let content = content.map_err(SkipReason::Unreadable)?;
        if content.len() > self.limits.skill_bytes {
            return Err(SkipReason::TooLarge {
                limit: self.limits.skill_bytes,
            });
        }
        let text = std::str::from_utf8(&content)
            .map_err(|_| SkipReason::InvalidFrontmatter("not UTF-8 text".to_owned()))?;
        let skill = frontmatter::parse(text, self.allow_unknown_fields)
            .map_err(SkipReason::InvalidFrontmatter)?;
        if dir.rsplit('/').next() != Some(&skill.name) {
            return Err(SkipReason::NameMismatch { name: skill.name });
        }
        Ok(skill)
    }

    const fn too_many(&self) -> SkipReason {
        SkipReason::TooMany {
            limit: self.limits.skills,
        }
    }

    /// Adds a valid skill, if its name is free and there is room. Whether
    /// it did.
    fn admit(&mut self, skill: Skill, source: Option<&Arc<dyn SkillSource>>) -> bool {
        if self.names.contains(&skill.name) {
            let reason = SkipReason::DuplicateName { name: skill.name };
            self.skip(skill.location, reason);
            return false;
        }
        if self.entries.len() >= self.limits.skills {
            self.skip(skill.location, self.too_many());
            return false;
        }
        let bytes = self.catalog_bytes + catalog_entry(&skill).len();
        if bytes > self.limits.catalog_bytes {
            let limit = self.limits.catalog_bytes;
            self.skip(skill.location, SkipReason::CatalogFull { limit });
            return false;
        }
        self.catalog_bytes = bytes;
        self.names.insert(skill.name.clone());
        self.entries.push(Entry {
            skill,
            source: source.map(Arc::clone),
        });
        true
    }

    fn skip(&mut self, location: String, reason: SkipReason) {
        self.skipped.push(Skipped { location, reason });
    }
}

/// The directories of sorted `files` that are skills; one inside another
/// skill belongs to that skill's files.
fn skill_dirs(files: &[String]) -> Vec<&str> {
    let mut dirs: Vec<&str> = files
        .iter()
        .filter_map(|path| match path.rsplit_once('/') {
            Some((dir, SKILL_FILE)) => Some(dir),
            None if path == SKILL_FILE => Some(""),
            _ => None,
        })
        .collect();
    // Shortest first, so an outer skill is known before those inside it.
    dirs.sort_unstable_by_key(|dir| dir.len());
    let mut skills: HashSet<&str> = HashSet::with_capacity(dirs.len());
    for dir in dirs {
        let inside = dir
            .match_indices('/')
            .any(|(at, _)| dir.get(..at).is_some_and(|outer| skills.contains(outer)));
        if !inside {
            skills.insert(dir);
        }
    }
    let mut skills: Vec<&str> = skills.into_iter().collect();
    skills.sort_unstable();
    skills
}

/// The first `max` files below `dir` besides its `SKILL.md`, relative to
/// it, and how many there are.
fn resources(files: &[String], dir: &str, max: usize) -> (Vec<String>, usize) {
    let prefix = format!("{dir}/");
    // Paths with one prefix are together in a sorted list.
    let start = files.partition_point(|path| path.as_str() < prefix.as_str());
    let all = files
        .iter()
        .skip(start)
        .map_while(|path| path.strip_prefix(&prefix))
        .filter(|&path| path != SKILL_FILE);
    let kept = all.clone().take(max).map(str::to_owned).collect();
    (kept, all.count())
}
