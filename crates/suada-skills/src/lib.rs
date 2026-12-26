//! Agent Skills: instructions a model loads only when a task needs them,
//! in the [Agent Skills](https://agentskills.io) format.
//!
//! Reference material in a system prompt is paid for on every request. A
//! skill splits it into three tiers:
//!
//! 1. The catalog: each skill's name and description, in the system
//!    prompt ([`SkillSet::extend_prompt`]).
//! 2. The instructions: the body of the skill's `SKILL.md`, which the model
//!    reads with a tool ([`SkillSet::register_into`]).
//! 3. The files beside it, read one at a time with the same tool.
//!
//! Skills come from a [`SkillSource`]: a [`Directory`], files built into the
//! program or fetched from elsewhere ([`MemoryFiles`]), or your own.
//! A skill is a directory holding a file named exactly `SKILL.md`; the
//! other files below it are its resources, so skills do not nest.
//!
//! # Trust
//!
//! Each source is added with a [`Trust`]. The model reads trusted skills
//! freely; an untrusted skill, its files included, only through a second
//! tool that requires approval. The approver is given the call, not the
//! text: show the person [`SkillSet::get`]'s `body`, or
//! [`SkillSet::file`], for the skill named in its arguments. An untrusted skill's name and
//! description are in the prompt all the same, marked as untrusted: leave
//! out a source whose descriptions you would not show the model.
//!
//! A skill's `allowed-tools` is kept as [`Skill::allowed_tools`] and never
//! acted on: content does not grant itself permissions. Commands embedded
//! in a skill are not run.
//!
//! ```
//! # futures_executor::block_on(async {
//! use suada_skills::{MemoryFiles, SkillSet, Trust};
//! use suada_tools::Registry;
//!
//! let files = MemoryFiles::new([(
//!     "refunds/SKILL.md", // include_str!("../skills/refunds/SKILL.md")
//!     "---\nname: refunds\ndescription: How to handle a refund request.\n---\nAsk for the order ID.",
//! )]);
//! let skills = SkillSet::builder().source(files, Trust::Trusted).load().await?;
//! for skipped in skills.skipped() {
//!     eprintln!("skill skipped: {skipped}");
//! }
//!
//! let prompt = skills.extend_prompt("You are a support agent.");
//! assert!(prompt.contains("How to handle a refund request."));
//! let mut tools = Registry::builder();
//! skills.register_into(&mut tools)?;
//! assert!(tools.build()?.get("read_skill").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! # }).unwrap();
//! ```
//!
//! Load once, at startup: a [`SkillSet`] is immutable, cheap to clone, and
//! shared by every session. With a [`Selector`](suada_tools::Selector), pin
//! [`TOOL_NAMES`]: what a skill is about is in the catalog, not in the
//! tools' own descriptions, so they rank too low to be picked.

mod frontmatter;
mod load;
mod set;
mod skill;
mod source;
mod tools;

pub use load::{
    DEFAULT_MAX_CATALOG_BYTES, DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_FILES_PER_SKILL,
    DEFAULT_MAX_SKILL_BYTES, DEFAULT_MAX_SKILLS, SkillSetBuilder,
};
pub use set::{FileContent, SkillSet};
pub use skill::{Skill, SkipReason, Skipped, Trust};
pub use source::{Directory, Listing, MemoryFiles, SkillSource};
pub use tools::{READ_SKILL, READ_UNTRUSTED_SKILL, TOOL_NAMES};

/// Why a skill set could not be loaded, or a skill not read.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A source could not list its files.
    #[error("skills: listing the files of a source")]
    List(#[source] std::io::Error),
    /// No skill has this name.
    #[error("skills: no skill is named {0:?}")]
    UnknownSkill(String),
    /// The skill had no such file when it was loaded.
    #[error("skills: skill {skill:?} has no file {path:?}")]
    UnknownFile {
        /// The skill.
        skill: String,
        /// The path asked for.
        path: String,
    },
    /// A file is not UTF-8 text.
    #[error("skills: {path:?} of skill {skill:?} is not a text file")]
    NotText {
        /// The skill.
        skill: String,
        /// The file.
        path: String,
    },
    /// A file could not be read.
    #[error("skills: reading {path:?} of skill {skill:?}")]
    Read {
        /// The skill.
        skill: String,
        /// The file.
        path: String,
        /// What the source reported.
        source: std::io::Error,
    },
}

#[cfg(test)]
mod tests {
    #[test]
    fn shared_types_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<crate::SkillSet>();
        check::<crate::Error>();
        check::<std::sync::Arc<dyn crate::SkillSource>>();
    }
}
