//! Phase 11 gate: a tree of skills loads as Go loads it: the fields of each
//! frontmatter, the files, the skills left out, and the catalog in the
//! system prompt. The words for why one is left out are Rust's own.

use std::collections::BTreeMap;
use std::fs;

use serde::Deserialize;
use suada_conformance::{fixtures_root, load_dir};
use suada_skills::{Directory, SkillSet, SkipReason, Trust};

#[derive(Debug, Deserialize)]
struct Payload {
    files: BTreeMap<String, String>,
    skills: Vec<SkillRecord>,
    skipped: Vec<SkippedRecord>,
    catalog: String,
}

#[derive(Debug, PartialEq, Deserialize)]
struct SkillRecord {
    name: String,
    description: String,
    body: String,
    location: String,
    files: Option<Vec<String>>,
    license: String,
    compatibility: String,
    metadata: Option<BTreeMap<String, String>>,
    allowed_tools: Option<Vec<String>>,
    lenient: bool,
}

#[derive(Debug, PartialEq, Deserialize)]
struct SkippedRecord {
    location: String,
    reason: String,
}

const fn reason(reason: &SkipReason) -> &'static str {
    match reason {
        SkipReason::InvalidFrontmatter(_) => "invalid frontmatter",
        SkipReason::NameMismatch { .. } => "name does not match directory",
        SkipReason::DuplicateName { .. } => "duplicate name",
        _ => "other",
    }
}

#[test]
fn a_tree_of_skills_loads_as_in_go() {
    let fixtures = load_dir(&fixtures_root().join("skills")).unwrap();
    assert_eq!(fixtures.len(), 1);
    let want: Payload = serde_json::from_value(fixtures[0].payload.clone()).unwrap();

    let root =
        std::env::temp_dir().join(format!("suada-conformance-skills-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    for (path, content) in &want.files {
        let path = root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }
    let source = Directory::new(&root);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let loaded = runtime.block_on(SkillSet::builder().source(source, Trust::Trusted).load());
    fs::remove_dir_all(&root).unwrap();
    let set = loaded.unwrap();

    let skills: Vec<_> = set
        .iter()
        .map(|s| SkillRecord {
            name: s.name.clone(),
            description: s.description.clone(),
            body: s.body.clone(),
            location: s.location.clone(),
            files: Some(s.files.clone()),
            license: s.license.clone().unwrap_or_default(),
            compatibility: s.compatibility.clone().unwrap_or_default(),
            metadata: Some(s.metadata.clone()),
            allowed_tools: Some(s.allowed_tools.clone()),
            lenient: s.lenient,
        })
        .collect();
    // Go writes an empty list as null.
    let want_skills: Vec<_> = want
        .skills
        .into_iter()
        .map(|mut s| {
            s.files.get_or_insert_default();
            s.metadata.get_or_insert_default();
            s.allowed_tools.get_or_insert_default();
            s
        })
        .collect();
    assert_eq!(skills, want_skills);
    let skipped: Vec<_> = set
        .skipped()
        .iter()
        .map(|s| SkippedRecord {
            location: s.location.clone(),
            reason: reason(&s.reason).to_owned(),
        })
        .collect();
    assert_eq!(skipped, want.skipped);
    assert_eq!(set.catalog(), want.catalog);
}
