//! Where skills come from: [`SkillSource`], [`Directory`], [`MemoryFiles`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use suada_core::BoxFuture;

use crate::load::SKILL_FILE;

/// A tree of files holding skills. Implement it for skills kept in a
/// database or an object store.
pub trait SkillSource: Send + Sync {
    /// Every file, once, at load.
    fn list(&self) -> BoxFuture<'_, io::Result<Listing>>;

    /// The first `limit` bytes of the file at `path`, one that
    /// [`list`](Self::list) returned. Files other than `SKILL.md` are read
    /// each time the model asks.
    fn read<'a>(&'a self, path: &'a str, limit: usize) -> BoxFuture<'a, io::Result<Bytes>>;
}

impl<T: SkillSource + ?Sized> SkillSource for Arc<T> {
    fn list(&self) -> BoxFuture<'_, io::Result<Listing>> {
        (**self).list()
    }

    fn read<'a>(&'a self, path: &'a str, limit: usize) -> BoxFuture<'a, io::Result<Bytes>> {
        (**self).read(path, limit)
    }
}

/// The files of a [`SkillSource`].
#[derive(Debug, Default)]
pub struct Listing {
    /// Paths relative to the source's root, separated by `/`, in any order.
    pub files: Vec<String>,
    /// What was not looked at though it may hold skills or files of one,
    /// such as a directory that could not be read, and why. Reported as
    /// [skipped](crate::SkillSet::skipped).
    pub unreadable: Vec<(String, io::Error)>,
}

/// Skills in memory: files built into the program with `include_str!`, or
/// fetched beforehand.
///
/// ```
/// let files = suada_skills::MemoryFiles::new([
///     ("pdf/SKILL.md", "---\nname: pdf\ndescription: Fill in PDF forms.\n---\nSee forms.md."),
///     ("pdf/forms.md", "Field names are case sensitive."),
/// ]);
/// ```
#[derive(Debug, Clone, Default)]
pub struct MemoryFiles {
    files: BTreeMap<String, Bytes>,
}

impl MemoryFiles {
    /// Files by path, separated by `/`. The last of two with one path
    /// counts.
    pub fn new<P, C>(files: impl IntoIterator<Item = (P, C)>) -> Self
    where
        P: Into<String>,
        C: Into<Bytes>,
    {
        Self {
            files: files
                .into_iter()
                .map(|(path, content)| (path.into(), content.into()))
                .collect(),
        }
    }
}

impl SkillSource for MemoryFiles {
    fn list(&self) -> BoxFuture<'_, io::Result<Listing>> {
        Box::pin(async {
            Ok(Listing {
                files: self.files.keys().cloned().collect(),
                unreadable: Vec::new(),
            })
        })
    }

    fn read<'a>(&'a self, path: &'a str, limit: usize) -> BoxFuture<'a, io::Result<Bytes>> {
        Box::pin(async move {
            let content = self
                .files
                .get(path)
                .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
            Ok(content.slice(..limit.min(content.len())))
        })
    }
}

/// Directories never searched: large, and not written by a skill's author.
const SKIPPED_DIRS: [&str; 7] = [
    ".git",
    ".idea",
    ".venv",
    ".vscode",
    "__pycache__",
    "node_modules",
    "venv",
];

/// Directories that are large in a source repository, but as likely a
/// skill, or part of one: searched only then.
const OUTPUT_DIRS: [&str; 4] = ["build", "dist", "target", "vendor"];

const DEFAULT_MAX_DEPTH: usize = 16;

/// Entries looked at before a directory is given up on: far more than a
/// tree of skills has, so it means a wrong path such as `/`.
const MAX_ENTRIES: usize = 100_000;

/// Skills in a directory on disk. Needs a tokio runtime.
///
/// Symbolic links are not followed, neither to list nor to read, so a
/// skill cannot point at a file outside its directory. A link in a skill or
/// to a directory, and a directory too deep to search, is reported by
/// [`SkillSet::skipped`](crate::SkillSet::skipped).
#[derive(Debug, Clone)]
pub struct Directory {
    root: PathBuf,
    max_depth: usize,
    max_entries: usize,
    skip: BTreeSet<String>,
    skip_output: bool,
}

/// What a listing goes through.
struct Walk {
    found: Listing,
    seen: usize,
}

/// A directory still to read.
struct Pending {
    /// Of the paths in it: empty, or ending in `/`.
    prefix: String,
    depth: usize,
    /// It is a skill or in one.
    in_skill: bool,
}

impl Directory {
    /// The skills below `root`, at most 16 directories deep, leaving out
    /// directories such as `.git` and `node_modules`, and those named
    /// `build`, `dist`, `target` or `vendor` that are neither a skill nor
    /// in one.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            max_depth: DEFAULT_MAX_DEPTH,
            max_entries: MAX_ENTRIES,
            skip: SKIPPED_DIRS.map(str::to_owned).into(),
            skip_output: true,
        }
    }

    /// How many directories below the root are searched.
    #[must_use]
    pub const fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// The names of directories to leave out wherever they are, instead of
    /// the usual ones.
    #[must_use]
    pub fn with_skipped_dirs(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.skip = names.into_iter().map(Into::into).collect();
        self.skip_output = false;
        self
    }

    fn list_now(&self) -> io::Result<Listing> {
        let mut walk = Walk {
            found: Listing::default(),
            seen: 0,
        };
        let mut pending = vec![Pending {
            prefix: String::new(),
            depth: 0,
            in_skill: false,
        }];
        while let Some(dir) = pending.pop() {
            match self.search(&dir, &mut walk) {
                Ok(inner) => pending.extend(inner),
                Err(err) if dir.prefix.is_empty() || walk.seen > self.max_entries => {
                    return Err(err);
                }
                Err(err) => {
                    let path = dir.prefix.trim_end_matches('/').to_owned();
                    walk.found.unreadable.push((path, err));
                }
            }
        }
        Ok(walk.found)
    }

    /// Notes what is in `dir`, and gives the directories to search next.
    fn search(&self, dir: &Pending, walk: &mut Walk) -> io::Result<Vec<Pending>> {
        let Pending { prefix, depth, .. } = dir;
        let full = self.root.join(prefix);
        let mut inner = Vec::new();
        let mut in_skill = dir.in_skill;
        for entry in fs::read_dir(&full)? {
            let entry = entry?;
            walk.seen += 1;
            if walk.seen > self.max_entries {
                return Err(io::Error::other(format!(
                    "more than {} files and directories",
                    self.max_entries
                )));
            }
            // Of the entry itself, not of what a link points at.
            let kind = entry.file_type()?;
            let name = match entry.file_name().into_string() {
                Ok(name) => name,
                // The model could not ask for it.
                Err(name) => {
                    let path = format!("{prefix}{}", name.to_string_lossy());
                    let why = io::Error::other("its name is not Unicode");
                    walk.found.unreadable.push((path, why));
                    continue;
                }
            };
            if kind.is_file() {
                // At the root it makes no skill: no directory names it.
                in_skill |= name == SKILL_FILE && !prefix.is_empty();
                walk.found.files.push(format!("{prefix}{name}"));
            } else {
                inner.push((name, kind.is_dir()));
            }
        }
        let mut next = Vec::new();
        for (name, is_dir) in inner {
            if self.skip.contains(&name) {
                continue;
            }
            let skill = || full.join(&name).join(SKILL_FILE).is_file();
            let output = self.skip_output && OUTPUT_DIRS.contains(&name.as_str());
            if output && !in_skill && !skill() {
                continue;
            }
            let path = format!("{prefix}{name}");
            if !is_dir {
                // Elsewhere, a link to a file is none of our business; one to
                // a directory may be to skills.
                if in_skill || name == SKILL_FILE || full.join(&name).is_dir() {
                    let why = io::Error::other("not followed: a link or special file");
                    walk.found.unreadable.push((path, why));
                }
            } else if *depth >= self.max_depth {
                let why = format!("deeper than {} directories", self.max_depth);
                walk.found.unreadable.push((path, io::Error::other(why)));
            } else {
                next.push(Pending {
                    prefix: path + "/",
                    depth: depth + 1,
                    in_skill,
                });
            }
        }
        Ok(next)
    }
}

/// Reads the head of a file under `root` that has not become a link, nor
/// lies behind one, since it was listed.
fn read_now(root: &Path, path: &str, limit: usize) -> io::Result<Bytes> {
    let root = root.canonicalize()?;
    let full = root.join(path);
    // An absolute path takes the place of the root.
    if !full.starts_with(&root) {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    // Checked after opening: what is swapped in later is not what is read.
    let file = fs::File::open(&full)?;
    if full.canonicalize()? != full || !is_same(&file, &full)? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "behind a symbolic link",
        ));
    }
    let mut head = Vec::new();
    let limit = u64::try_from(limit).unwrap_or(u64::MAX);
    file.take(limit).read_to_end(&mut head)?;
    Ok(head.into())
}

/// Whether `path` still names the file opened from it, and so did not lead
/// elsewhere for that moment.
#[cfg(unix)]
fn is_same(file: &fs::File, path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt as _;

    let (opened, named) = (file.metadata()?, fs::symlink_metadata(path)?);
    Ok((opened.dev(), opened.ino()) == (named.dev(), named.ino()))
}

/// The standard library names no file's identity here.
#[cfg(not(unix))]
fn is_same(_: &fs::File, path: &Path) -> io::Result<bool> {
    Ok(!fs::symlink_metadata(path)?.is_symlink())
}

/// Runs `work` off the async threads; a panic in it goes on in the caller.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => result,
        Err(err) => match err.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            Err(_) => Err(io::Error::other("the runtime is shutting down")),
        },
    }
}

impl SkillSource for Directory {
    fn list(&self) -> BoxFuture<'_, io::Result<Listing>> {
        let this = self.clone();
        Box::pin(blocking(move || this.list_now()))
    }

    fn read<'a>(&'a self, path: &'a str, limit: usize) -> BoxFuture<'a, io::Result<Bytes>> {
        let (root, path) = (self.root.clone(), path.to_owned());
        Box::pin(blocking(move || read_now(&root, &path, limit)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_outside_the_root_is_read() {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest = crate_dir.join("Cargo.toml").canonicalize().unwrap();
        for path in [manifest.to_str().unwrap(), "../Cargo.toml"] {
            assert!(read_now(&crate_dir.join("src"), path, 9).is_err(), "{path}");
        }
        assert!(read_now(&crate_dir.join("src"), "lib.rs", 9).is_ok());
    }

    #[test]
    fn a_tree_too_large_to_be_skills_is_an_error() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut dir = Directory::new(root);
        let files = dir.list_now().unwrap().files.len();
        dir.max_entries = files;
        assert!(dir.list_now().is_ok());
        dir.max_entries = files - 1;
        let err = dir.list_now().unwrap_err().to_string();
        assert_eq!(
            err,
            format!("more than {} files and directories", files - 1)
        );
    }
}
