//! [`FileRead`]: text files below one directory.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cap_std::ambient_authority;
use cap_std::fs::{Dir, Metadata, OpenOptions};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::value::RawValue;
use suada_core::BoxFuture;
use suada_tools::{Tool, ToolCx, ToolDescriptor, ToolError, ToolOutput};
use tokio::io::{AsyncBufRead, AsyncBufReadExt as _, BufReader};

use crate::{Error, descriptor, parse_args};

const NAME: &str = "file_read";
const DESCRIPTION: &str = "Read a text file of the workspace, by its path relative to the workspace's root. A long file is given in parts: the first line of the answer says which lines it holds and where to go on.";

/// Below the 50 000 characters past which the agent drops a result from its
/// context a few messages later.
const DEFAULT_MAX_BYTES: usize = 40_000;
const BUFFER_BYTES: usize = 64 * 1024;

/// The `file_read` tool: the lines of a text file below a root directory.
///
/// Nothing outside the root can be read: `..`, absolute paths and relative
/// symbolic links work as long as they stay below it, and links to absolute
/// paths are never followed. Everything below it can be, so
/// keep secrets such as `.env` files out of the root.
///
/// Results are not [cacheable](ToolDescriptor::cacheable), since files
/// change. Needs a tokio runtime.
#[derive(Debug, Clone)]
pub struct FileRead {
    descriptor: ToolDescriptor,
    root: Arc<Root>,
    max_bytes: usize,
    line_numbers: bool,
}

#[derive(Debug)]
struct Root {
    dir: Dir,
    /// Its names on the host, for absolute paths: as given, and with links
    /// resolved.
    names: [PathBuf; 2],
}

impl FileRead {
    /// The tool for files below `root`, at most 40 000 bytes a call, with the
    /// lines numbered. The directory is opened now and held: one put in its
    /// place later is not read.
    ///
    /// # Errors
    ///
    /// [`Error::OpenRoot`] when `root` is not a directory that can be read.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, Error> {
        let path = root.as_ref();
        let open = || {
            Ok(Root {
                dir: Dir::open_ambient_dir(path, ambient_authority())?,
                names: [std::path::absolute(path)?, path.canonicalize()?],
            })
        };
        let root = open().map_err(|source| Error::OpenRoot {
            path: path.to_owned(),
            source,
        })?;
        Ok(Self {
            descriptor: descriptor::<Args>(NAME, DESCRIPTION)?.with_read_only(true),
            root: Arc::new(root),
            max_bytes: DEFAULT_MAX_BYTES,
            line_numbers: true,
        })
    }

    /// How much one call gives, line numbers included. A line longer than
    /// this is given in parts.
    #[must_use]
    pub const fn with_max_bytes(mut self, max: usize) -> Self {
        self.max_bytes = max;
        self
    }

    /// Whether each line starts with its number, so that the model can cite
    /// it. On by default.
    #[must_use]
    pub const fn with_line_numbers(mut self, yes: bool) -> Self {
        self.line_numbers = yes;
        self
    }

    /// Whether a person must approve each call. Off by default.
    #[must_use]
    pub fn with_confirmation(mut self, yes: bool) -> Self {
        self.descriptor = self.descriptor.with_confirmation(yes);
        self
    }

    async fn run(&self, args: Args) -> Result<ToolOutput, ToolError> {
        let path = args.path.as_str();
        if path.trim().is_empty() {
            return Err(ToolError::user("file_read: a path is required"));
        }
        // Models send 0 for "not set".
        let start = args.start_line.unwrap_or(1).max(1);
        let max_lines = args.max_lines.filter(|&n| n > 0).unwrap_or(u64::MAX);
        let skip = args.skip_bytes.unwrap_or(0);

        let failed = |err| failure(path, err);
        let (root, wanted) = (Arc::clone(&self.root), path.to_owned());
        let file = tokio::task::spawn_blocking(move || root.open(Path::new(&wanted)))
            .await
            .map_err(io::Error::other)
            .and_then(|opened| opened)
            .map_err(failed)?;
        let file = tokio::fs::File::from_std(file);
        let mut file = BufReader::with_capacity(BUFFER_BYTES, file);
        let skipped = skip_lines(&mut file, start - 1).await.map_err(failed)?;
        let is_past_end = file.fill_buf().await.map_err(failed)?.is_empty();
        skip_in_line(&mut file, skip).await.map_err(failed)?;
        let limits = Limits {
            max_lines,
            max_bytes: self.max_bytes,
            first_number: self.line_numbers.then_some(start),
        };
        let part = read_lines(&mut file, &limits).await.map_err(failed)?;
        if part.bytes.is_empty() && !part.is_cut {
            return if skip > 0 && !is_past_end {
                Err(ToolError::user(format!(
                    "file_read: line {start} of {path:?} has nothing after {skip} bytes"
                )))
            } else if start == 1 {
                Ok(ToolOutput::text(format!("{path:?} is empty")))
            } else {
                Err(ToolError::user(format!(
                    "file_read: {path:?} has only {skipped} lines"
                )))
            };
        }
        let (more, is_cut) = (part.more, part.is_cut);
        let Some(text) = part.into_text(skip > 0) else {
            return Err(ToolError::permanent(format!(
                "file_read: {path:?} is not a text file"
            )));
        };
        let shown = Shown {
            start,
            skip,
            more,
            is_cut,
        };
        Ok(ToolOutput::text(self.show(path, &text, &shown)))
    }

    /// `text` under a line saying what of the file it is, first so that a
    /// cut answer still says so.
    fn show(&self, path: &str, text: &str, shown: &Shown) -> String {
        let &Shown {
            start,
            skip,
            more,
            is_cut,
        } = shown;
        let count = u64::try_from(text.lines().count().max(1)).unwrap_or(u64::MAX);
        let last = start.saturating_add(count - 1);
        let mut out = format!("{path:?}, lines {start}-{last}");
        if skip > 0 {
            let _ = write!(out, ", from byte {skip} of line {start}");
        }
        let next = last.saturating_add(1);
        let _ = if is_cut {
            // Whether a line follows is not looked up: it may be far.
            let done = skip.saturating_add(u64::try_from(text.len()).unwrap_or(u64::MAX));
            write!(
                out,
                "; line {last} is long and goes on: continue in it with start_line={last} and \
                 skip_bytes={done}, or after it with start_line={next}"
            )
        } else if more {
            write!(out, "; continue with start_line={next}")
        } else {
            write!(out, "; the file ends here")
        };
        out.push_str("\n\n");
        if !self.line_numbers {
            out.push_str(text);
            return out;
        }
        for (line, number) in text.lines().zip(start..) {
            let _ = writeln!(out, "{number}\t{line}");
        }
        out
    }
}

impl Tool for FileRead {
    fn descriptor(&self) -> &ToolDescriptor {
        &self.descriptor
    }

    fn call<'a>(
        &'a self,
        args: &'a RawValue,
        _: &'a ToolCx,
    ) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move { self.run(parse_args(NAME, args)?).await })
    }
}

#[derive(Deserialize, JsonSchema)]
struct Args {
    /// Path of the file, relative to the root.
    path: String,
    /// The line to start at, from 1. Defaults to the first.
    start_line: Option<u64>,
    /// How many lines to read. Defaults to as many as fit.
    max_lines: Option<u64>,
    /// Bytes of the first line to pass over: only to go on in a long line, as
    /// an earlier answer says.
    skip_bytes: Option<u64>,
}

/// What of the file is shown.
struct Shown {
    start: u64,
    /// Bytes of the first line left out.
    skip: u64,
    more: bool,
    is_cut: bool,
}

impl Root {
    /// Opens a regular file, resolving every step of `path` below the
    /// directory held, so nothing swapped in meanwhile leads out of it.
    fn open(&self, path: &Path) -> io::Result<std::fs::File> {
        // Models add spaces, and a file's name may have them.
        self.open_exact(path).or_else(|err| {
            let trimmed = path.to_str().map(str::trim).map(Path::new);
            match trimmed {
                Some(trimmed) if err.kind() == io::ErrorKind::NotFound && trimmed != path => {
                    self.open_exact(trimmed)
                }
                _ => Err(err),
            }
        })
    }

    fn open_exact(&self, path: &Path) -> io::Result<std::fs::File> {
        // An absolute path is no use to `Dir`, but models give them.
        let path = self
            .names
            .iter()
            .find_map(|name| path.strip_prefix(name).ok())
            .unwrap_or(path);
        let path = if path.as_os_str().is_empty() {
            Path::new(".")
        } else {
            path
        };
        // Looked at before it is opened, which can have effects on a device,
        // and after: it may have been swapped.
        check_kind(&self.dir.metadata(path)?)?;
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use cap_std::fs::OpenOptionsExt as _;

            // Opening a pipe would wait for a writer, forever if none comes.
            let flag = rustix::fs::OFlags::NONBLOCK.bits();
            options.custom_flags(i32::try_from(flag).map_err(io::Error::other)?);
        }
        let file = self.dir.open_with(path, &options)?;
        check_kind(&file.metadata()?)?;
        Ok(file.into_std())
    }
}

fn check_kind(file: &Metadata) -> io::Result<()> {
    if file.is_dir() {
        Err(io::ErrorKind::IsADirectory.into())
    } else if file.is_file() {
        Ok(())
    } else {
        Err(io::ErrorKind::InvalidInput.into())
    }
}

fn failure(path: &str, err: io::Error) -> ToolError {
    // What the system says may name paths of the host: it stays in logs.
    let error = match err.kind() {
        io::ErrorKind::NotFound => ToolError::user(format!("file_read: there is no {path:?}")),
        io::ErrorKind::IsADirectory => {
            ToolError::user(format!("file_read: {path:?} is a directory"))
        }
        io::ErrorKind::InvalidInput | io::ErrorKind::NotADirectory => {
            ToolError::user(format!("file_read: {path:?} is not a regular file"))
        }
        io::ErrorKind::PermissionDenied => ToolError::user(format!(
            "file_read: {path:?} is outside the root, or may not be read"
        )),
        _ => ToolError::other(format!("file_read: {path:?} could not be read")),
    };
    error.with_source(err)
}

/// Reads past up to `count` lines without holding them, and says how many
/// there were.
async fn skip_lines(file: &mut (impl AsyncBufRead + Unpin), count: u64) -> io::Result<u64> {
    let mut skipped = 0;
    let mut in_line = false;
    while skipped < count {
        let buffer = file.fill_buf().await?;
        if buffer.is_empty() {
            // The last line may have no end.
            return Ok(skipped + u64::from(in_line));
        }
        let end = buffer.iter().position(|&byte| byte == b'\n');
        let used = end.map_or(buffer.len(), |at| at + 1);
        file.consume(used);
        in_line = end.is_none();
        skipped += u64::from(end.is_some());
    }
    Ok(skipped)
}

/// Reads past `count` bytes, or as many as the line has.
async fn skip_in_line(file: &mut (impl AsyncBufRead + Unpin), mut count: u64) -> io::Result<()> {
    while count > 0 {
        let buffer = file.fill_buf().await?;
        let most = usize::try_from(count).unwrap_or(usize::MAX);
        let ahead = buffer.get(..most).unwrap_or(buffer);
        let end = ahead.iter().position(|&byte| byte == b'\n');
        let used = end.unwrap_or(ahead.len());
        file.consume(used);
        if end.is_some() || used == 0 {
            break;
        }
        count = count.saturating_sub(u64::try_from(used).unwrap_or(u64::MAX));
    }
    Ok(())
}

/// How much to read.
struct Limits {
    max_lines: u64,
    /// Of what is shown.
    max_bytes: usize,
    /// The number the first line is shown with, if they are.
    first_number: Option<u64>,
}

impl Limits {
    /// What the number before the line at `index` takes up.
    fn number_len(&self, index: u64) -> usize {
        let Some(first) = self.first_number else {
            return 0;
        };
        let digits = first.saturating_add(index).checked_ilog10().unwrap_or(0) + 1;
        // And a tab.
        usize::try_from(digits + 1).unwrap_or(usize::MAX)
    }
}

/// Consecutive lines of a file.
struct Part {
    bytes: Vec<u8>,
    /// The only line is longer than a part may be.
    is_cut: bool,
    /// Lines follow.
    more: bool,
}

impl Part {
    /// `None` when they are not text. `in_line` says they start within a
    /// line, and so perhaps within a character.
    fn into_text(mut self, in_line: bool) -> Option<String> {
        if in_line {
            let is_rest = |byte: &&u8| **byte & 0xc0 == 0x80;
            let rest = self.bytes.iter().take(3).take_while(is_rest).count();
            self.bytes.drain(..rest);
        }
        if self.is_cut {
            // The cut may be within a character.
            if let Err(err) = std::str::from_utf8(&self.bytes)
                && err.error_len().is_none()
            {
                self.bytes.truncate(err.valid_up_to());
            }
        }
        // Valid UTF-8, but in no text.
        if self.bytes.contains(&0) {
            return None;
        }
        String::from_utf8(self.bytes).ok()
    }
}

/// Reads whole lines within `limits`. When the first alone is longer, its
/// start, of at least one character so that going on gets somewhere.
async fn read_lines(file: &mut (impl AsyncBufRead + Unpin), limits: &Limits) -> io::Result<Part> {
    const LONGEST_CHAR: usize = 4;

    let max = limits.max_bytes.max(limits.number_len(0) + LONGEST_CHAR);
    let mut bytes = Vec::new();
    let mut lines = 0;
    let mut numbers = limits.number_len(0);
    // The end of the last whole line.
    let mut whole = 0;
    while lines < limits.max_lines {
        let buffer = file.fill_buf().await?;
        if buffer.is_empty() {
            whole = bytes.len();
            break;
        }
        let end = buffer.iter().position(|&byte| byte == b'\n');
        let used = end.map_or(buffer.len(), |at| at + 1);
        let shown = bytes.len() + numbers;
        if shown + used > max {
            let is_cut = whole == 0;
            if is_cut {
                let room = max.saturating_sub(shown);
                // The line fits but for its end.
                if let Some(end) = end.filter(|&end| end <= room) {
                    bytes.extend(buffer.iter().take(end));
                    file.consume(end + 1);
                    let more = !file.fill_buf().await?.is_empty();
                    bytes.push(b'\n');
                    return Ok(Part {
                        bytes,
                        is_cut: false,
                        more,
                    });
                }
                bytes.extend(buffer.iter().take(room));
            } else {
                bytes.truncate(whole);
            }
            let more = true;
            return Ok(Part {
                bytes,
                is_cut,
                more,
            });
        }
        bytes.extend(buffer.iter().take(used));
        file.consume(used);
        if end.is_some() {
            lines += 1;
            whole = bytes.len();
            numbers += limits.number_len(lines);
        }
    }
    bytes.truncate(whole);
    let more = !file.fill_buf().await?.is_empty();
    Ok(Part {
        bytes,
        is_cut: false,
        more,
    })
}
