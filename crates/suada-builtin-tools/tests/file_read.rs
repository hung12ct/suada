//! Files below a root, and none above it.
#![cfg(feature = "file-read")]
#![expect(clippy::unwrap_used, reason = "helpers of tests")]

use std::fs;
use std::path::PathBuf;

use serde_json::value::RawValue;
use serde_json::{Value, json};
use suada_builtin_tools::{Error, FileRead};
use suada_tools::{Tool, ToolCx, ToolError, ToolErrorKind};

/// A directory `root` beside a file `secret`, removed at the end.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("suada-file-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("root/sub")).unwrap();
        fs::write(dir.join("secret"), "SECRET").unwrap();
        Self(dir)
    }

    fn root(&self) -> PathBuf {
        self.0.join("root")
    }

    fn write(&self, path: &str, content: impl AsRef<[u8]>) {
        fs::write(self.root().join(path), content).unwrap();
    }

    fn tool(&self) -> FileRead {
        FileRead::new(self.root()).unwrap()
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

async fn call(tool: &FileRead, args: Value) -> Result<String, ToolError> {
    let args = RawValue::from_string(args.to_string()).unwrap();
    let out = tool.call(&args, &ToolCx::default()).await?;
    Ok(out.text)
}

#[tokio::test]
async fn a_file_is_read_in_numbered_parts() {
    let tree = Tree::new("parts");
    tree.write("a.txt", "one\ntwo\nthree");
    let tool = tree.tool();
    assert!(tool.descriptor().read_only && !tool.descriptor().cacheable);
    assert_eq!(
        call(&tool, json!({"path": "a.txt"})).await.unwrap(),
        "\"a.txt\", lines 1-3; the file ends here\n\n1\tone\n2\ttwo\n3\tthree\n"
    );
    assert_eq!(
        call(
            &tool,
            json!({"path": "a.txt", "start_line": 2, "max_lines": 1})
        )
        .await
        .unwrap(),
        "\"a.txt\", lines 2-2; continue with start_line=3\n\n2\ttwo\n"
    );
    // The numbers count: "1\tone\n" is 6 bytes, "2\ttwo\n" too.
    for (max, last) in [(12, 2), (11, 1)] {
        let text = call(&tool.clone().with_max_bytes(max), json!({"path": "a.txt"})).await;
        let head = format!(
            "\"a.txt\", lines 1-{last}; continue with start_line={}\n",
            last + 1
        );
        assert!(text.unwrap().starts_with(&head), "{max}");
    }
    let plain = tool.with_line_numbers(false).with_max_bytes(8);
    let args = json!({"path": "a.txt", "start_line": 0, "max_lines": 0});
    // "one\ntwo\n" is 8 bytes.
    assert_eq!(
        call(&plain, args.clone()).await.unwrap(),
        "\"a.txt\", lines 1-2; continue with start_line=3\n\none\ntwo\n"
    );
    assert_eq!(
        call(&plain.with_max_bytes(7), args).await.unwrap(),
        "\"a.txt\", lines 1-1; continue with start_line=2\n\none\n"
    );
}

#[tokio::test]
async fn every_line_of_a_large_file_is_reached_by_going_on() {
    let tree = Tree::new("large");
    // Lines of many lengths, over the buffer of 64 KiB several times.
    let lines: Vec<_> = (0..3000).map(|n| "é".repeat(n % 97)).collect();
    tree.write("big", lines.join("\n") + "\n");
    let tool = tree.tool().with_line_numbers(false).with_max_bytes(10_000);
    let mut read = Vec::new();
    let mut start = 1;
    loop {
        let args = json!({"path": "big", "start_line": start});
        let text = call(&tool, args).await.unwrap();
        let (head, body) = text.split_once("\n\n").unwrap();
        // `lines` leaves out nothing: an empty last line has its own `\n`.
        read.extend(body.lines().map(str::to_owned));
        let Some((_, next)) = head.split_once("start_line=") else {
            break;
        };
        assert!(body.len() <= 10_000);
        start = next.parse().unwrap();
        assert_eq!(start, read.len() + 1);
    }
    assert_eq!(read, lines);
}

/// Reads all of `path` as the answers say to go on, and gives it back.
async fn read_on(tool: &FileRead, path: &str) -> String {
    let mut all = String::new();
    let (mut line, mut skip) = (1, 0);
    loop {
        let args = json!({"path": path, "start_line": line, "skip_bytes": skip});
        let text = call(tool, args).await.unwrap();
        let (head, body) = text.split_once("\n\n").unwrap();
        all.push_str(body);
        let number = |after: &str| -> Option<u64> {
            let (_, rest) = head.split_once(after)?;
            let end = rest.find(|c: char| !c.is_ascii_digit());
            rest[..end.unwrap_or(rest.len())].parse().ok()
        };
        let Some(next) = number("start_line=") else {
            return all;
        };
        let went = (next, number("skip_bytes=").unwrap_or(0));
        assert!(went > (line, skip), "never ends: {head}");
        (line, skip) = went;
    }
}

#[tokio::test]
async fn a_long_line_is_given_in_parts() {
    let tree = Tree::new("cut");
    tree.write("a", "éééé\nnext");
    // "1\t", then 4 bytes.
    let tool = tree.tool().with_max_bytes(6);
    assert_eq!(
        call(&tool, json!({"path": "a"})).await.unwrap(),
        "\"a\", lines 1-1; line 1 is long and goes on: continue in it with start_line=1 and \
         skip_bytes=4, or after it with start_line=2\n\n1\téé\n"
    );
    let args = json!({"path": "a", "start_line": 1, "skip_bytes": 4});
    assert_eq!(
        call(&tool, args).await.unwrap(),
        "\"a\", lines 1-1, from byte 4 of line 1; continue with start_line=2\n\n1\téé\n"
    );
    let args = json!({"path": "a", "start_line": 1, "skip_bytes": 99});
    assert!(
        call(&tool, args).await.is_ok(),
        "the rest of the line is empty"
    );
    let args = json!({"path": "a", "start_line": 2, "skip_bytes": 99});
    let err = call(&tool, args).await.unwrap_err();
    assert_eq!(
        err.message(),
        "file_read: line 2 of \"a\" has nothing after 99 bytes"
    );
}

#[tokio::test]
async fn a_part_past_the_end_of_the_file_says_so() {
    let tree = Tree::new("past");
    tree.write("a", "1\n2");
    let args = json!({"path": "a", "start_line": 9, "skip_bytes": 1});
    let err = call(&tree.tool(), args).await.unwrap_err();
    assert_eq!(err.message(), "file_read: \"a\" has only 2 lines");
    // A limit too small for a character gives one all the same.
    tree.write("b", "é");
    let text = call(&tree.tool().with_max_bytes(1), json!({"path": "b"})).await;
    assert_eq!(
        text.unwrap(),
        "\"b\", lines 1-1; the file ends here\n\n1\té\n"
    );
}

#[tokio::test]
async fn going_on_as_told_gives_the_whole_file_whatever_the_limit() {
    let tree = Tree::new("on");
    // Over the 64 KiB buffer, with characters of 1 to 4 bytes.
    let long = "aé日🦀".repeat(9_000);
    let texts = [
        format!("{long}\nshort\n\n{long}\nend"),
        "\n".repeat(300),
        // The second line starts just before the buffer ends, and does not
        // fit in the first part.
        format!("{}\n{}\n", "a".repeat(65_530), "b".repeat(100)),
    ];
    for (text, limits) in texts.iter().zip([[999, 65_541], [0, 7], [65_540, 65_531]]) {
        tree.write("t", text);
        for max in limits {
            let tool = tree.tool().with_line_numbers(false).with_max_bytes(max);
            let read = read_on(&tool, "t").await;
            assert!(
                read == *text,
                "limit {max}: {} of {}",
                read.len(),
                text.len()
            );
        }
    }
}

#[tokio::test]
async fn the_limit_is_on_what_is_shown() {
    let tree = Tree::new("limit");
    tree.write("blank", "\n".repeat(70_000));
    let text = call(&tree.tool(), json!({"path": "blank"})).await.unwrap();
    let (_, body) = text.split_once("\n\n").unwrap();
    assert!((39_000..=40_000).contains(&body.len()), "{}", body.len());
}

#[tokio::test]
async fn what_is_not_a_text_file_is_an_error_that_says_so() {
    let tree = Tree::new("errors");
    tree.write("bin", b"\x7fELF\x02\0\0");
    tree.write("latin", b"caf\xe9");
    tree.write("empty", "");
    tree.write("two", "a\nb\n");
    let tool = tree.tool();
    for (path, why) in [
        ("bin", "is not a text file"),
        ("latin", "is not a text file"),
        ("sub", "is a directory"),
        ("", "a path is required"),
        ("none", "there is no \"none\""),
        ("two/x", "\"two/x\""),
    ] {
        let err = call(&tool, json!({"path": path})).await.unwrap_err();
        assert!(err.message().contains(why), "{path}: {err}");
    }
    assert_eq!(
        call(&tool, json!({"path": "empty"})).await.unwrap(),
        "\"empty\" is empty"
    );
    let err = call(&tool, json!({"path": "two", "start_line": 3})).await;
    assert_eq!(
        err.unwrap_err().message(),
        "file_read: \"two\" has only 2 lines"
    );
    assert!(matches!(
        FileRead::new(tree.root().join("two")),
        Err(Error::OpenRoot { .. })
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn nothing_leads_out_of_the_root() {
    use std::os::unix::fs::symlink;

    let tree = Tree::new("escape");
    let root = tree.root();
    tree.write("in.txt", "inside");
    symlink("../in.txt", root.join("sub/link")).unwrap();
    symlink("../secret", root.join("out")).unwrap();
    symlink(tree.0.join("secret"), root.join("out-absolute")).unwrap();
    symlink("..", root.join("up")).unwrap();
    // Within the root, but absolute links are not followed at all.
    symlink(root.join("in.txt"), root.join("in-absolute")).unwrap();
    let tool = tree.tool();

    let inside = root.join("in.txt");
    for path in [
        "in.txt",
        "./sub/../in.txt",
        "sub/link",
        inside.to_str().unwrap(),
    ] {
        let text = call(&tool, json!({"path": path})).await.unwrap();
        assert!(text.ends_with("1\tinside\n"), "{path}: {text}");
    }
    let secret = tree.0.join("secret");
    for path in [
        "../secret",
        "sub/../../secret",
        "out",
        "out-absolute",
        "in-absolute",
        "up/secret",
        secret.to_str().unwrap(),
        "/etc/passwd",
    ] {
        let err = call(&tool, json!({"path": path})).await.unwrap_err();
        assert_eq!(err.kind(), ToolErrorKind::User, "{path}: {err:?}");
        assert!(err.message().contains("outside the root"), "{path}: {err}");
    }
}

/// Opening a pipe without a writer would never return.
#[cfg(unix)]
#[tokio::test]
async fn a_pipe_is_refused_not_waited_on() {
    let tree = Tree::new("pipe");
    let made = std::process::Command::new("mkfifo")
        .arg(tree.root().join("pipe"))
        .status();
    assert!(made.unwrap().success());
    let err = call(&tree.tool(), json!({"path": "pipe"}))
        .await
        .unwrap_err();
    assert!(err.message().contains("not a regular file"), "{err}");
}

/// The pipe is not there when the file is looked at, only when it is opened.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_pipe_swapped_in_is_not_waited_on() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    let tree = Tree::new("swap");
    let root = tree.root();
    tree.write("file", "text");
    let made = std::process::Command::new("mkfifo")
        .arg(root.join("pipe"))
        .status();
    assert!(made.unwrap().success());
    let done = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&done);
    let swapper = std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            for name in ["pipe", "file"] {
                let _ = fs::remove_file(root.join("next"));
                fs::hard_link(root.join(name), root.join("next")).unwrap();
                fs::rename(root.join("next"), root.join("a")).unwrap();
            }
        }
    });
    let tool = tree.tool();
    let mut stuck = false;
    for _ in 0..3000 {
        let read = call(&tool, json!({"path": "a"}));
        stuck |= tokio::time::timeout(Duration::from_secs(5), read)
            .await
            .is_err();
        if stuck {
            break;
        }
    }
    done.store(true, Ordering::Relaxed);
    swapper.join().unwrap();
    if stuck {
        // Lets the blocked thread go, or the test would not end.
        let _ = fs::OpenOptions::new()
            .write(true)
            .open(tree.root().join("pipe"));
    }
    assert!(!stuck);
}

#[tokio::test]
async fn a_name_with_spaces_around_it_is_found() {
    let tree = Tree::new("spaces");
    tree.write(" a ", "spaced");
    tree.write("b", "plain");
    for (path, text) in [(" a ", "spaced"), (" b ", "plain")] {
        let read = call(&tree.tool(), json!({"path": path})).await.unwrap();
        assert!(read.contains(text), "{path:?}");
    }
}
