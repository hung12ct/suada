//! `JUnit` XML.

use std::fmt::Write as _;

use super::{Outcome, SuiteReport, TaskReport};

pub(super) fn render(report: &SuiteReport) -> String {
    let summary = &report.summary;
    let totals = format!(
        r#"name="{}" tests="{}" failures="{}" errors="{}" skipped="{}" time="{}""#,
        Escaped(&report.suite),
        report.tasks.len(),
        summary.failed,
        summary.errors,
        summary.inconclusive,
        summary.duration.as_secs_f64()
    );
    let mut out = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites {totals}>\n  <testsuite {totals}>\n"
    );
    for task in &report.tasks {
        case(&mut out, task);
    }
    out.push_str("  </testsuite>\n</testsuites>\n");
    out
}

fn case(out: &mut String, task: &TaskReport) {
    // Writing to a `String` cannot fail.
    let _ = write!(
        out,
        r#"    <testcase name="{}" time="{}">"#,
        Escaped(&task.task_id),
        task.latency().as_secs_f64()
    );
    let element = match task.outcome {
        Outcome::Passed => {
            out.push_str("</testcase>\n");
            return;
        }
        Outcome::Failed => "failure",
        Outcome::Error => "error",
        Outcome::Inconclusive => "skipped",
    };
    let passed = task
        .trials
        .iter()
        .filter(|t| t.outcome == Outcome::Passed)
        .count();
    let _ = writeln!(
        out,
        "\n      <{element} message=\"{passed}/{} trials passed\">{}</{element}>\n    </testcase>",
        task.trials.len(),
        Escaped(&task.problems().join("\n"))
    );
}

/// Text as XML character data. Characters XML 1.0 does not allow are left
/// out: a tool result can hold them, and a parser would refuse the file.
struct Escaped<'a>(&'a str);

impl std::fmt::Display for Escaped<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for c in self.0.chars() {
            match c {
                '&' => f.write_str("&amp;")?,
                '<' => f.write_str("&lt;")?,
                '>' => f.write_str("&gt;")?,
                '"' => f.write_str("&#34;")?,
                '\'' => f.write_str("&#39;")?,
                // A parser would turn these into spaces in an attribute.
                '\t' => f.write_str("&#x9;")?,
                '\n' => f.write_str("&#xA;")?,
                '\r' => f.write_str("&#xD;")?,
                '\0'..='\u{1f}' | '\u{fffe}' | '\u{ffff}' => {}
                c => f.write_char(c)?,
            }
        }
        Ok(())
    }
}
