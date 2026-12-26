//! Markdown for a pull-request comment.

use std::fmt::Write as _;
use std::time::Duration;

use super::{Outcome, SuiteReport, TaskReport, label};

pub(super) fn render(report: &SuiteReport) -> String {
    let summary = &report.summary;
    // Writing to a `String` cannot fail.
    let mut out = format!(
        "## Eval: {} — {}/{} passed ({:.1}%)\n\n",
        inline(&report.suite),
        summary.passed,
        summary.tasks,
        summary.pass_rate * 100.0
    );
    out.push_str("| Task | Result | pass@k | pass^k | Tokens | Cost | Latency (avg) |\n");
    out.push_str("|------|--------|--------|--------|-------:|-----:|--------------:|\n");
    for task in &report.tasks {
        row(&mut out, task);
    }
    for task in &report.tasks {
        if task.outcome == Outcome::Passed {
            continue;
        }
        let _ = write!(
            out,
            "\n<details><summary>{} — failures</summary>\n\n",
            html(&task.task_id)
        );
        for line in task.problems() {
            let _ = writeln!(out, "- {}", quoted(&line));
        }
        out.push_str("\n</details>\n");
    }
    let _ = writeln!(
        out,
        "\nTotals: {} tokens · ${:.4} · {}",
        summary.total_usage.total_tokens,
        summary.total_cost_usd,
        Rounded(summary.duration)
    );
    if summary.grading_usage.total_tokens > 0 {
        let _ = writeln!(
            out,
            "Grading: {} tokens",
            summary.grading_usage.total_tokens
        );
    }
    if summary
        .required_pass_rate
        .is_some_and(|rate| summary.pass_rate < rate)
    {
        out.push_str("\n⚠️ Pass rate below threshold.\n");
    }
    out
}

fn row(out: &mut String, task: &TaskReport) {
    let trials = u32::try_from(task.trials.len()).unwrap_or(u32::MAX).max(1);
    let tokens: u64 = task.trials.iter().map(|t| t.usage.total_tokens).sum();
    let cost: f64 = task.trials.iter().map(|t| t.cost_usd).sum();
    let yes_no = |yes| if yes { "yes" } else { "no" };
    let _ = writeln!(
        out,
        "| {} | {} | {} | {} | {} | ${:.4} | {} |",
        inline(&task.task_id),
        label(task.outcome),
        yes_no(task.any_passed()),
        yes_no(task.all_passed()),
        tokens / u64::from(trials),
        cost / f64::from(trials),
        Rounded(task.latency() / trials)
    );
}

/// A name on one line and in one cell, shown as written.
fn inline(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '\n' | '\r' => out.push(' '),
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '\\' | '|' | '`' | '*' | '_' | '[' | ']' | '!' | '~' => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out
}

/// A name in an HTML element, where Markdown is not read.
fn html(name: &str) -> String {
    name.replace(['\n', '\r'], " ")
        .replace('&', "&amp;")
        .replace('<', "&lt;")
}

/// Text that may quote a model, as code: in a comment on a pull request, a
/// mention or an image in it would reach people.
fn quoted(text: &str) -> String {
    let text = text.replace(['\n', '\r'], " ");
    // A fence longer than any run of backticks inside.
    let run = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(run + 1);
    let pad = if run > 0 { " " } else { "" };
    format!("{fence}{pad}{text}{pad}{fence}")
}

/// A duration to the millisecond, as `1m2.5s`, `1.25s` or `3ms`.
struct Rounded(Duration);

impl std::fmt::Display for Rounded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // To the nearest millisecond.
        let millis = (self.0 + Duration::from_micros(500)).as_millis();
        if (1..1000).contains(&millis) {
            return write!(f, "{millis}ms");
        }
        let (minutes, millis) = (millis / 60_000, millis % 60_000);
        if minutes >= 60 {
            write!(f, "{}h", minutes / 60)?;
        }
        if minutes > 0 {
            write!(f, "{}m", minutes % 60)?;
        }
        let (seconds, fraction) = (millis / 1000, millis % 1000);
        if fraction == 0 {
            write!(f, "{seconds}s")
        } else {
            let fraction = format!("{fraction:03}");
            write!(f, "{seconds}.{}s", fraction.trim_end_matches('0'))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_read_as_go_prints_them() {
        for (micros, want) in [
            (0, "0s"),
            (400, "0s"),
            (1_500, "2ms"),
            (999_600, "1s"),
            (1_250_000, "1.25s"),
            (62_500_000, "1m2.5s"),
            (60_000_000, "1m0s"),
            (3_600_000_000, "1h0m0s"),
        ] {
            let got = Rounded(Duration::from_micros(micros)).to_string();
            assert_eq!(got, want, "{micros} µs");
        }
    }
}
