//! Phase 11 gate: a suite written in YAML for Go's `pkg/eval` grades
//! transcripts saved by Go to the same result and the same reports, and a
//! run leaves the same transcript. Documented differences:
//! - Go passes a turn no grader decided and leaves out a grader that
//!   failed; Rust has outcomes for both. Such cases are not recorded.
//! - `JUnit` totals also count errors.
//! - Go never records `max_iters`: the limit event that follows overwrites
//!   it with `limit_exhausted`.
//! - Go's answer keeps what the model wrote before calling tools.

// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::unwrap_used)]

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use suada_agent::{Agent, ModelPricing};
use suada_conformance::{fixtures_root, load_dir};
use suada_core::{TokenUsage, ToolCall};
use suada_eval::{
    End, Outcome, Runner, Suite, SuiteReport, Task, Transcript, Verdict, completed,
    read_transcripts, regrade,
};
use suada_history::InMemorySessions;
use suada_llm::fake::{ScriptedProvider, Turn};
use suada_tools::Registry;
use suada_tools::fake::FakeTool;

fn payload<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let fixtures = load_dir(&fixtures_root().join("eval")).unwrap();
    let fixture = fixtures.into_iter().find(|f| f.name == name).unwrap();
    serde_json::from_value(fixture.payload).unwrap()
}

#[derive(Deserialize)]
struct Graded {
    suite: String,
    transcripts: String,
    report: Value,
    junit: String,
    markdown: String,
}

/// The report's tasks in Go's shape.
fn tasks(report: &SuiteReport) -> Value {
    let task = |t: &suada_eval::TaskReport| {
        let trials: Vec<_> = t
            .trials
            .iter()
            .map(|trial| {
                let turns: Vec<_> = trial
                    .turns
                    .iter()
                    .map(|turn| {
                        let grades: Vec<_> = turn
                            .grades
                            .iter()
                            .map(|g| {
                                json!([g.grader, g.verdict == Verdict::Pass, g.score, g.reason])
                            })
                            .collect();
                        json!([
                            turn.outcome == Outcome::Passed,
                            turn.input,
                            turn.final_answer,
                            turn.tool_calls,
                            grades
                        ])
                    })
                    .collect();
                json!([
                    trial.trial,
                    trial.outcome == Outcome::Passed,
                    trial.usage.total_tokens,
                    trial.latency.as_nanos().to_string(),
                    trial.terminated_by,
                    turns
                ])
            })
            .collect();
        json!([
            t.task_id,
            t.outcome == Outcome::Passed,
            t.any_passed(),
            t.all_passed(),
            trials
        ])
    };
    report.tasks.iter().map(task).collect()
}

fn go_tasks(report: &Value) -> Value {
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    list(&report["tasks"])
        .iter()
        .map(|t| {
            let trials: Vec<_> = list(&t["trials"])
                .iter()
                .map(|trial| {
                    let turns: Vec<_> = list(&trial["turns"])
                        .iter()
                        .map(|turn| {
                            let grades: Vec<_> = list(&turn["grades"])
                                .iter()
                                .map(|g| {
                                    let score = g["score"].as_f64().unwrap_or_default();
                                    let reason = g["reason"].as_str().unwrap_or_default();
                                    json!([g["grader"], g["pass"], score, reason])
                                })
                                .collect();
                            let calls: Vec<_> = list(&turn["tool_calls"])
                                .into_iter()
                                .map(|mut call| {
                                    // Go leaves out empty arguments.
                                    let call_args =
                                        call["args"].as_str().unwrap_or_default().to_owned();
                                    call["args"] = call_args.into();
                                    call
                                })
                                .collect();
                            json!([
                                turn["pass"],
                                turn["input"],
                                turn["final_answer"],
                                calls,
                                grades
                            ])
                        })
                        .collect();
                    json!([
                        trial["trial"],
                        trial["pass"],
                        trial["usage"]["total_tokens"],
                        trial["latency"].to_string(),
                        trial["terminated_by"],
                        turns
                    ])
                })
                .collect();
            json!([
                t["task_id"],
                t["pass"],
                t["pass_at_k"],
                t["pass_all_k"],
                trials
            ])
        })
        .collect()
}

#[tokio::test]
async fn saved_transcripts_grade_to_the_reports_go_writes() {
    let want: Graded = payload("grade");
    let suite = Suite::from_yaml(&want.suite, None).unwrap();
    let transcripts = read_transcripts(want.transcripts.as_bytes()).unwrap();
    let mut report = regrade(&suite, transcripts).await.unwrap();
    assert_eq!(tasks(&report), go_tasks(&want.report));
    let go = &want.report["summary"];
    let summary = &report.summary;
    assert_eq!(
        json!([summary.tasks, summary.passed, summary.failed]),
        json!([go["tasks"], go["passed"], go["failed"]])
    );
    assert_eq!(!report.passed(), go["below_threshold"]);

    report.summary.duration = Duration::from_millis(2500);
    let mut junit = Vec::new();
    report.write_junit(&mut junit).unwrap();
    let junit = String::from_utf8(junit)
        .unwrap()
        .replace(r#" errors="0""#, "");
    assert_eq!(junit, want.junit);
    let mut markdown = Vec::new();
    report.write_markdown(&mut markdown).unwrap();
    // Quoted text is in code spans here; Go lets it be Markdown.
    let markdown = String::from_utf8(markdown)
        .unwrap()
        .replace("\n- `", "\n- ")
        .replace("`\n", "\n");
    assert_eq!(markdown, want.markdown);
}

#[derive(Deserialize)]
struct Captured {
    name: String,
    max_iters: u32,
    script: Vec<TurnSpec>,
    tools: Vec<ToolSpec>,
    input: String,
    transcript: Transcript,
}

#[derive(Clone, Deserialize)]
struct TurnSpec {
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Vec<CallSpec>,
    usage: TokenUsage,
}

#[derive(Clone, Deserialize)]
struct CallSpec {
    id: String,
    name: String,
    args: String,
}

#[derive(Deserialize)]
struct ToolSpec {
    name: String,
    result: String,
    #[serde(default)]
    requires_confirmation: bool,
}

fn agent(case: &Captured) -> Agent {
    let turns = case.script.iter().cloned().map(|turn| {
        let reply = if turn.tool_calls.is_empty() {
            Turn::text(turn.content)
        } else {
            let calls = turn.tool_calls.into_iter();
            Turn::tool_calls(
                calls
                    .map(|c| ToolCall::new(c.id, c.name, c.args))
                    .collect::<Vec<_>>(),
            )
        };
        reply.with_usage(turn.usage)
    });
    let mut tools = Registry::builder();
    for spec in &case.tools {
        let tool = FakeTool::new(&spec.name)
            .with_descriptor(|d| d.with_confirmation(spec.requires_confirmation))
            .with_result(&spec.result);
        tools.register(tool).unwrap();
    }
    let llm = Arc::new(ScriptedProvider::new(turns.collect::<Vec<_>>()));
    Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(tools.build().unwrap())
        .max_iters(case.max_iters.try_into().unwrap())
        .pricing("m", ModelPricing::new(1000.0, 2000.0))
        .build()
}

#[tokio::test]
async fn a_run_leaves_the_transcript_it_does_in_go() {
    let cases: Vec<Captured> = payload("capture");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let transcript = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&transcript);
        let runner = Runner::new(|_| async { Ok::<_, Infallible>(agent(&case)) })
            .on_transcript(move |t: &Transcript| *sink.lock().unwrap() = Some(t.clone()));
        let suite = Suite::new("s", [Task::single("t", &case.input, [completed()])]);
        runner.run(&suite).await.unwrap();

        let mut got = transcript.lock().unwrap().take().unwrap();
        let want = case.transcript;
        assert!((got.cost_usd - want.cost_usd).abs() < 1e-9, "{}", case.name);
        // The run's names, times and random IDs.
        got.cost_usd = want.cost_usd;
        got.task_id.clone_from(&want.task_id);
        got.trial = want.trial;
        got.session_key.clone_from(&want.session_key);
        got.latency = want.latency;
        if case.name == "max_iters" {
            assert_eq!((got.end, want.end), (End::MaxIters, End::LimitExhausted));
            got.end = want.end;
        }
        for call in &mut got.tool_calls {
            call.id.clear();
        }
        assert_eq!(
            serde_json::to_value(&got).unwrap(),
            serde_json::to_value(&want).unwrap(),
            "{}",
            case.name
        );
    }
}
