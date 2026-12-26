//! Suites read from YAML.
#![cfg(feature = "yaml")]
// clippy's test exemption covers `#[test]` fns, not shared helpers here.
#![expect(clippy::panic)]

use std::sync::Arc;
use std::time::Duration;

use suada_core::LlmProvider;
use suada_eval::{Error, Suite, TrialRule};
use suada_llm::fake::ScriptedProvider;

fn issues(text: &str) -> Vec<String> {
    match Suite::from_yaml(text, None) {
        Err(Error::InvalidSuite(issues)) => issues,
        other => panic!("{other:?}"),
    }
}

#[test]
fn every_field_reaches_the_suite() {
    let judge: Arc<dyn LlmProvider> = Arc::new(ScriptedProvider::new([]));
    let suite = Suite::from_yaml(
        r#"
suite:
  name: full
  trials: 3
  concurrency: 4
  timeout: 1m30s
  pass_rate_threshold: 0.9
  tasks:
    - id: one
      trials: 5
      timeout: 10s
      pass: { all_trials: true, min_score: 0.5 }
      input: hi
      expect:
        no_error: true
        hitl: { triggered: true, tools: [delete] }
        judge: { rubric: polite, samples: 1, include_trajectory: true }
        answer: { contains: [a], contains_fold: [b], regex: "^c", exact: d }
        tools:
          mode: superset
          include_subagents: true
          ignore_reused: true
          calls:
            - { name: x, args_exact: '{"a":1}' }
            - { name: y, args_subset: { id: 9007199254740993 } }
            - { name: z, args_regex: { key: q, pattern: "^h" } }
    - id: two
      turns:
        - input: scene
        - input: then
          expect: { hitl: { none: true } }
"#,
        Some(&judge),
    )
    .unwrap();
    assert_eq!((suite.trials.get(), suite.concurrency.get()), (3, 4));
    assert_eq!(suite.timeout, Some(Duration::from_secs(90)));
    assert_eq!(suite.pass_rate, Some(0.9));
    let one = &suite.tasks[0];
    assert_eq!(one.trials.map(std::num::NonZero::get), Some(5));
    assert_eq!(one.timeout, Some(Duration::from_secs(10)));
    assert_eq!(one.policy.trials, TrialRule::All);
    assert_eq!(one.policy.min_score, Some(0.5));
    let names: Vec<_> = one.turns[0].graders.iter().map(|g| g.name()).collect();
    assert_eq!(
        names,
        [
            "trajectory:superset",
            "contains",
            "contains_fold",
            "regexp",
            "exact",
            "no_error",
            "hitl_triggered",
            "judge"
        ]
    );
    assert_eq!(suite.tasks[1].turns.len(), 2);
    assert_eq!(suite.tasks[1].turns[1].graders[0].name(), "no_hitl");
}

#[test]
fn every_problem_is_listed_at_once() {
    let got = issues(
        r#"
suite:
  name: ""
  timeout: soon
  tasks:
    - id: a
      input: hi
      expect:
        judge: {}
        hitl: {}
        answer: { regex: "(" }
        tools:
          mode: strict
          calls:
            - { name: x, args_exact: "{" }
            - { name: y, args_subset: { a: 1 }, args_regex: { key: k, pattern: p } }
    - id: a
      pass: { min_score: 2 }
    - id: c
      input: hi
      expect: { no_error: true }
      turns: [{ input: hi }]
"#,
    );
    let starts = [
        "it has no name",
        "the suite's timeout, \"soon\", is not a time",
        "task \"a\", turn 0, call \"x\": args_exact is not JSON",
        "task \"a\", turn 0, call \"y\" has more than one of",
        "task \"a\", turn 0: eval: invalid regular expression \"(\": ",
        "task \"a\", turn 0: hitl needs triggered: true",
        "task \"a\", turn 0: judge has no rubric",
        "task \"a\", turn 0: judge needs a model",
        "task \"a\" has no input",
        "task \"a\": the minimum score is not above 0",
        "task \"c\" has both input or expect, and turns",
        "two tasks have the ID \"a\"",
        "task \"a\" has no graders",
    ];
    assert_eq!(got.len(), starts.len(), "{got:#?}");
    for want in starts {
        assert!(got.iter().any(|g| g.starts_with(want)), "{want}: {got:#?}");
    }
}

/// Go ignores the field, and the task passes whatever the agent says.
#[test]
fn a_misspelt_check_is_refused() {
    let text =
        "suite: { name: s, tasks: [{ id: a, input: q, expect: { anser: { contains: [x] } } }] }";
    let Err(Error::Yaml(err)) = Suite::from_yaml(text, None) else {
        panic!("accepted");
    };
    assert!(err.to_string().contains("anser"), "{err}");
}

#[test]
fn checks_that_accept_anything_are_refused() {
    for (expect, why) in [
        ("answer: {}", "answer checks nothing"),
        ("answer: { contains: [''] }", "answer checks nothing"),
        (
            "answer: { regex: a, contains_fold: [''] }",
            "answer checks nothing",
        ),
        ("tools: { mode: subset }", "tools names no calls"),
        (
            "tools: { mode: in_order, calls: [] }",
            "tools names no calls",
        ),
        (
            "tools: { mode: strict, calls: [{ name: '' }] }",
            "has no name",
        ),
        (
            "tools: { mode: strict, calls: [{ name: a, args_regex: { key: '', pattern: a } }] }",
            "args_regex has no key or no pattern",
        ),
        (
            "tools: { mode: strict, calls: [{ name: a, args_regex: { key: a, pattern: '' } }] }",
            "args_regex has no key or no pattern",
        ),
        (
            "tools: { mode: strict, calls: [{ name: a, args_subset: {} }] }",
            "args_subset names no fields",
        ),
        ("answer: { regex: '' }", "answer checks nothing"),
        ("hitl: { none: true, tools: [x] }", "hitl needs"),
        ("hitl: { triggered: true, tools: [''] }", "without a name"),
        ("judge: { rubrics: [a, ' '] }", "or an empty one"),
    ] {
        let text = format!(
            "suite: {{ name: s, tasks: [{{ id: a, input: q, expect: {{ no_error: true, {expect} }} }}] }}"
        );
        let got = issues(&text);
        assert!(
            got.iter().any(|issue| issue.contains(why)),
            "{expect}: {got:?}"
        );
    }
    let idle =
        "suite: { name: s, tasks: [{ id: a, input: q, expect: { tools: { mode: strict } } }] }";
    assert!(Suite::from_yaml(idle, None).is_ok());
    // In Go 0 is "not set"; here it would accept any answer.
    for zero in [
        "pass_rate_threshold: 0",
        "tasks: [{ id: a, pass: { min_score: 0 }, input: q, expect: { no_error: true } }]",
    ] {
        let rest = if zero.starts_with("tasks") {
            ""
        } else {
            ", tasks: [{ id: a, input: q, expect: { no_error: true } }]"
        };
        assert_eq!(
            issues(&format!("suite: {{ name: s, {zero}{rest} }}")).len(),
            1
        );
    }
}

#[test]
fn one_mistake_is_one_complaint() {
    let judged =
        "suite: { name: s, tasks: [{ id: a, input: q, expect: { judge: { rubric: r } } }] }";
    let got = issues(judged);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].contains("judge needs a model"));
    let without_input = "suite: { name: s, tasks: [{ id: a, expect: { no_error: true } }] }";
    assert_eq!(issues(without_input), ["task \"a\" has no input"]);
}
