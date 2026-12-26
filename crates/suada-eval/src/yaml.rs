//! Suites written in YAML.

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Map, Value};
use suada_core::{LlmProvider, Message};

use crate::Error;
use crate::grader::{
    Grader, approval_requested, completed, contains, contains_ignore_case, equals, matches_regex,
    no_approval_requested,
};
use crate::judge::Judge;
use crate::task::{PassPolicy, Suite, Task, TrialRule, Turn};
use crate::trajectory::{Args, CallMatch, ExpectedCall, Trajectory};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    suite: SuiteYaml,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SuiteYaml {
    name: String,
    trials: Option<NonZeroU32>,
    concurrency: Option<NonZeroUsize>,
    timeout: Option<String>,
    pass_rate_threshold: Option<f64>,
    tasks: Vec<TaskYaml>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskYaml {
    id: String,
    trials: Option<NonZeroU32>,
    timeout: Option<String>,
    #[serde(default)]
    pass: PassYaml,
    // One turn, or several.
    input: Option<String>,
    expect: Option<ExpectYaml>,
    #[serde(default)]
    turns: Vec<TurnYaml>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct PassYaml {
    all_trials: bool,
    min_score: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnYaml {
    input: String,
    #[serde(default)]
    expect: ExpectYaml,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct ExpectYaml {
    tools: Option<ToolsYaml>,
    answer: Option<AnswerYaml>,
    no_error: bool,
    hitl: Option<HitlYaml>,
    judge: Option<JudgeYaml>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolsYaml {
    mode: ModeYaml,
    #[serde(default)]
    include_subagents: bool,
    #[serde(default)]
    ignore_reused: bool,
    #[serde(default)]
    calls: Vec<CallYaml>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ModeYaml {
    Strict,
    InOrder,
    Unordered,
    Subset,
    Superset,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallYaml {
    name: String,
    args_exact: Option<String>,
    args_subset: Option<Map<String, Value>>,
    args_regex: Option<RegexYaml>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegexYaml {
    key: String,
    pattern: String,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct AnswerYaml {
    contains: Vec<String>,
    contains_fold: Vec<String>,
    regex: Option<String>,
    exact: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct HitlYaml {
    triggered: bool,
    tools: Vec<String>,
    none: bool,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct JudgeYaml {
    rubric: Option<String>,
    rubrics: Vec<String>,
    samples: Option<NonZeroU32>,
    include_trajectory: bool,
}

impl Suite {
    /// Reads a suite written in YAML. `judge` is the model behind `judge`
    /// blocks; the file never names one, so it holds no keys.
    ///
    /// A field that is not known is an error: a misspelt check would
    /// otherwise be a task that checks nothing.
    ///
    /// ```
    /// let suite = suada_eval::Suite::from_yaml(
    ///     r#"
    /// suite:
    ///   name: support
    ///   trials: 3
    ///   timeout: 1m30s
    ///   pass_rate_threshold: 0.9
    ///   tasks:
    ///     - id: refund
    ///       input: I want my money back for order 1001
    ///       pass: { all_trials: true }
    ///       expect:
    ///         no_error: true
    ///         tools:
    ///           mode: in_order # or strict, unordered, subset, superset
    ///           calls:
    ///             - name: find_order
    ///               args_subset: { id: 1001 }
    ///             - name: refund
    ///         answer: { contains_fold: [refund] } # or contains, regex, exact
    ///     - id: remembers
    ///       turns: # several turns share a session
    ///         - input: My name is An.
    ///         - input: What is my name?
    ///           expect: { answer: { contains: [An] } }
    /// "#,
    ///     None,
    /// )?;
    /// assert_eq!(suite.tasks.len(), 2);
    /// # Ok::<(), suada_eval::Error>(())
    /// ```
    ///
    /// `expect` also takes `hitl` (`triggered: true` with optional `tools`,
    /// or `none: true`) and `judge` (`rubric` or `rubrics`, `samples`,
    /// `include_trajectory`). A call can instead have `args_exact`, JSON in
    /// a string, or `args_regex` with a `key` and a `pattern`.
    ///
    /// # Errors
    ///
    /// [`Error::Yaml`] when it is not YAML of this shape, and
    /// [`Error::InvalidSuite`] with every other problem.
    pub fn from_yaml(text: &str, judge: Option<&Arc<dyn LlmProvider>>) -> Result<Self, Error> {
        let file: File = serde_saphyr::from_str(text).map_err(|err| Error::Yaml(Box::new(err)))?;
        let mut compiler = Compiler {
            judge,
            issues: Vec::new(),
        };
        let suite = compiler.suite(file.suite);
        let mut issues = compiler.issues;
        if let Err(Error::InvalidSuite(more)) = suite.validate() {
            issues.extend(more);
        }
        if issues.is_empty() {
            Ok(suite)
        } else {
            Err(Error::InvalidSuite(issues))
        }
    }
}

/// Builds the suite, collecting every problem on the way.
struct Compiler<'a> {
    judge: Option<&'a Arc<dyn LlmProvider>>,
    issues: Vec<String>,
}

impl Compiler<'_> {
    fn suite(&mut self, yaml: SuiteYaml) -> Suite {
        if yaml.name.is_empty() {
            self.issues.push("it has no name".to_owned());
        }
        let timeout = self.duration("the suite's timeout", yaml.timeout.as_deref());
        let tasks: Vec<_> = yaml.tasks.into_iter().map(|t| self.task(t)).collect();
        Suite {
            trials: yaml.trials.unwrap_or(NonZeroU32::MIN),
            concurrency: yaml.concurrency.unwrap_or(NonZeroUsize::MIN),
            timeout,
            pass_rate: yaml.pass_rate_threshold,
            ..Suite::new(yaml.name, tasks)
        }
    }

    fn task(&mut self, yaml: TaskYaml) -> Task {
        let at = format!("task {:?}", yaml.id);
        let single = yaml.input.is_some() || yaml.expect.is_some();
        if single && !yaml.turns.is_empty() {
            self.issues
                .push(format!("{at} has both input or expect, and turns"));
        } else if yaml.input.is_none() && yaml.turns.is_empty() {
            self.issues.push(format!("{at} has no input"));
        }
        // Without an input too, for the mistakes in what it expects.
        let turns: Vec<TurnYaml> = if single {
            vec![TurnYaml {
                input: yaml.input.unwrap_or_default(),
                expect: yaml.expect.unwrap_or_default(),
            }]
        } else {
            yaml.turns
        };
        let turns: Vec<_> = turns
            .into_iter()
            .enumerate()
            .map(|(n, turn)| {
                let graders = self.graders(&format!("{at}, turn {n}"), turn.expect);
                Turn::new(Message::user(turn.input), graders)
            })
            .collect();
        Task {
            trials: yaml.trials,
            timeout: self.duration(&format!("{at}: its timeout"), yaml.timeout.as_deref()),
            policy: PassPolicy {
                min_score: yaml.pass.min_score,
                trials: if yaml.pass.all_trials {
                    TrialRule::All
                } else {
                    TrialRule::Any
                },
            },
            ..Task::new(yaml.id, turns)
        }
    }

    fn graders(&mut self, at: &str, expect: ExpectYaml) -> Vec<Arc<dyn Grader>> {
        let issues = self.issues.len();
        let mut graders: Vec<Arc<dyn Grader>> = Vec::new();
        if let Some(tools) = expect.tools {
            graders.push(Arc::new(self.trajectory(at, tools)));
        }
        if let Some(answer) = expect.answer {
            let texts = || answer.contains.iter().chain(&answer.contains_fold);
            if texts().chain(&answer.regex).any(String::is_empty)
                || (texts().next().is_none() && answer.regex.is_none() && answer.exact.is_none())
            {
                self.issues
                    .push(format!("{at}: answer checks nothing, or for an empty text"));
            }
            if !answer.contains.is_empty() {
                graders.push(contains(answer.contains));
            }
            if !answer.contains_fold.is_empty() {
                graders.push(contains_ignore_case(answer.contains_fold));
            }
            if let Some(pattern) = &answer.regex {
                graders.extend(self.valid(at, matches_regex(pattern)));
            }
            graders.extend(answer.exact.map(equals));
        }
        if expect.no_error {
            graders.push(completed());
        }
        match expect.hitl {
            None => {}
            Some(hitl) if hitl.none == hitl.triggered || (hitl.none && !hitl.tools.is_empty()) => {
                self.issues.push(format!(
                    "{at}: hitl needs triggered: true, with or without tools, or none: true"
                ));
            }
            Some(hitl) if hitl.tools.iter().any(String::is_empty) => {
                self.issues
                    .push(format!("{at}: hitl names a tool without a name"));
            }
            Some(hitl) if hitl.none => graders.push(no_approval_requested()),
            Some(hitl) => graders.push(approval_requested(hitl.tools)),
        }
        if let Some(judge) = expect.judge {
            graders.extend(self.judge(at, judge));
        }
        if graders.is_empty() && self.issues.len() > issues {
            // The suite is refused; that this turn has no graders would be
            // a second complaint about one mistake.
            graders.push(completed());
        }
        graders
    }

    fn judge(&mut self, at: &str, yaml: JudgeYaml) -> Option<Arc<dyn Grader>> {
        let rubric: Vec<String> = yaml.rubric.into_iter().chain(yaml.rubrics).collect();
        if rubric.iter().any(|r| r.trim().is_empty()) || rubric.is_empty() {
            self.issues
                .push(format!("{at}: judge has no rubric, or an empty one"));
        }
        let Some(provider) = self.judge else {
            self.issues
                .push(format!("{at}: judge needs a model, and none was given"));
            return None;
        };
        let mut judge =
            Judge::new(Arc::clone(provider), rubric).with_tool_calls(yaml.include_trajectory);
        if let Some(samples) = yaml.samples {
            judge = judge.with_samples(samples);
        }
        Some(Arc::new(judge))
    }

    fn trajectory(&mut self, at: &str, yaml: ToolsYaml) -> Trajectory {
        let mode = match yaml.mode {
            ModeYaml::Strict => CallMatch::Strict,
            ModeYaml::InOrder => CallMatch::InOrder,
            ModeYaml::Unordered => CallMatch::Unordered,
            ModeYaml::Subset => CallMatch::Subset,
            ModeYaml::Superset => CallMatch::Superset,
        };
        if yaml.calls.is_empty() && matches!(yaml.mode, ModeYaml::InOrder | ModeYaml::Subset) {
            self.issues.push(format!(
                "{at}: tools names no calls, which this mode always accepts"
            ));
        }
        let calls: Vec<_> = yaml.calls.into_iter().map(|c| self.call(at, c)).collect();
        Trajectory::new(mode, calls)
            .with_sub_agents(yaml.include_subagents)
            .ignoring_reused(yaml.ignore_reused)
    }

    fn call(&mut self, at: &str, yaml: CallYaml) -> ExpectedCall {
        let at = format!("{at}, call {:?}", yaml.name);
        if yaml.name.is_empty() {
            self.issues.push(format!("{at} has no name"));
        }
        let regex = yaml.args_regex.as_ref();
        if regex.is_some_and(|r| r.key.is_empty() || r.pattern.is_empty()) {
            self.issues
                .push(format!("{at}: args_regex has no key or no pattern"));
        }
        if yaml.args_subset.as_ref().is_some_and(Map::is_empty) {
            self.issues
                .push(format!("{at}: args_subset names no fields"));
        }
        let args = match (yaml.args_exact, yaml.args_subset, yaml.args_regex) {
            (None, None, None) => Args::any(),
            (Some(json), None, None) => {
                if let Err(err) = serde_json::from_str::<Value>(&json) {
                    self.issues
                        .push(format!("{at}: args_exact is not JSON: {err}"));
                }
                Args::exact(json)
            }
            (None, Some(fields), None) => Args::subset(fields),
            (None, None, Some(regex)) => self
                .valid(&at, Args::regex(regex.key, &regex.pattern))
                .unwrap_or_else(Args::any),
            _ => {
                self.issues.push(format!(
                    "{at} has more than one of args_exact, args_subset and args_regex"
                ));
                Args::any()
            }
        };
        ExpectedCall::new(yaml.name).with_args(args)
    }

    fn valid<T>(&mut self, at: &str, result: Result<T, Error>) -> Option<T> {
        result
            .map_err(|err| {
                let cause = std::error::Error::source(&err).map(ToString::to_string);
                self.issues
                    .push(format!("{at}: {err}: {}", cause.unwrap_or_default()));
            })
            .ok()
    }

    fn duration(&mut self, what: &str, text: Option<&str>) -> Option<Duration> {
        let text = text?;
        let duration = parse_duration(text);
        if duration.is_none() {
            self.issues.push(format!(
                "{what}, {text:?}, is not a time such as 30s or 1m30s"
            ));
        }
        duration
    }
}

/// `1h`, `1m30s`, `1.5s`, `250ms`: numbers with units, added up. Zero is
/// no time to run in, so it is refused.
fn parse_duration(text: &str) -> Option<Duration> {
    let mut rest = text.trim();
    let mut seconds = 0.0;
    while !rest.is_empty() {
        let digits = rest.find(|c: char| !c.is_ascii_digit() && c != '.')?;
        let (number, tail) = rest.split_at_checked(digits)?;
        let unit = tail
            .find(|c: char| !c.is_alphabetic())
            .unwrap_or(tail.len());
        let (unit, tail) = tail.split_at_checked(unit)?;
        let scale = match unit {
            "ns" => 1e-9,
            "us" | "µs" | "μs" => 1e-6,
            "ms" => 1e-3,
            "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            _ => return None,
        };
        seconds += number.parse::<f64>().ok()? * scale;
        rest = tail;
    }
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|d| !d.is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_are_read_as_go_reads_them() {
        let ms = |n| Some(Duration::from_millis(n));
        assert_eq!(parse_duration("250ms"), ms(250));
        assert_eq!(parse_duration("1m30s"), ms(90_000));
        assert_eq!(parse_duration("500us"), Some(Duration::from_micros(500)));
        assert_eq!(parse_duration("2µs"), Some(Duration::from_micros(2)));
        assert_eq!(parse_duration("1.5h"), ms(5_400_000));
        for bad in ["", "30", "s", "5 s", "1d", "-1s", "0s", "1..2s", "1s2"] {
            assert_eq!(parse_duration(bad), None, "{bad:?}");
        }
    }
}
