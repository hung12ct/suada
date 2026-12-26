//! Evaluation: a suite in YAML run against an agent several times, graded by
//! code and by a judge model, and reported in Markdown.
//!
//! ```sh
//! cargo run -p suada-examples --example eval
//! ```

#![expect(clippy::print_stdout, reason = "the example's output")]

use std::sync::{Arc, Mutex, PoisonError};

use suada::eval::{Runner, Suite, Transcript, regrade};
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

const SUITE: &str = r"
suite:
  name: support
  trials: 3
  timeout: 30s
  tasks:
    - id: refund
      input: I want my money back for order 1001.
      expect:
        no_error: true
        answer: { contains_fold: [refund] }
        tools:
          mode: in_order
          calls:
            - { name: find_order, args_subset: { id: 1001 } }
        judge: { rubric: The answer is polite., samples: 1 }
    - id: refund-every-time
      pass: { all_trials: true }
      input: I want my money back for order 1001.
      expect: { answer: { contains: [40 USD] } }
";

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct OrderArgs {
    /// The order ID.
    id: u64,
}

/// The agent under test. Its second trial forgets to name the amount.
fn support_agent(trial: u32) -> Result<Agent, Box<dyn std::error::Error + Send + Sync>> {
    let find_order = FnTool::new(
        "find_order",
        "Looks an order up",
        |args: OrderArgs, _: ToolCx| async move {
            Ok::<_, ToolError>(ToolOutput::text(format!("order {}: 40 USD", args.id)))
        },
    )?;
    let mut tools = Registry::builder();
    tools.register(find_order)?;
    let answer = if trial == 2 {
        "Sorry about that! Your refund is on its way."
    } else {
        "Sorry about that! Your refund of 40 USD is on its way."
    };
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("1", "find_order", r#"{"id":1001}"#)]),
        Turn::text(answer),
    ]));
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()));
    Ok(agent.tools(tools.build()?).build())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let judge: Arc<dyn LlmProvider> = Arc::new(ScriptedProvider::new([]).with_default(Turn::text(
        r#"{"reasoning":"It says sorry.","score":1.0,"verdict":"pass"}"#,
    )));
    let suite = Suite::from_yaml(SUITE, Some(&judge))?;

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&recorded);
    let runner = Runner::new(|id| async move { support_agent(id.trial) })
        .on_trial(|trial| println!("{} #{}: {:?}", trial.task_id, trial.trial, trial.outcome))
        .on_transcript(move |t: &Transcript| {
            sink.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(t.clone());
        });
    let report = runner.run(&suite).await?;
    println!();
    report.write_markdown(std::io::stdout())?;

    // A changed check is tried on the saved runs, without the agent.
    let mut lenient = suite;
    lenient.pass_rate = Some(0.5);
    let transcripts = std::mem::take(&mut *recorded.lock().unwrap_or_else(PoisonError::into_inner));
    let again = regrade(&lenient, transcripts).await?;
    println!(
        "\nwith a pass rate of 50%: {}",
        if again.passed() { "ok" } else { "not ok" }
    );

    // In a test or a CI step, `check` turns a failed suite into an error.
    if let Err(err) = report.check() {
        println!("\n{err}");
    }
    Ok::<_, Box<dyn std::error::Error>>(())
}
