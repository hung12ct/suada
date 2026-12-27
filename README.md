# suada

*Sữa đá*: Vietnamese iced milk coffee, several ingredients blended into one
drink. suada blends models, tools and memory into one agent.

A Rust library for building LLM agents: a deterministic ReAct loop, parallel tool
execution, typed event streaming, human-in-the-loop approvals, and token-budget-aware
context management. It ports the features of the Go library
[gopheragent](https://github.com/hung12ct/gopheragent), redesigned for idiomatic,
high-performance Rust; its observable behavior is checked against the Go
implementation with recorded fixtures.

**Status:** feature-complete for a first release, not yet published. See the
[changelog](https://github.com/hung12ct/suada/blob/main/CHANGELOG.md) for what is in it, and
[PLAN.md](https://github.com/hung12ct/suada/blob/main/PLAN.md) for the roadmap.

## What it does

- **The loop.** Model turns and tool turns until a final answer, with a pull-driven
  event stream: dropping it cancels the run, and nothing is spawned to drive it. Every
  step is saved through a `SessionManager`.
- **Tools.** Typed tools from closures (`FnTool`, schemas derived with `schemars`),
  parallel waves under a concurrency cap, speculative starts while the model streams,
  references between calls (`<output_of:ID.field>`), middleware, a cache of results
  (`ToolCache`), and embedding-based tool selection for large catalogs.
- **Resilience.** Retries of transient model errors, degraded results, a loop
  detector, soft landing at the iteration cap, self-critique rounds.
- **Context.** History windows, trimming, compaction into a running summary, dynamic
  context, prompt-cache breakpoints, and a trace of every rewrite.
- **Cost.** Per-run cost events, token or dollar budgets per session, thinking budgets.
- **Control.** Permission rules, approvals (waiting or deferred across processes),
  resume, continue, regenerate, fork, plan mode.
- **Workers.** Sub-agents called as tools, their events forwarded to the caller's
  stream; background tasks the model starts, steers, checks and cancels; a task list
  the model keeps for the UI.
- **Skills.** Instructions in the Agent Skills format (feature `skills`): the prompt lists
  them, the model reads one when a task needs it, and those from a source you do not
  trust only after a person approves.
- **Built-in tools.** HTTP requests, web pages as text, text files and web search, each
  behind its feature (`http-request`, `read-url`, `file-read`, `web-search`). HTTP
  requests and page reads reach the public internet or the hosts you name, never your
  private network by accident, and files stay below one directory.
- **MCP.** Tools of Model Context Protocol servers, over stdio (feature `mcp-stdio`) or
  streamable HTTP (`mcp-http`), with approval by default and bounds on what a server can send.
- **Observability.** `tracing` spans with the OpenTelemetry GenAI attributes for runs,
  model calls, tool calls, approvals, consolidations and background tasks; prompts and
  answers on them only when asked for. Traces and metrics to any OTLP collector (feature
  `telemetry-http` or `telemetry-grpc`), and token counters for a Prometheus scrape.
- **Audit.** Every tool call, approval, policy ruling and rejected request as a numbered
  record, signed when you give a key (feature `auditlog`), to a file or an OTLP collector
  (`auditlog-http`, `auditlog-grpc`), with a check that finds changed records and gaps, and a fail-closed mode: no record, no action.
- **Evaluation.** Suites of tasks (feature `eval`), in code or YAML (`eval-yaml`), run several times
  against your agent and graded by answer, tool calls, approvals or a judge model; saved
  runs can be graded again; reports in JSON, JUnit XML and Markdown.
- **Extras.** Run, model-call, event, tool-result and retry hooks; memory notes
  across sessions, in memory or in a store you implement, with background consolidation;
  behavior profiles of a session's user; structured output (`generate_typed::<T>()`).
- **Providers.** Anthropic Claude (feature `anthropic`); OpenAI and Azure (feature
  `openai`) through the Responses API, and any endpoint that speaks Chat Completions:
  Ollama, vLLM, Groq, OpenRouter, DeepSeek; Google Gemini on the Gemini API or Vertex AI
  (feature `gemini`). Embeddings and speech to text through the same endpoints, and media
  description (`Analyzer`) over any provider that takes images.

## Example

```toml
[dependencies]
suada = { git = "https://github.com/hung12ct/suada", features = ["fake"] }
futures-util = "0.3"
schemars = "1"
serde = { version = "1", features = ["derive"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust
use std::sync::Arc;

use futures_util::StreamExt as _;
use suada::llm::fake::{ScriptedProvider, Turn};
use suada::prelude::*;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WeatherArgs {
    /// The city to look up.
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let weather = FnTool::new(
        "weather",
        "Current weather for a city",
        |args: WeatherArgs, _: ToolCx| async move {
            Ok::<_, ToolError>(ToolOutput::text(format!("{}: 21°C, clear", args.city)))
        },
    )?;
    let mut tools = Registry::builder();
    tools.register(weather)?;

    // A scripted model (feature `fake`), so this runs offline; use `suada::anthropic::Anthropic`
    // (feature `anthropic`) or `suada::openai::OpenAi` (feature `openai`) for a real one.
    let llm = Arc::new(ScriptedProvider::new([
        Turn::tool_calls([ToolCall::new("call_1", "weather", r#"{"city":"Hanoi"}"#)]),
        Turn::text("It is 21°C and clear in Hanoi."),
    ]));
    let sessions = Arc::new(InMemorySessions::new().with_system_prompt("You are terse."));
    let agent = Agent::builder(llm, sessions).tools(tools.build()?).build();

    let mut run = agent.run("demo", Message::user("Weather in Hanoi?"));
    while let Some(event) = run.next().await {
        println!("{}", event.wire_type());
    }
    Ok(())
}
```

A web cockpit with approvals, plans, tasks, memory and traces, offline until you name a
provider (see [`demo/`](https://github.com/hung12ct/suada/tree/main/demo)):

```sh
cargo run -p suada-demo
```

More in [`examples/`](https://github.com/hung12ct/suada/tree/main/examples), each runnable offline:

```sh
cargo run -p suada-examples --example tool_loop
cargo run -p suada-examples --example hooks_memory
cargo run -p suada-examples --example sessions
cargo run -p suada-examples --example profile
cargo run -p suada-examples --example subagents
cargo run -p suada-examples --example openai_compat
cargo run -p suada-examples --example gemini
cargo run -p suada-examples --example mcp
cargo run -p suada-examples --example telemetry
cargo run -p suada-examples --example auditlog
cargo run -p suada-examples --example skills
cargo run -p suada-examples --example eval
cargo run -p suada-examples --example builtin_tools
```

## Crates

| Crate | What it holds |
|---|---|
| `suada` | The facade: re-exports the crates below, with a `prelude` |
| `suada-core` | Messages, events, the `LlmProvider`, `Transcriber` and `NoteStore` contracts |
| `suada-agent` | The agent loop |
| `suada-tools` | The `Tool` trait, registries, schemas, middleware, selection |
| `suada-mcp` | The Model Context Protocol client |
| `suada-llm` | Provider-neutral plumbing: routing, SSE, HTTP retry, a scripted fake |
| `suada-anthropic` | The Anthropic provider |
| `suada-openai` | The OpenAI provider, for compatible endpoints too, its embedder and transcriber |
| `suada-gemini` | The Gemini provider, on the Gemini API or Vertex AI, its embedder and transcriber |
| `suada-history` | Session stores: in memory, files, MySQL, Postgres, SQLite |
| `suada-memory` | Memory-note stores |
| `suada-builtin-tools` | HTTP requests, web pages, files and web search as tools |
| `suada-skills` | Agent Skills: loading, the prompt catalog, the reading tools |
| `suada-eval` | Test suites for agents: graders, judge, reports |
| `suada-telemetry` | OpenTelemetry export and metrics |
| `suada-auditlog` | The audit trail, its sinks and its verification |

The minimum supported Rust version is 1.94.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/hung12ct/suada/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/hung12ct/suada/blob/main/LICENSE-MIT) at your option.
