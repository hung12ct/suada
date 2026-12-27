<h1 align="center">suada 🧋</h1>

<p align="center">
  A Rust library for LLM agents that call tools, ask before they act, and show their work.
</p>

<p align="center">
  <a href="https://crates.io/crates/suada"><img src="https://img.shields.io/crates/v/suada.svg" alt="crates.io"></a>
  <a href="https://docs.rs/suada"><img src="https://img.shields.io/docsrs/suada" alt="docs.rs"></a>
  <a href="https://github.com/hung12ct/suada/actions/workflows/ci.yml"><img src="https://github.com/hung12ct/suada/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/crates/l/suada.svg" alt="MIT or Apache-2.0">
</p>

<p align="center">
  <a href="https://docs.rs/suada">Docs</a> ·
  <a href="https://github.com/hung12ct/suada/tree/main/examples">Examples</a> ·
  <a href="https://github.com/hung12ct/suada/tree/main/demo">Demo</a> ·
  <a href="https://github.com/hung12ct/suada/blob/main/CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/hung12ct/suada/main/assets/demo.gif" width="800" alt="The demo: an agent runs two searches at once, has a sub-agent check a claim, waits for approval to save a report, and shows a trace of each step.">
</p>

<p align="center"><i>
  Two searches at once, a sub-agent checking the claim, a person approving the save.
  The model is scripted and its figures made up; the agent is real.
</i></p>

Try it from a clone of this repository, with no API key:

```sh
cargo run -p suada-demo   # http://localhost:8888
```

## Highlights

- 🧰 **Tools from plain closures.** Argument schemas come from your types, and calls run in
  parallel.
- ✋ **People stay in charge.** Approvals, permission rules and plan mode. A run can stop to
  ask a question, and resume with the answer hours later, in another process.
- 🌊 **Every step is a typed event.** Drop the stream and the run stops.
- 🧠 **Long conversations fit.** Trimming, history windows, running summaries and prompt
  caching, with token or dollar budgets.
- 🤝 **Sub-agents and background tasks**, with their events in the same stream.
- 🔌 **Claude, OpenAI, Gemini**, and any endpoint that speaks Chat Completions, such as
  Ollama, vLLM or OpenRouter.
- 🔍 **Ready to operate.** OpenTelemetry traces, an audit trail you can sign, and test
  suites for agents.
- 📦 **Pay for what you use.** Providers, MCP, Agent Skills, web and file tools, and session
  stores (files, SQLite, Postgres, MySQL) are each behind a cargo feature.

## Quick start

```sh
cargo add suada --features anthropic
cargo add tokio --features macros,rt-multi-thread
cargo add serde --features derive
cargo add schemars
```

```rust,no_run
use std::sync::Arc;
use suada::prelude::*;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Weather {
    /// The city to look up.
    city: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tools = Registry::builder();
    tools.register(FnTool::new(
        "weather",
        "Current weather for a city",
        |args: Weather, _: ToolCx| async move {
            Ok::<_, ToolError>(ToolOutput::text(format!("{}: 21°C, clear", args.city)))
        },
    )?)?;

    let llm = Arc::new(Anthropic::builder().build()?); // reads ANTHROPIC_API_KEY
    let agent = Agent::builder(llm, Arc::new(InMemorySessions::new()))
        .tools(tools.build()?)
        .build();

    let answer = agent.answer("chat-1", Message::user("Weather in Hanoi?")).await?;
    println!("{answer}");
    Ok(())
}
```

`agent.run(…)` gives the same run as a stream of events. To have a person approve a tool,
add `.with_confirmation(true)` to it and an `approver` to the agent.

## Where to go next

| I want to… | Example |
|---|---|
| stream events, hook into a run, keep memory | [`tool_loop`](https://github.com/hung12ct/suada/blob/main/examples/tool_loop.rs), [`hooks_memory`](https://github.com/hung12ct/suada/blob/main/examples/hooks_memory.rs) |
| save and branch conversations | [`sessions`](https://github.com/hung12ct/suada/blob/main/examples/sessions.rs) |
| ask the user, and wait as long as it takes | [`ask_user`](https://github.com/hung12ct/suada/blob/main/examples/ask_user.rs) |
| hand work to other agents | [`subagents`](https://github.com/hung12ct/suada/blob/main/examples/subagents.rs) |
| use MCP servers, skills or the built-in tools | [`mcp`](https://github.com/hung12ct/suada/blob/main/examples/mcp.rs), [`skills`](https://github.com/hung12ct/suada/blob/main/examples/skills.rs), [`builtin_tools`](https://github.com/hung12ct/suada/blob/main/examples/builtin_tools.rs) |
| trace, audit or evaluate an agent | [`telemetry`](https://github.com/hung12ct/suada/blob/main/examples/telemetry.rs), [`auditlog`](https://github.com/hung12ct/suada/blob/main/examples/auditlog.rs), [`eval`](https://github.com/hung12ct/suada/blob/main/examples/eval.rs) |

Every example runs offline: `cargo run -p suada-examples --example tool_loop`. The
[crate docs](https://docs.rs/suada) list every feature.

## Status

`0.1`: the API may still change between minor versions. The
[changelog](https://github.com/hung12ct/suada/blob/main/CHANGELOG.md) lists the known
limitations. Needs Rust 1.94 or newer.

*Sữa đá* is Vietnamese iced milk coffee: a few simple things, better together. suada began
as a redesign of the Go library [gopheragent](https://github.com/hung12ct/gopheragent), and
reads its sessions.

## License

[MIT](https://github.com/hung12ct/suada/blob/main/LICENSE-MIT) or
[Apache 2.0](https://github.com/hung12ct/suada/blob/main/LICENSE-APACHE), at your option.
