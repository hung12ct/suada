# suada demo

A web page for watching an agent work: its answer as it is written, each tool call, the
questions it needs you to answer, and beside them its tasks, its memory and a trace of
where the time went.

```sh
cargo run -p suada-demo          # http://localhost:8888, or PORT
```

That runs a scripted model: no key, no network, made-up findings. The agent around it is
the real one.

## With a real model

| Variable | |
|---|---|
| `SUADA_DEMO_PROVIDER` | `anthropic`, `openai` or `gemini`; its key from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` |
| `SUADA_DEMO_MODEL` | a model other than the provider's default |
| `TAVILY_API_KEY` | adds `web_search`; without it the agent only reads URLs you give it |

## Where things are

| | |
|---|---|
| `src/agent.rs` | the agent: tools, a fact-checking sub-agent, memory, approvals |
| `src/prompts.rs` | questions waiting on a person, across sessions |
| `src/server.rs` | the routes, and a run as an SSE stream |
| `src/traces.rs` | a `tracing` layer that keeps the agent's spans |
| `src/model.rs` | the providers, and the scripted model |
| `web/` | the page, without a build step or a CDN |

Closing the tab or pressing Stop cancels the run and withdraws its question. Everything is
in memory and ends with the process.

A session answers one message at a time, and only the tab that asked can answer its
questions. A browser opens six connections to a server and each waiting answer holds one,
so keep fewer than six tabs waiting; a question gives up after five minutes.

It is a demo, not a service: it has no accounts and answers this machine only. Whoever has
a session's ID has the session.
