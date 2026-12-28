# Changelog

Notable changes to the `suada` crates, which share one version. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a
minor version may break the API.

## [0.1.0] - 2026-12-28

The first release.

### Added

- **Agent loop** (`suada-agent`): model and tool turns until a final answer, as a
  stream of typed events that cancels the run when dropped. Retries, a loop detector,
  soft landing at the iteration cap, self-critique rounds, hooks and structured output.
- **Context and cost**: history windows, trimming, compaction into a running summary,
  dynamic context, prompt-cache breakpoints, cost events, and token or dollar budgets.
- **Human in the loop**: permission rules, approvals (waiting or deferred across
  processes), questions a person answers in the tool's place, plan mode, resume,
  continue, regenerate and fork.
- **Workers**: sub-agents called as tools, background tasks, and a task list.
- **Tools** (`suada-tools`): typed tools from closures, parallel waves, references
  between calls, middleware, a result cache, and selection by embeddings.
- **Built-in tools** (`suada-builtin-tools`): HTTP requests and web pages behind an
  egress policy, text files below one directory, and web search (Tavily, or a backend of
  your own).
- **Providers**: Anthropic Claude, OpenAI and compatible endpoints, and Google Gemini
  (Gemini API and Vertex AI), with embeddings and speech to text for the last two.
- **Sessions and memory** (`suada-history`, `suada-memory`): sessions in memory, files,
  MySQL, Postgres and SQLite; memory notes, kept in memory, with background
  consolidation; and behavior profiles.
- **MCP client** (`suada-mcp`), over stdio or streamable HTTP.
- **Agent Skills** (`suada-skills`) and **evaluation** (`suada-eval`).
- **Observability**: `tracing` spans with the OpenTelemetry GenAI attributes, OTLP export
  (`suada-telemetry`), and an audit trail, numbered and signed with your key
  (`suada-auditlog`).

### Compatibility

- Messages, sessions and events use gopheragent's JSON, and the file and MySQL session
  stores read and write the same sessions as that library. The reasoning state a provider
  wants back (`provider_state`) is suada's own and does not carry over.

### Known limitations

- Claude models from Opus 5.5 and Sonnet 5.5 on refuse a forced tool call
  (`ToolChoice::Required`, `ToolChoice::Tool`).
- Current Claude models accept their earlier thinking only behind an unchanged
  conversation, so whatever changes earlier context (dynamic context, new memory notes,
  trimmed messages, a history window or a compaction) leaves the thinking after it out of
  later requests.
- Memory notes have an in-memory store only: implement `NoteStore` to keep them across
  restarts. What a `BudgetTracker` has counted and which sessions are in plan mode are
  also kept in memory.
- The MySQL and Postgres stores build `sqlx` without TLS: enable one of its `tls-*`
  features in your own `sqlx` dependency to connect with it.
