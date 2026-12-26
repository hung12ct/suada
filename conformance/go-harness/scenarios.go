package main

import (
	"github.com/hung12ct/gopheragent/pkg/history"
)

// scenarios lists every recorded scenario. Add new ones here; keep names
// unique within a directory.
func scenarios() []scenario {
	return []scenario{
		{Dir: "smoke", Name: "history_roundtrip", Kind: "history.session", Run: historyRoundtrip},
		{Dir: "history", Name: "fork", Kind: "history.fork", Run: historyFork},
		{Dir: "history", Name: "catalog", Kind: "history.catalog", Run: historyCatalog},
		{Dir: "history", Name: "file_formats", Kind: "history.file_formats", Run: historyFileFormats},
		{Dir: "history", Name: "prompt_version", Kind: "history.prompt_version", Run: historyPromptVersion},
		{Dir: "history", Name: "profile", Kind: "history.profile", Run: historyProfile},
		{Dir: "history", Name: "mysql", Kind: "history.mysql", Run: historyMySQL},
		{Dir: "core", Name: "messages", Kind: "core.messages", Run: coreMessages},
		{Dir: "core", Name: "events", Kind: "core.events", Run: coreEvents},
		{Dir: "tools", Name: "schema_for", Kind: "tools.schema_for", Run: toolsSchemaFor},
		{Dir: "tools", Name: "selector", Kind: "tools.selector", Run: toolsSelector},
		{Dir: "tools", Name: "schema_validation", Kind: "tools.schema_validation", Run: toolsSchemaValidation},
		{Dir: "tools", Name: "registry", Kind: "tools.registry", Run: toolsRegistry},
		{Dir: "llm", Name: "fake", Kind: "llm.fake", Run: llmFake},
		{Dir: "llm", Name: "router", Kind: "llm.router", Run: llmRouter},
		{Dir: "anthropic", Name: "provider", Kind: "anthropic.provider", Run: anthropicProvider},
		{Dir: "openai", Name: "provider", Kind: "openai.provider", Run: openaiProvider},
		{Dir: "gemini", Name: "provider", Kind: "gemini.provider", Run: geminiProvider},
		{Dir: "agent", Name: "loop", Kind: "agent.loop", Run: agentLoop},
		{Dir: "agent", Name: "tools", Kind: "agent.tools", Run: agentTools},
		{Dir: "agent", Name: "resilience", Kind: "agent.resilience", Run: agentResilience},
		{Dir: "agent", Name: "anti_loop", Kind: "agent.anti_loop", Run: agentAntiLoop},
		{Dir: "agent", Name: "reflect", Kind: "agent.reflect", Run: agentReflect},
		{Dir: "agent", Name: "context", Kind: "agent.context", Run: agentContext},
		{Dir: "agent", Name: "budget", Kind: "agent.budget", Run: agentBudget},
		{Dir: "agent", Name: "hitl", Kind: "agent.hitl", Run: agentHITL},
		{Dir: "agent", Name: "hooks", Kind: "agent.hooks", Run: agentHooks},
		{Dir: "agent", Name: "consolidator", Kind: "agent.consolidator", Run: agentConsolidator},
		{Dir: "agent", Name: "subagents", Kind: "agent.subagents", Run: agentSubagents},
		{Dir: "agent", Name: "async_tasks", Kind: "agent.async_tasks", Run: agentAsyncTasks},
		{Dir: "tools", Name: "builtin", Kind: "tools.builtin", Run: toolsBuiltin},
		{Dir: "tools", Name: "task_list", Kind: "tools.task_list", Run: toolsTaskList},
		{Dir: "agent", Name: "generate_json", Kind: "agent.generate_json", Run: agentGenerateJSON},
		{Dir: "mcp", Name: "adapter", Kind: "mcp.adapter", Run: mcpAdapter},
		{Dir: "telemetry", Name: "spans", Kind: "telemetry.spans", Run: telemetrySpans},
		{Dir: "auditlog", Name: "events", Kind: "auditlog.events", Run: auditEvents},
		{Dir: "skills", Name: "load", Kind: "skills.load", Run: skillsLoad},
		{Dir: "eval", Name: "grade", Kind: "eval.grade", Run: evalGrade},
		{Dir: "eval", Name: "capture", Kind: "eval.capture", Run: evalCapture},
	}
}

// historyRoundtrip records a session covering the Message fields the Rust
// model must read and write byte-compatibly: text, multimodal parts, an
// assistant tool call with provider metadata, a failed tool result, and a
// compaction record.
func historyRoundtrip() (any, error) {
	return history.Session{
		Key: "smoke-1",
		Messages: []history.Message{
			{Role: "system", Content: "You are terse.", CacheHint: true},
			{Role: "user", Content: "What is in this picture?", Parts: []history.MediaPart{
				history.NewTextPart("What is in this picture?"),
				history.NewImagePartBytes("image/png", []byte{0x89, 'P', 'N', 'G'}),
			}},
			{Role: "assistant", ToolCalls: []history.ToolCall{{
				ID: "call_1", Name: "lookup", Arguments: `{"q":"cat"}`,
				ProviderMeta: []byte("sig"),
			}}},
			{Role: "tool", ToolCallID: "call_1", Content: "timeout", IsError: true, CorrelationID: "corr-1"},
			{Role: "system", Content: "Summary of earlier turns.", Compaction: &history.Compaction{Summarized: 3}},
			{Role: "assistant", Content: "A cat."},
		},
		AsyncTasks: map[string]history.AsyncTask{
			"t1": {TaskID: "t1", AgentName: "worker", Status: "success", Result: "ok"},
		},
	}, nil
}
