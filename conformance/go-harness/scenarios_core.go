package main

import (
	"time"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
)

// coreMessages records Message and Session shapes beyond the smoke fixture:
// URL images, empty text parts, parallel tool calls, inline results, and a
// session whose nil message slice encodes as JSON null.
func coreMessages() (any, error) {
	return map[string]any{
		"sessions": []history.Session{
			{
				Key: "core-1",
				Messages: []history.Message{
					{Role: "user", Content: "", Parts: []history.MediaPart{
						history.NewTextPart(""),
						history.NewImagePartURL("image/jpeg", "https://example.com/cat.jpg"),
						history.NewImagePartURL("image/png", "data:image/png;base64,iVBORw=="),
					}},
					{Role: "assistant", Content: "Checking both.", ToolCalls: []history.ToolCall{
						{ID: "a", Name: "search", Arguments: `{"q":"x"}`},
						{ID: "b", Name: "search", Arguments: `{}`},
					}},
					{Role: "tool", ToolCallID: "a", Content: "r1", CorrelationID: "c-a"},
					{Role: "tool", ToolCallID: "b", Content: "![img](u)", IsInlineResult: true, CorrelationID: "c-b"},
					{Role: "system", Content: "Older turns.", Compaction: &history.Compaction{Summarized: 0}},
				},
			},
			{Key: "empty"},
		},
	}, nil
}

// coreEvents records the wire envelope of every typed event payload, plus
// the provenance rewrite DecorateForwardedEvent applies when a sub-agent's
// events are forwarded upstream.
func coreEvents() (any, error) {
	score := 0.0
	usage := agent.TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15, CostUSD: 0.0125}
	events := []agent.StreamEvent{
		agent.Event(agent.ContentEvent{Text: "Hello"}),
		agent.Event(agent.ContentEvent{Text: ""}),
		agent.Event(agent.ThoughtEvent{Message: "Analyzing..."}),
		agent.Event(agent.ToolCallEvent{ID: "corr-1", Name: "search", ArgsJSON: `{"q":"x"}`}),
		agent.Event(agent.ToolCallEvent{ID: "corr-2", Name: "search", Reused: true}),
		agent.Event(agent.ToolProgressEvent{Name: "search", ToolCallID: "corr-1", Message: "50%"}),
		agent.Event(agent.ActionRequiredEvent{ID: "call_9", Tool: "delete", Args: `{"id":1}`}),
		agent.Event(agent.ActionRequiredEvent{Tool: "delete"}),
		agent.Event(agent.UsageEvent{Usage: usage}),
		agent.Event(agent.UsageEvent{Usage: agent.TokenUsage{}}),
		agent.Event(agent.ErrorEvent{Message: "agent: LLM generation failed: boom"}),
		agent.Event(agent.DoneEvent{}),
		agent.Event(agent.ReflectedEvent{Text: "Better.", Round: 1}),
		agent.Event(agent.ReflectedEvent{Text: "Best.", Round: 2, Score: &score}),
		agent.Event(agent.ToolCallReadyEvent{ID: "call_1", Name: "search", ArgsJSON: `{}`}),
		agent.Event(agent.TaskListEvent{Tasks: []agent.TaskListItem{
			{ID: "1", Title: "Plan", Status: "completed"},
			{ID: "2", Title: "Build", Status: "in_progress", Notes: "half"},
			{ID: "3", Title: "Ship", Status: "pending"},
		}}),
		agent.Event(agent.TaskListEvent{Tasks: nil}),
		agent.Event(agent.MaxItersReachedEvent{Limit: 10}),
		agent.Event(agent.SessionCreatedEvent{SessionKey: "s-1"}),
		agent.LimitExhaustedStreamEvent(agent.LimitKindMaxToolCallsPerSession, 20, 21),
		agent.Event(agent.LimitExhaustedEvent{Kind: agent.LimitKindProviderMaxTokens, Limit: 4096, Reason: agent.LimitReasonIncompleteToolUse}),
		agent.Event(agent.LimitExhaustedEvent{Kind: "custom_cap", Limit: 3}),
		agent.Event(agent.HITLDeniedEvent{Tool: "delete", Args: `{"id":1}`}),
		agent.Event(agent.HITLTimedOutEvent{Tool: "delete", Timeout: 2 * time.Minute}),
		agent.Event(agent.RegeneratedEvent{PreviousAssistantIndex: 7, TruncatedAt: 5}),
		agent.Event(agent.ContinuedEvent{ContinuedFromIndex: 4}),
		agent.Event(agent.MemoryLoadedEvent{Scope: "user:alice", NoteCount: 3, EstimatedTokens: 120}),
		agent.Event(agent.MemoryLoadedEvent{Scope: "", NoteCount: 0}),
		agent.Event(agent.MemoryConsolidatedEvent{Scope: "user:alice", Before: 9, After: 4}),
		agent.Event(agent.MemoryConsolidatedEvent{Scope: "user:alice", Before: 9, After: 9, Error: "timeout"}),
		agent.Event(agent.CompactedEvent{Index: 12, Summarized: 10, Omitted: 2, SummaryRunes: 800, Usage: usage}),
		agent.Event(agent.CompactedEvent{Summarized: 10, Error: "summarizer failed"}),
		agent.Event(agent.RunCostEvent{Model: "claude-opus-5-5", Usage: usage, USD: 0.042}),
		agent.Event(agent.RunCostEvent{Usage: usage, USD: 0}),
		agent.Event(agent.ContextTraceEvent{
			Policy: agent.ContextPolicyBudgetWarn, Iteration: 2,
			Changes: []agent.ContextRef{
				{Index: 3, Role: "tool", ToolCallID: "a", CorrelationID: "c-a", Reason: agent.ContextChangeArgsTruncated, EstTokensBefore: 900, EstTokensAfter: 100},
				{Index: 5, Role: "assistant", Reason: agent.ContextChangeSoftTrim, EstTokensBefore: 400, EstTokensAfter: 200},
				{Index: 6, Role: "tool", ToolCallID: "b", Reason: agent.ContextChangeOutlierDiscarded, EstTokensBefore: 9000, EstTokensAfter: 20},
			},
			EstTokensBefore: 12000, EstTokensAfter: 2500, WindowStart: 8, WindowDropped: 3, SummaryIndex: 2,
		}),
		agent.Event(agent.ContextTraceEvent{Policy: agent.ContextPolicyDefault, WindowStart: 4, WindowDropped: 2}),
		agent.Event(agent.ContextTraceEvent{Policy: agent.ContextPolicyBudgetEmergency, Changes: []agent.ContextRef{}}),
		agent.Event(agent.DegradedEvent{Units: []agent.ToolDegradation{
			{Tool: "generate_image", Reason: "index write failed", Artifacts: []string{"img-1"}, Unreliable: []string{"gallery"}},
			{Tool: "save", Reason: "partial"},
		}}),
	}
	forwarded := []map[string]any{
		forward(agent.Event(agent.ContentEvent{Text: "hi"}), "subagent:researcher", "parent-1"),
		forward(agent.DecorateForwardedEvent(agent.Event(agent.DoneEvent{}), "subagent:inner", "mid"), "subagent:outer", "top"),
	}
	return map[string]any{"events": events, "forwarded": forwarded}, nil
}

// forward records one DecorateForwardedEvent call: its input event, the tag
// and parent key it was given, and the event it produced.
func forward(ev agent.StreamEvent, source, parent string) map[string]any {
	return map[string]any{
		"input":  ev,
		"source": source,
		"parent": parent,
		"output": agent.DecorateForwardedEvent(ev, source, parent),
	}
}
