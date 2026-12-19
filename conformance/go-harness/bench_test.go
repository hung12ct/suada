package main

import (
	"context"
	"testing"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/tools"
)

// BenchmarkToolRoundTrip measures one loop iteration in Go: a tool call,
// its result, then the answer, against a scripted provider and an
// in-memory store, so only the loop is measured. It mirrors
// crates/suada-agent/benches/run.rs `tool_round_trip`; run with
// `go test -bench ToolRoundTrip -benchmem -run '^$'`.
func BenchmarkToolRoundTrip(b *testing.B) {
	reg := tools.NewRegistry()
	if err := reg.Register(stubTool{spec: toolSpec{Name: "lookup", Result: "42"}, st: newCaseState()}); err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		b.StopTimer()
		llm := &llmfake.ScriptedProvider{Strict: true, Turns: []llmfake.Turn{
			{ToolCalls: []agent.PendingToolCall{{ID: "c1", Name: "lookup", ArgsJSON: `{"q":"x"}`}}},
			{Content: "It is 42."},
		}}
		loop := agent.NewAgentLoop(history.NewInMemSessionManager(), reg, llm)
		b.StartTimer()
		for range loop.Run(ctx, "s", history.Message{Role: "user", Content: "what is x?"}) {
		}
	}
}
