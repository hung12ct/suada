package main

import (
	"cmp"
	"context"
	"os"
	"slices"
	"strings"

	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/history/historyfake"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/telemetry/otelllm"
	"github.com/hung12ct/gopheragent/pkg/telemetry/oteltools"
	"github.com/hung12ct/gopheragent/pkg/telemetry/semconv"
	"github.com/hung12ct/gopheragent/pkg/tools"
)

// spanCase is one run of an instrumented loop and the GenAI spans it left.
type spanCase struct {
	Name    string            `json:"name"`
	Capture bool              `json:"capture"`
	Seed    []history.Message `json:"seed"`
	Script  []turnSpec        `json:"script"`
	Tools   []toolSpec        `json:"tools"`
	Input   string            `json:"input"`
	Spans   []spanRecord      `json:"spans"`
}

// spanRecord is what a trace backend shows of a span: its name, kind,
// whether it failed, the name of its nearest GenAI ancestor and its gen_ai.*
// attributes. Correlation IDs are random per run, so they are left out.
type spanRecord struct {
	Name   string         `json:"name"`
	Kind   string         `json:"kind"`
	Failed bool           `json:"failed"`
	Parent string         `json:"parent"`
	Attrs  map[string]any `json:"attrs"`
}

// telemetrySpans records Phase 10: the model-call and tool-call spans of
// the otelllm and oteltools decorators under the loop's run span, in the
// current GenAI schema, with content capture off and on.
func telemetrySpans() (any, error) {
	if err := os.Setenv(semconv.EnvStabilityOptIn, "gen_ai_latest_experimental"); err != nil {
		return nil, err
	}
	defer func() { _ = os.Unsetenv(semconv.EnvStabilityOptIn) }()

	lookup := []toolSpec{{Name: "lookup", Result: "sunny"}}
	round := []turnSpec{
		{Content: "Let me look.", ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(100, 7)},
		{Content: "Sunny.", Usage: usage(120, 5)},
	}
	cases := []spanCase{
		{Name: "tool_round", Seed: systemSeed, Script: round, Tools: lookup, Input: "weather?"},
		{Name: "tool_round_with_content", Capture: true, Seed: systemSeed, Script: round, Tools: lookup, Input: "weather?"},
		{
			Name: "tool_error", Capture: true, Seed: systemSeed, Input: "go",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "broken", `{}`)}, Usage: usage(10, 2)},
				{Content: "Sorry.", Usage: usage(20, 3)},
			},
			Tools: []toolSpec{{Name: "broken", Error: "boom"}},
		},
		{Name: "llm_error", Seed: systemSeed, Script: []turnSpec{{Error: "bad key"}}, Input: "hi"},
	}
	for i := range cases {
		if err := runSpanCase(&cases[i]); err != nil {
			return nil, err
		}
	}
	return cases, nil
}

func runSpanCase(c *spanCase) error {
	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	tracer := tp.Tracer("harness")

	st := newCaseState()
	scripted := &llmfake.ScriptedProvider{}
	for _, t := range c.Script {
		scripted.Turns = append(scripted.Turns, t.toTurn(st))
	}
	reg := tools.NewRegistry()
	for _, spec := range c.Tools {
		if err := reg.Register(stubTool{spec: spec, st: st}); err != nil {
			return err
		}
	}
	// Use wraps the tools registered so far.
	reg.Use(oteltools.Instrument(oteltools.WithTracer(tracer), oteltools.WithContentCapture(c.Capture)))
	sessions := historyfake.NewSessionManager()
	sessions.Seed(agentSessionKey, c.Seed)
	llm := otelllm.NewProvider(scripted,
		otelllm.WithTracer(tracer), otelllm.WithContentCapture(c.Capture),
		otelllm.WithSystem("anthropic"), otelllm.WithModel("claude-test"))
	loop := agent.New(sessions, reg, llm, agent.WithTracer(tracer), agent.WithAgentName("helper"))
	loop.DisableToolChainingHint = true
	loop.AutoCacheSystem = false
	for range loop.RunText(context.Background(), agentSessionKey, c.Input) {
	}
	if err := loop.Shutdown(context.Background()); err != nil {
		return err
	}
	c.Spans = genAISpans(exporter.GetSpans())
	return nil
}

// genAISpans keeps the spans that name a GenAI operation, in start order.
func genAISpans(all tracetest.SpanStubs) []spanRecord {
	byID := map[string]tracetest.SpanStub{}
	for _, s := range all {
		byID[s.SpanContext.SpanID().String()] = s
	}
	genAI := func(name string) bool {
		op, _, _ := strings.Cut(name, " ")
		return op == "chat" || op == "execute_tool" || op == "invoke_agent"
	}
	slices.SortStableFunc(all, func(a, b tracetest.SpanStub) int {
		return cmp.Compare(a.StartTime.UnixNano(), b.StartTime.UnixNano())
	})
	var out []spanRecord
	for _, s := range all {
		if !genAI(s.Name) {
			continue
		}
		rec := spanRecord{Name: s.Name, Kind: s.SpanKind.String(), Failed: s.Status.Code == codes.Error, Attrs: map[string]any{}}
		for p, ok := byID[s.Parent.SpanID().String()]; ok; p, ok = byID[p.Parent.SpanID().String()] {
			if genAI(p.Name) {
				rec.Parent = p.Name
				break
			}
		}
		for _, kv := range s.Attributes {
			if key := string(kv.Key); strings.HasPrefix(key, "gen_ai.") && kv.Key != semconv.GenAIToolCallID {
				rec.Attrs[key] = kv.Value.AsInterface()
			}
		}
		out = append(out, rec)
	}
	return out
}
