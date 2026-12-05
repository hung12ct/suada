package main

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/tools"
)

// callRecord is one GenerateStream call: the events it streamed, the result
// it returned, and its error text.
type callRecord struct {
	Events     []json.RawMessage `json:"events"`
	Result     resultRecord      `json:"result"`
	Error      string            `json:"error,omitempty"`
	TurnsTaken int               `json:"turns_taken,omitempty"`
}

type resultRecord struct {
	Content   string           `json:"content"`
	ToolCalls []toolCallRecord `json:"tool_calls"`
	Usage     agent.TokenUsage `json:"usage"`
}

type toolCallRecord struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	Args string `json:"args"`
}

// generate drives one GenerateStream call and records it.
func generate(ctx context.Context, p agent.LLMProvider, msgs []history.Message, reg *tools.Registry) (callRecord, error) {
	ch := make(chan agent.StreamEvent, 256)
	res, err := p.GenerateStream(ctx, msgs, reg, ch)
	close(ch)
	rec := callRecord{Events: []json.RawMessage{}, Result: resultRecord{
		Content:   res.Content,
		ToolCalls: []toolCallRecord{},
		Usage:     res.Usage,
	}}
	for ev := range ch {
		raw, mErr := json.Marshal(ev)
		if mErr != nil {
			return rec, mErr
		}
		rec.Events = append(rec.Events, raw)
	}
	for _, tc := range res.ToolCalls {
		rec.Result.ToolCalls = append(rec.Result.ToolCalls, toolCallRecord{ID: tc.ID, Name: tc.Name, Args: tc.ArgsJSON})
	}
	if err != nil {
		rec.Error = err.Error()
	}
	return rec, nil
}

// llmFake records ScriptedProvider replaying a script past its end, in
// lenient and strict mode.
func llmFake() (any, error) {
	ctx := context.Background()
	msgs := []history.Message{{Role: "user", Content: "hi"}}
	lenient := &llmfake.ScriptedProvider{Turns: []llmfake.Turn{
		{Content: "hello", Usage: agent.TokenUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
		{ToolCalls: []agent.PendingToolCall{{ID: "c1", Name: "search", ArgsJSON: `{"q":"x"}`}}},
		{Content: "ignored", Err: errors.New("boom")},
	}}
	strict := &llmfake.ScriptedProvider{Strict: true, Turns: []llmfake.Turn{{Content: "only"}}}
	custom := &llmfake.ScriptedProvider{DefaultTurn: llmfake.Turn{Content: "fallback"}}

	record := func(p *llmfake.ScriptedProvider, n int) ([]callRecord, error) {
		out := make([]callRecord, 0, n)
		for range n {
			rec, err := generate(ctx, p, msgs, nil)
			if err != nil {
				return nil, err
			}
			rec.TurnsTaken = p.TurnsTaken()
			out = append(out, rec)
		}
		return out, nil
	}
	lenientCalls, err := record(lenient, 4)
	if err != nil {
		return nil, err
	}
	strictCalls, err := record(strict, 2)
	if err != nil {
		return nil, err
	}
	customCalls, err := record(custom, 1)
	if err != nil {
		return nil, err
	}
	return map[string]any{"lenient": lenientCalls, "strict": strictCalls, "custom_default": customCalls}, nil
}

// capsProvider is a scripted provider that declares capabilities.
type capsProvider struct {
	llmfake.ScriptedProvider
	caps agent.LLMCapabilities
}

func (p *capsProvider) Capabilities() agent.LLMCapabilities { return p.caps }

// silentProvider declares nothing: it does not implement CapabilityProvider.
type silentProvider struct{ inner llmfake.ScriptedProvider }

func (p *silentProvider) GenerateStream(ctx context.Context, m []history.Message, r *tools.Registry, ch chan<- agent.StreamEvent) (agent.LLMResult, error) {
	return p.inner.GenerateStream(ctx, m, r, ch)
}

func named(name string) *llmfake.ScriptedProvider {
	return &llmfake.ScriptedProvider{DefaultTurn: llmfake.Turn{Content: name}}
}

type routeCase struct {
	Messages []history.Message `json:"messages"`
	Want     string            `json:"want"`
}

type capsRecord struct {
	ImageInput       bool `json:"image_input"`
	StructuredOutput bool `json:"structured_output"`
}

type capsCase struct {
	Members []string   `json:"members"`
	Want    capsRecord `json:"want"`
}

// llmRouter records which route answers each conversation, and the
// capability intersection for several member sets.
func llmRouter() (any, error) {
	router := llm.NewRouterProvider(named("fallback")).
		AddRoute(llm.IfSystemPromptContains("Summarizer"), named("summarizer")).
		AddRoute(llm.IfLastMessageContains("TLDR", "shorten"), named("fast")).
		AddRoute(llm.IfMessageCountUnder(2), named("single")).
		AddRoute(llm.IfTokensUnder(8), named("tiny"))
	long := "please write a detailed essay about the history of coffee in Vietnam"
	cases := []routeCase{
		{Messages: []history.Message{{Role: "system", Content: "You are a SUMMARIZER."}, {Role: "user", Content: long}}},
		{Messages: []history.Message{{Role: "user", Content: "tl;dr"}, {Role: "assistant", Content: "x"}, {Role: "user", Content: "Give me the tldr of " + long}}},
		{Messages: []history.Message{{Role: "user", Content: "Shorten this: " + long}, {Role: "assistant", Content: long}}},
		{Messages: []history.Message{{Role: "user", Content: "tldr " + long}, {Role: "assistant", Content: long}, {Role: "user", Content: long}}},
		{Messages: []history.Message{{Role: "user", Content: long}}},
		{Messages: []history.Message{{Role: "user", Content: "hi there"}, {Role: "assistant", Content: "hello"}}},
		{Messages: []history.Message{{Role: "user", Content: "abc"}, {Role: "assistant", ToolCalls: []history.ToolCall{{ID: "1", Name: "t", Arguments: `{"query":"a long argument string here"}`}}}}},
		{Messages: []history.Message{{Role: "user", Content: long}, {Role: "assistant", Content: long}}},
		{Messages: []history.Message{}},
	}
	ctx := context.Background()
	for i := range cases {
		rec, err := generate(ctx, router, cases[i].Messages, nil)
		if err != nil {
			return nil, err
		}
		cases[i].Want = rec.Result.Content
	}

	full := agent.LLMCapabilities{ImageInput: true, StructuredOutput: true}
	members := map[string]agent.LLMProvider{
		"full":       &capsProvider{caps: full},
		"image_only": &capsProvider{caps: agent.LLMCapabilities{ImageInput: true}},
		"schema":     &capsProvider{caps: agent.LLMCapabilities{StructuredOutput: true}},
		"scripted":   &llmfake.ScriptedProvider{},
		"silent":     &silentProvider{},
	}
	capsCases := []capsCase{
		{Members: []string{"full"}},
		{Members: []string{"full", "full"}},
		{Members: []string{"full", "image_only"}},
		{Members: []string{"image_only", "schema"}},
		{Members: []string{"full", "silent"}},
		{Members: []string{"silent"}},
		{Members: []string{"full", "scripted"}},
	}
	for i := range capsCases {
		c := &capsCases[i]
		r := llm.NewRouterProvider(members[c.Members[0]])
		for _, m := range c.Members[1:] {
			r.AddRoute(llm.Always(), members[m])
		}
		caps := r.Capabilities()
		c.Want = capsRecord{ImageInput: caps.ImageInput, StructuredOutput: caps.StructuredOutput}
	}
	return map[string]any{"routes": cases, "capabilities": capsCases}, nil
}
