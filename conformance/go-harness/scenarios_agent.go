package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/history/historyfake"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/tools"
)

// agentCase describes one agent-loop scenario as data, so the Rust runner
// builds the same setup from the fixture instead of restating it.
type agentCase struct {
	Name      string            `json:"name"`
	MaxIters  int               `json:"max_iters"`
	Seed      []history.Message `json:"seed"`
	Script    []turnSpec        `json:"script"`
	Tools     []toolSpec        `json:"tools"`
	SaveError string            `json:"save_error,omitempty"`
	Inputs    []string          `json:"inputs"`
	Runs      []agentRun        `json:"runs"`
}

// turnSpec is one scripted model reply.
type turnSpec struct {
	Content   string            `json:"content,omitempty"`
	ToolCalls []toolCallRecord  `json:"tool_calls,omitempty"`
	Usage     *agent.TokenUsage `json:"usage,omitempty"`
	Error     string            `json:"error,omitempty"`
}

// toolSpec is one stub tool: a fixed result or a fixed error.
type toolSpec struct {
	Name                 string `json:"name"`
	Result               string `json:"result,omitempty"`
	Error                string `json:"error,omitempty"`
	Inline               bool   `json:"inline,omitempty"`
	RequiresConfirmation bool   `json:"requires_confirmation,omitempty"`
}

// agentRun is what one Run produced: its events (correlation IDs
// normalized), every message list the model was sent, and the stored
// history afterwards.
type agentRun struct {
	Events   []json.RawMessage   `json:"events"`
	Requests [][]history.Message `json:"requests"`
	History  []history.Message   `json:"history"`
}

func (t turnSpec) toTurn() llmfake.Turn {
	turn := llmfake.Turn{Content: t.Content}
	for _, c := range t.ToolCalls {
		turn.ToolCalls = append(turn.ToolCalls, agent.PendingToolCall{ID: c.ID, Name: c.Name, ArgsJSON: c.Args})
	}
	if t.Usage != nil {
		turn.Usage = *t.Usage
	}
	if t.Error != "" {
		turn.Err = errors.New(t.Error)
	}
	return turn
}

// stubTool answers every call with its spec's result or error.
type stubTool struct{ spec toolSpec }

func (t stubTool) Descriptor() tools.ToolDescriptor {
	return tools.ToolDescriptor{
		Name:                 t.spec.Name,
		Description:          "stub tool",
		Parameters:           tools.ToolSchema{Type: "object"},
		RequiresConfirmation: t.spec.RequiresConfirmation,
		Inline:               t.spec.Inline,
		Display:              tools.DefaultDisplay(t.spec.Name, "stub tool"),
	}
}

func (t stubTool) Execute(context.Context, string) (tools.Result, error) {
	if t.spec.Error != "" {
		return tools.Result{}, errors.New(t.spec.Error)
	}
	return tools.Text(t.spec.Result), nil
}

// recordingProvider keeps a copy of every message list it is sent.
type recordingProvider struct {
	inner *llmfake.ScriptedProvider
	mu    sync.Mutex
	sent  [][]history.Message
}

func (p *recordingProvider) GenerateStream(ctx context.Context, msgs []history.Message, reg *tools.Registry, ch chan<- agent.StreamEvent) (agent.LLMResult, error) {
	p.mu.Lock()
	p.sent = append(p.sent, append([]history.Message(nil), msgs...))
	p.mu.Unlock()
	return p.inner.GenerateStream(ctx, msgs, reg, ch)
}

func (p *recordingProvider) take() [][]history.Message {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := p.sent
	p.sent = nil
	if out == nil {
		out = [][]history.Message{}
	}
	return out
}

const agentSessionKey = "s-1"

// runAgentCase plays every input of c against a fresh loop and records it.
// Only the 4a surface is switched on: tool-chaining hints and the automatic
// system cache breakpoint are off, everything else is at its default.
func runAgentCase(c agentCase) (agentCase, error) {
	scripted := &llmfake.ScriptedProvider{}
	for _, t := range c.Script {
		scripted.Turns = append(scripted.Turns, t.toTurn())
	}
	llm := &recordingProvider{inner: scripted}

	reg := tools.NewRegistry()
	for _, spec := range c.Tools {
		if err := reg.Register(stubTool{spec}); err != nil {
			return c, err
		}
	}

	sessions := historyfake.NewSessionManager()
	if c.Seed != nil {
		sessions.Seed(agentSessionKey, c.Seed)
	}
	if c.SaveError != "" {
		sessions.SaveErr = errors.New(c.SaveError)
	}

	loop := agent.NewAgentLoop(sessions, reg, llm)
	loop.MaxIters = c.MaxIters
	loop.AutoCacheSystem = false
	loop.DisableToolChainingHint = true

	ids := map[string]string{}
	for _, input := range c.Inputs {
		run := agentRun{Events: []json.RawMessage{}}
		for ev := range loop.RunText(context.Background(), agentSessionKey, input) {
			normalizeCorrelation(&ev, ids)
			raw, err := json.Marshal(ev)
			if err != nil {
				return c, err
			}
			run.Events = append(run.Events, raw)
		}
		run.Requests = llm.take()
		for _, req := range run.Requests {
			normalizeHistory(req, ids)
		}
		msgs, err := sessions.History(context.Background(), agentSessionKey)
		if err != nil {
			return c, err
		}
		normalizeHistory(msgs, ids)
		run.History = msgs
		c.Runs = append(c.Runs, run)
	}
	return c, nil
}

// normalizeHistory rewrites stored correlation IDs the way
// normalizeCorrelation rewrote them in the events.
func normalizeHistory(msgs []history.Message, ids map[string]string) {
	for i := range msgs {
		if id := msgs[i].CorrelationID; id != "" {
			msgs[i].CorrelationID = ids[id]
		}
	}
}

// normalizeCorrelation replaces the random per-dispatch IDs with corr-1,
// corr-2, … in order of first appearance.
func normalizeCorrelation(ev *agent.StreamEvent, ids map[string]string) {
	stable := func(id string) string {
		if s, ok := ids[id]; ok {
			return s
		}
		s := fmt.Sprintf("corr-%d", len(ids)+1)
		ids[id] = s
		return s
	}
	switch p := ev.Payload.(type) {
	case agent.ToolCallEvent:
		p.ID = stable(p.ID)
		ev.Payload = p
	case agent.ToolProgressEvent:
		p.ToolCallID = stable(p.ToolCallID)
		ev.Payload = p
	}
}

func usage(prompt, completion int) *agent.TokenUsage {
	return &agent.TokenUsage{PromptTokens: prompt, CompletionTokens: completion, TotalTokens: prompt + completion}
}

func call(id, name, args string) toolCallRecord {
	return toolCallRecord{ID: id, Name: name, Args: args}
}

var systemSeed = []history.Message{{Role: "system", Content: "You are terse."}}

// agentLoop records the Phase 4a skeleton: plain answers, tool round
// trips, multi-turn sessions, the iteration cap, failures, and repair of an
// interrupted tool turn.
func agentLoop() (any, error) {
	cases := []agentCase{
		{
			Name: "final_answer", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Content: "Hello!", Usage: usage(12, 3)}},
			Inputs: []string{"hi"},
		},
		{
			Name: "fresh_session_without_system", MaxIters: 15,
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hello"},
		},
		{
			Name: "tool_round_trip", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{Content: "Looking it up.", ToolCalls: []toolCallRecord{call("call_1", "lookup", `{"q":"x"}`)}, Usage: usage(20, 5)},
				{Content: "It is 42.", Usage: usage(30, 4)},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "42"}},
			Inputs: []string{"what is x?"},
		},
		{
			Name: "sequential_calls_in_one_turn", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "lookup", `{"q":"a"}`)}},
				{ToolCalls: []toolCallRecord{call("call_2", "lookup", `{"q":"b"}`)}},
				{Content: "a and b"},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "found"}},
			Inputs: []string{"look up a then b"},
		},
		{
			Name: "multi_turn_session", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Content: "first"}, {Content: "second"}},
			Inputs: []string{"one", "two"},
		},
		{
			Name: "tool_error_hint", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "write", `{"path":"/x"}`)}},
				{Content: "The disk is full."},
			},
			Tools:  []toolSpec{{Name: "write", Error: "disk full"}},
			Inputs: []string{"save it"},
		},
		{
			Name: "unknown_tool", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "missing", `{}`)}},
				{Content: "That tool does not exist."},
			},
			Inputs: []string{"use it"},
		},
		{
			Name: "inline_tool", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "draw", `{"prompt":"cat"}`)}},
				{Content: "Here it is."},
			},
			Tools:  []toolSpec{{Name: "draw", Result: "![cat](https://img/cat.png)", Inline: true}},
			Inputs: []string{"draw a cat"},
		},
		{
			Name: "confirmation_without_handler", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "delete_all", `{}`)}},
				{Content: "I could not run it."},
			},
			Tools:  []toolSpec{{Name: "delete_all", Result: "deleted", RequiresConfirmation: true}},
			Inputs: []string{"wipe everything"},
		},
		{
			Name: "max_iters", MaxIters: 3, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "lookup", `{"q":"1"}`)}},
				{ToolCalls: []toolCallRecord{call("call_2", "lookup", `{"q":"2"}`)}},
				{ToolCalls: []toolCallRecord{call("call_3", "lookup", `{"q":"3"}`)}},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "nothing yet"}},
			Inputs: []string{"keep going"},
		},
		{
			Name: "llm_failure", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Error: "boom"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "save_failure", MaxIters: 15, Seed: systemSeed, SaveError: "disk unavailable",
			Inputs: []string{"hi"},
		},
		{
			Name: "interrupted_tool_turn", MaxIters: 15,
			Seed: []history.Message{
				{Role: "system", Content: "You are terse."},
				{Role: "user", Content: "look up a and b"},
				{Role: "assistant", ToolCalls: []history.ToolCall{
					{ID: "call_a", Name: "lookup", Arguments: `{"q":"a"}`},
					{ID: "call_b", Name: "lookup", Arguments: `{"q":"b"}`},
				}},
				{Role: "tool", ToolCallID: "call_a", Content: "found a"},
			},
			Script: []turnSpec{{Content: "b was interrupted."}},
			Inputs: []string{"what happened?"},
		},
	}
	out := make([]agentCase, 0, len(cases))
	for _, c := range cases {
		rec, err := runAgentCase(c)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", c.Name, err)
		}
		out = append(out, rec)
	}
	return out, nil
}
