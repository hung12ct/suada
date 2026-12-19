package main

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"sync"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/memory"
	"github.com/hung12ct/gopheragent/pkg/tools"
)

// hookSpec installs the Phase 4h hooks. RejectRun makes the BeforeHook fail
// with that text; Record records what each hook saw; ToolResult picks an
// OnToolResult behavior: "rewrite" (a success gains a suffix), "veto" (a
// success becomes an error), "recover" (an error becomes a result) or
// "replace" (an error is replaced by another).
type hookSpec struct {
	RejectRun  string `json:"reject_run,omitempty"`
	Record     bool   `json:"record,omitempty"`
	ToolResult string `json:"tool_result,omitempty"`
}

// noteSpec is a memory note, without timestamps.
type noteSpec struct {
	Key     string   `json:"key"`
	Content string   `json:"content"`
	Tags    []string `json:"tags,omitempty"`
}

// memorySpec installs WithMemory. Notes are seeded in SeedScope with one
// ReplaceAll; the in-memory store then lists them by key, descending (one
// timestamp for all), so cases list seeds in that order. Scope, when set,
// installs a scope resolver returning it ("-" returns "", fail-closed).
type memorySpec struct {
	Notes        []noteSpec        `json:"notes,omitempty"`
	SeedScope    string            `json:"seed_scope"`
	Scope        string            `json:"scope,omitempty"`
	TokenBudget  int               `json:"token_budget,omitempty"`
	MaxNotes     int               `json:"max_notes,omitempty"`
	Consolidator *consolidatorSpec `json:"consolidator,omitempty"`
}

// consolidatorSpec is a Consolidator on its own scripted provider, firing
// after every run (FirePolicy NTurns 1, no interval).
type consolidatorSpec struct {
	Script      []turnSpec `json:"script"`
	MaxNotes    int        `json:"max_notes,omitempty"`
	MinMessages int        `json:"min_messages,omitempty"`
	Prompt      string     `json:"prompt,omitempty"`
}

// selectorSpec installs a ToolSelector over the case's tools, embedded with
// letterEmbedder. Fail makes every query embedding fail.
type selectorSpec struct {
	TopK   int      `json:"top_k"`
	Pinned []string `json:"pinned,omitempty"`
	Fail   bool     `json:"fail,omitempty"`
}

// structuredRecord is the StructuredOutput a request carried.
type structuredRecord struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Strict      bool            `json:"strict"`
	Schema      json.RawMessage `json:"schema"`
}

// toolResultRecord is what OnToolResult saw.
type toolResultRecord struct {
	Tool   string `json:"tool"`
	Args   string `json:"args"`
	Result string `json:"result,omitempty"`
	Error  string `json:"error,omitempty"`
}

// hookRecorder keeps what the hooks saw during one action.
type hookRecorder struct {
	mu           sync.Mutex
	runs         []string
	llmCalls     int
	events       []string
	toolResults  []toolResultRecord
	consolidated []json.RawMessage
}

func (r *hookRecorder) take(run *agentRun) {
	r.mu.Lock()
	defer r.mu.Unlock()
	run.HookRuns, r.runs = r.runs, nil
	run.HookLLMCalls, r.llmCalls = r.llmCalls, 0
	run.HookEvents, r.events = r.events, nil
	run.HookToolResults, r.toolResults = r.toolResults, nil
	run.Consolidated, r.consolidated = r.consolidated, nil
}

// failAfterEmbedder embeds like letterEmbedder for the selector's own tool
// embeddings, then fails every query.
type failAfterEmbedder struct {
	mu    sync.Mutex
	calls int
}

func (e *failAfterEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	e.mu.Lock()
	e.calls++
	first := e.calls == 1
	e.mu.Unlock()
	if !first {
		return nil, errors.New("embedder offline")
	}
	return letterEmbedder{}.Embed(ctx, texts)
}

// installHooks applies the case's hook knobs and returns their recorder.
func installHooks(loop *agent.AgentLoop, c agentCase) *hookRecorder {
	rec := &hookRecorder{}
	h := c.Hooks
	if h == nil {
		h = &hookSpec{}
	}
	if h.RejectRun != "" || h.Record {
		loop.BeforeHooks = append(loop.BeforeHooks, func(_ context.Context, _ string, input string) error {
			rec.mu.Lock()
			rec.runs = append(rec.runs, input)
			rec.mu.Unlock()
			if h.RejectRun != "" {
				return errors.New(h.RejectRun)
			}
			return nil
		})
	}
	if h.Record {
		loop.BeforeLLMHooks = append(loop.BeforeLLMHooks, func(context.Context, string, int) error {
			rec.mu.Lock()
			rec.llmCalls++
			rec.mu.Unlock()
			return nil
		})
	}
	// Consolidation events always reach the handler; other events only
	// when recording.
	loop.OnEvent(func(_ context.Context, _ string, ev agent.StreamEvent) {
		rec.mu.Lock()
		defer rec.mu.Unlock()
		if ev.Type == "memory_consolidated" {
			raw, err := json.Marshal(ev)
			if err == nil {
				rec.consolidated = append(rec.consolidated, raw)
			}
			return
		}
		if h.Record {
			rec.events = append(rec.events, string(ev.Type))
		}
	})
	if h.ToolResult != "" {
		mode := h.ToolResult
		loop.OnToolResult = func(_ context.Context, _, name, args, result string, _ any, execErr error) (string, error) {
			r := toolResultRecord{Tool: name, Args: args, Result: result}
			if execErr != nil {
				r.Error = execErr.Error()
			}
			rec.mu.Lock()
			rec.toolResults = append(rec.toolResults, r)
			rec.mu.Unlock()
			switch {
			case mode == "rewrite" && execErr == nil:
				return result + " [rewritten]", nil
			case mode == "veto" && execErr == nil:
				return "", errors.New("vetoed by hook")
			case mode == "recover" && execErr != nil:
				return "recovered: " + execErr.Error(), nil
			case mode == "replace" && execErr != nil:
				return "", errors.New("replaced: " + execErr.Error())
			}
			return result, execErr
		}
	}
	return rec
}

// installMemory applies the case's memory knobs: the store (seeded), the
// scope resolver and the consolidator, whose provider it returns.
func installMemory(loop *agent.AgentLoop, c agentCase, st *caseState) (memory.Store, *recordingProvider, error) {
	m := c.Memory
	if m == nil {
		return nil, nil, nil
	}
	store := memory.NewInMemStore()
	if len(m.Notes) > 0 {
		if err := store.ReplaceAll(context.Background(), m.SeedScope, toNotes(m.Notes)); err != nil {
			return nil, nil, err
		}
	}
	loop.Memory = store
	loop.MemoryCfg = agent.MemoryConfig{TokenBudget: m.TokenBudget, MaxNotes: m.MaxNotes}
	if m.Scope != "" {
		scope := m.Scope
		if scope == "-" {
			scope = ""
		}
		loop.MemoryScopeFn = func(context.Context, string) string { return scope }
	}
	var summarizer *recordingProvider
	if cs := m.Consolidator; cs != nil {
		scripted := &llmfake.ScriptedProvider{}
		for _, t := range cs.Script {
			scripted.Turns = append(scripted.Turns, t.toTurn(st))
		}
		summarizer = &recordingProvider{inner: scripted}
		loop.MemoryConsolidator = &agent.Consolidator{
			Store: store, LLM: summarizer, Prompt: cs.Prompt,
			MaxNotes: cs.MaxNotes, MinTranscriptMessages: cs.MinMessages,
			FirePolicy: agent.FirePolicy{NTurns: 1},
		}
	}
	return store, summarizer, nil
}

// installSelector applies the case's selector over reg.
func installSelector(loop *agent.AgentLoop, c agentCase, reg *tools.Registry) error {
	s := c.Selector
	if s == nil {
		return nil
	}
	var embedder tools.Embedder = letterEmbedder{}
	if s.Fail {
		embedder = &failAfterEmbedder{}
	}
	sel, err := tools.NewSelector(context.Background(), reg, embedder, s.TopK, tools.WithPinned(s.Pinned...))
	if err != nil {
		return err
	}
	loop.ToolSelector = sel
	return nil
}

func toNotes(specs []noteSpec) []memory.Note {
	out := make([]memory.Note, 0, len(specs))
	for _, n := range specs {
		out = append(out, memory.Note{Key: n.Key, Content: n.Content, Tags: n.Tags})
	}
	return out
}

// storedNotes lists scope's notes, sorted by key: Go orders a ReplaceAll's
// notes by key, Rust by the model's order, so only the set is compared.
func storedNotes(store memory.Store, scope string) ([]noteSpec, error) {
	notes, err := store.List(context.Background(), scope, memory.ListOpts{})
	if err != nil {
		return nil, err
	}
	out := make([]noteSpec, 0, len(notes))
	for _, n := range notes {
		out = append(out, noteSpec{Key: n.Key, Content: n.Content, Tags: n.Tags})
	}
	slices.SortFunc(out, func(a, b noteSpec) int { return strings.Compare(a.Key, b.Key) })
	return out, nil
}

func structuredOf(so *agent.StructuredOutput) (*structuredRecord, error) {
	if so == nil {
		return nil, nil
	}
	schema, err := so.MarshalSchema()
	if err != nil {
		return nil, err
	}
	return &structuredRecord{Name: so.Name, Description: so.Description, Strict: so.Strict, Schema: schema}, nil
}

// notesJSON is the consolidator's answer for notes.
func notesJSON(notes ...noteSpec) string {
	type note struct {
		Key     string   `json:"key"`
		Content string   `json:"content"`
		Tags    []string `json:"tags"`
	}
	out := struct {
		Notes []note `json:"notes"`
	}{Notes: []note{}}
	for _, n := range notes {
		tags := n.Tags
		if tags == nil {
			tags = []string{}
		}
		out.Notes = append(out.Notes, note{Key: n.Key, Content: n.Content, Tags: tags})
	}
	raw, _ := json.Marshal(out)
	return string(raw)
}

// agentHooks records Phase 4h: the before, before-LLM, on-event and
// on-tool-result hooks, memory notes merged into the system prompt (scope,
// fail-closed scope, budget, no system prompt, with the chaining hint),
// the consolidator firing after a run, and the tool selector.
func agentHooks() (any, error) {
	lookup := []toolSpec{{Name: "lookup", Result: "sunny"}}
	weatherTools := []toolSpec{
		{Name: "weather", Result: "sunny"},
		{Name: "search_news", Result: "headlines"},
		{Name: "sql_query", Result: "rows"},
		{Name: "ask_user", Result: "ok"},
	}
	prefs := []noteSpec{
		{Key: "units", Content: "user prefers metric units"},
		{Key: "name", Content: "user is called Lan"},
		{Key: "city", Content: "user lives in Hanoi"},
	}
	cases := []agentCase{
		{
			Name: "before_hook_rejects_the_run", MaxIters: 15, Seed: systemSeed,
			Hooks:  &hookSpec{RejectRun: "not signed in"},
			Script: []turnSpec{{Content: "never sent"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "hooks_see_the_input_every_call_and_every_event", MaxIters: 15, Seed: systemSeed,
			Hooks: &hookSpec{Record: true},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(100, 10)},
				{Content: "Sunny.", Usage: usage(150, 20)},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "tool_result_hook_rewrites_a_success", MaxIters: 15, Seed: systemSeed,
			Hooks: &hookSpec{ToolResult: "rewrite"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{Content: "Done."},
			},
			Tools:  lookup,
			Inputs: []string{"go"},
		},
		{
			Name: "tool_result_hook_vetoes_a_success", MaxIters: 15, Seed: systemSeed,
			Hooks: &hookSpec{ToolResult: "veto"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{Content: "Done."},
			},
			Tools:  lookup,
			Inputs: []string{"go"},
		},
		{
			Name: "tool_result_hook_recovers_a_failure", MaxIters: 15, Seed: systemSeed,
			Hooks: &hookSpec{ToolResult: "recover"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "flaky", `{}`)}},
				{Content: "Done."},
			},
			Tools:  []toolSpec{{Name: "flaky", Error: "boom"}},
			Inputs: []string{"go"},
		},
		{
			Name: "tool_result_hook_replaces_a_failure", MaxIters: 15, Seed: systemSeed,
			Hooks: &hookSpec{ToolResult: "replace"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "flaky", `{}`)}},
				{Content: "Done."},
			},
			Tools:  []toolSpec{{Name: "flaky", Error: "boom"}},
			Inputs: []string{"go"},
		},
		{
			Name: "memory_notes_join_the_system_prompt", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{Notes: prefs, SeedScope: agentSessionKey},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{Content: "Sunny in Hanoi."},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "memory_notes_without_a_system_prompt", MaxIters: 15,
			Memory: &memorySpec{Notes: prefs, SeedScope: agentSessionKey},
			Script: []turnSpec{{Content: "Hi Lan."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "memory_notes_come_before_the_chaining_hint", MaxIters: 15, Seed: systemSeed, ChainingHint: true,
			Memory: &memorySpec{Notes: prefs, SeedScope: agentSessionKey},
			Script: []turnSpec{{Content: "Hi."}},
			Tools:  []toolSpec{{Name: "a", Result: "1"}, {Name: "b", Result: "2"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "memory_scope_shares_notes_across_sessions", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{Notes: prefs, SeedScope: "user:42", Scope: "user:42"},
			Script: []turnSpec{{Content: "Hi Lan."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "memory_scope_fails_closed", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{Notes: prefs, SeedScope: agentSessionKey, Scope: "-"},
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "memory_empty_scope_is_announced", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{SeedScope: agentSessionKey},
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			// 45 tokens = 180 bytes; the heading takes 145, leaving 35:
			// "user prefers metric units" (25 + 3) fits, the next does not.
			Name: "memory_token_budget_keeps_the_newest_that_fit", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{Notes: prefs, SeedScope: agentSessionKey, TokenBudget: 45},
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "memory_max_notes_caps_the_load", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{Notes: prefs, SeedScope: agentSessionKey, MaxNotes: 2},
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "consolidator_fires_after_a_run", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{
				Notes: []noteSpec{{Key: "units", Content: "user prefers imperial units"}}, SeedScope: agentSessionKey,
				Consolidator: &consolidatorSpec{
					MinMessages: 2,
					Script: []turnSpec{{Content: notesJSON(
						noteSpec{Key: "units", Content: "user prefers metric units", Tags: []string{"preference"}},
						noteSpec{Key: "city", Content: "user lives in Hanoi"},
					)}},
				},
			},
			Script: []turnSpec{{Content: "Noted: metric from now on."}},
			Inputs: []string{"I live in Hanoi; use metric please"},
		},
		{
			Name: "consolidator_skips_a_short_transcript", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{
				Notes: prefs, SeedScope: agentSessionKey,
				Consolidator: &consolidatorSpec{Script: []turnSpec{{Content: "never sent"}}},
			},
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "consolidator_failure_is_reported", MaxIters: 15, Seed: systemSeed,
			Memory: &memorySpec{
				Notes: prefs, SeedScope: agentSessionKey,
				Consolidator: &consolidatorSpec{MinMessages: 1, Script: []turnSpec{{Error: "overloaded"}}},
			},
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "selector_offers_the_top_tools", MaxIters: 15, Seed: systemSeed,
			Selector: &selectorSpec{TopK: 1, Pinned: []string{"ask_user"}},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "weather", `{"city":"hanoi"}`)}},
				{Content: "Sunny."},
			},
			Tools:  weatherTools,
			Inputs: []string{"what is the weather in hanoi"},
		},
		{
			Name: "selector_failure_offers_every_tool", MaxIters: 15, Seed: systemSeed,
			Selector: &selectorSpec{TopK: 1, Fail: true},
			Script:   []turnSpec{{Content: "Hi."}},
			Tools:    weatherTools,
			Inputs:   []string{"what is the weather in hanoi"},
		},
	}
	for i := range cases {
		out, err := runAgentCase(cases[i])
		if err != nil {
			return nil, err
		}
		cases[i] = out
	}
	return cases, nil
}

// consolidatorCase is one direct Consolidate call.
type consolidatorCase struct {
	Name        string            `json:"name"`
	Existing    []noteSpec        `json:"existing,omitempty"`
	Transcript  []history.Message `json:"transcript"`
	Script      []turnSpec        `json:"script"`
	MaxNotes    int               `json:"max_notes,omitempty"`
	MinMessages int               `json:"min_messages,omitempty"`
	Prompt      string            `json:"prompt,omitempty"`

	Requests [][]history.Message `json:"requests"`
	Outputs  []*structuredRecord `json:"outputs"`
	Before   int                 `json:"before"`
	After    int                 `json:"after"`
	Error    string              `json:"error,omitempty"`
	Notes    []noteSpec          `json:"notes"`
}

// structuredProvider records each request's messages and structured
// output.
type structuredProvider struct {
	recordingProvider
	outputs []*structuredRecord
	err     error
}

func (p *structuredProvider) GenerateStream(ctx context.Context, msgs []history.Message, reg *tools.Registry, ch chan<- agent.StreamEvent) (agent.LLMResult, error) {
	rec, err := structuredOf(agent.StructuredOutputFromContext(ctx))
	p.mu.Lock()
	p.outputs = append(p.outputs, rec)
	if err != nil {
		p.err = err
	}
	p.mu.Unlock()
	return p.recordingProvider.GenerateStream(ctx, msgs, reg, ch)
}

func newStructuredProvider(script []turnSpec) *structuredProvider {
	st := newCaseState()
	scripted := &llmfake.ScriptedProvider{}
	for _, t := range script {
		scripted.Turns = append(scripted.Turns, t.toTurn(st))
	}
	return &structuredProvider{recordingProvider: recordingProvider{inner: scripted}}
}

// agentConsolidator records Consolidate on its own: the request (prompt,
// existing notes and transcript), the structured output it asks for, and
// the curated notes stored (duplicates, empty notes, the cap).
func agentConsolidator() (any, error) {
	transcript := []history.Message{
		{Role: "system", Content: "You are terse."},
		{Role: "user", Content: "Book a table in Hanoi"},
		{Role: "assistant", ToolCalls: []history.ToolCall{{ID: "c1", Name: "book", Arguments: `{"city":"Hanoi"}`}}},
		{Role: "tool", ToolCallID: "c1", Content: "no tables", IsError: true},
		{Role: "assistant", Content: "None free tonight."},
		{Role: "user", Content: "Use metric from now on"},
		{Role: "assistant", Content: "Will do."},
	}
	cases := []consolidatorCase{
		{
			Name: "first_consolidation", Transcript: transcript,
			Script: []turnSpec{{Content: notesJSON(
				noteSpec{Key: "units", Content: "user prefers metric units", Tags: []string{"preference"}},
				noteSpec{Key: "city", Content: "user dines in Hanoi"},
			), Usage: usage(300, 40)}},
		},
		{
			Name: "merge_with_existing_drops_duplicates_and_empty_notes", Transcript: transcript,
			Existing: []noteSpec{{Key: "units", Content: "user prefers imperial units"}, {Key: "lang", Content: "user writes Vietnamese"}},
			Script: []turnSpec{{Content: notesJSON(
				noteSpec{Key: "units", Content: "user prefers metric units"},
				noteSpec{Key: "units", Content: "duplicate key"},
				noteSpec{Key: "", Content: "no key"},
				noteSpec{Key: "empty", Content: ""},
				noteSpec{Key: "lang", Content: "user writes Vietnamese"},
			)}},
		},
		{
			Name: "the_cap_keeps_the_first_notes", Transcript: transcript, MaxNotes: 2, Prompt: "Keep at most {MAX_NOTES} notes.",
			Script: []turnSpec{{Content: notesJSON(
				noteSpec{Key: "a", Content: "one"},
				noteSpec{Key: "b", Content: "two"},
				noteSpec{Key: "c", Content: "three"},
			)}},
		},
		{
			Name: "a_short_transcript_changes_nothing", Transcript: transcript[:3],
			Existing: []noteSpec{{Key: "units", Content: "user prefers imperial units"}},
			Script:   []turnSpec{{Content: "never sent"}},
		},
		{
			Name: "a_failed_call_keeps_the_notes", Transcript: transcript,
			Existing: []noteSpec{{Key: "units", Content: "user prefers imperial units"}},
			Script:   []turnSpec{{Error: "overloaded"}},
		},
	}
	for i := range cases {
		c := &cases[i]
		llm := newStructuredProvider(c.Script)
		store := memory.NewInMemStore()
		const scope = "user:42"
		if len(c.Existing) > 0 {
			if err := store.ReplaceAll(context.Background(), scope, toNotes(c.Existing)); err != nil {
				return nil, err
			}
		}
		cons := &agent.Consolidator{Store: store, LLM: llm, Prompt: c.Prompt, MaxNotes: c.MaxNotes, MinTranscriptMessages: c.MinMessages}
		res, err := cons.Consolidate(context.Background(), scope, c.Transcript)
		if err != nil {
			c.Error = err.Error()
		}
		if llm.err != nil {
			return nil, llm.err
		}
		c.Before, c.After = res.Before, res.After
		c.Requests = llm.take()
		c.Outputs = llm.outputs
		if c.Outputs == nil {
			c.Outputs = []*structuredRecord{}
		}
		notes, err := storedNotes(store, scope)
		if err != nil {
			return nil, err
		}
		c.Notes = notes
	}
	return cases, nil
}

// generateJSONCase is one GenerateJSON call.
type generateJSONCase struct {
	Name     string            `json:"name"`
	Messages []history.Message `json:"messages"`
	Output   structuredRecord  `json:"output"`
	Script   []turnSpec        `json:"script"`

	Requests [][]history.Message `json:"requests"`
	Outputs  []*structuredRecord `json:"outputs"`
	Text     string              `json:"text,omitempty"`
	Error    string              `json:"error,omitempty"`
}

// agentGenerateJSON records GenerateJSON: what it sends (messages and the
// structured output, no tools) and what it returns.
func agentGenerateJSON() (any, error) {
	schema := json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)
	msgs := []history.Message{
		{Role: "system", Content: "Answer as JSON."},
		{Role: "user", Content: "Where is Hoan Kiem lake?"},
	}
	cases := []generateJSONCase{
		{
			Name: "returns_the_json_text", Messages: msgs,
			Output: structuredRecord{Name: "place", Description: "A place.", Strict: true, Schema: schema},
			Script: []turnSpec{{Content: `{"city":"Hanoi"}`, Usage: usage(20, 5)}},
		},
		{
			Name: "an_empty_reply_is_an_error", Messages: msgs,
			Output: structuredRecord{Name: "place", Schema: schema},
			Script: []turnSpec{{}},
		},
		{
			Name: "a_failed_call_is_an_error", Messages: msgs,
			Output: structuredRecord{Name: "place", Schema: schema},
			Script: []turnSpec{{Error: "overloaded"}},
		},
	}
	for i := range cases {
		c := &cases[i]
		llm := newStructuredProvider(c.Script)
		var schemaMap map[string]any
		if err := json.Unmarshal(c.Output.Schema, &schemaMap); err != nil {
			return nil, err
		}
		req := agent.GenerateJSONRequest{
			Messages: c.Messages,
			Output:   agent.StructuredOutput{Name: c.Output.Name, Description: c.Output.Description, Schema: schemaMap, Strict: c.Output.Strict},
		}
		text, _, err := agent.GenerateJSON(context.Background(), llm, req)
		if err != nil {
			c.Error = err.Error()
		}
		if llm.err != nil {
			return nil, llm.err
		}
		c.Text = text
		c.Requests = llm.take()
		c.Outputs = llm.outputs
	}
	return cases, nil
}
