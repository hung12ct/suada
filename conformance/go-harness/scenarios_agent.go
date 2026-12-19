package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"slices"
	"sync"
	"time"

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

	// Tool-execution knobs (Phase 4b). Zero values keep Go's defaults;
	// MaxParallelToolCalls is a pointer because 0 means unlimited.
	MaxToolCallsPerTurn    int  `json:"max_tool_calls_per_turn,omitempty"`
	MaxParallelToolCalls   *int `json:"max_parallel_tool_calls,omitempty"`
	MaxToolCallsPerSession int  `json:"max_tool_calls_per_session,omitempty"`
	SpeculativeTools       bool `json:"speculative_tools,omitempty"`
	// UnorderedWaves marks cases whose tool waves run calls concurrently:
	// Go's event order inside a wave then depends on goroutine scheduling,
	// so each contiguous run of wave events is sorted (see sortWaveEvents)
	// here and in the Rust runner. History order is still exact.
	UnorderedWaves bool `json:"unordered_waves,omitempty"`

	// Resilience knobs (Phase 4c).
	Retry *retrySpec `json:"retry,omitempty"`
	// ChainingHint turns on the tool-chaining system hint, which every
	// other case disables.
	ChainingHint bool `json:"chaining_hint,omitempty"`
	// CustomErrorHint installs customErrorHint as the tool-error formatter.
	CustomErrorHint bool `json:"custom_error_hint,omitempty"`

	// Self-critique knobs (Phase 4d). Reflect is the number of rounds;
	// Scores, when set, installs a scorer that ranks an answer by this
	// table and fails with "unscored" for any answer it does not list.
	Reflect       int                `json:"reflect,omitempty"`
	ReflectPrompt string             `json:"reflect_prompt,omitempty"`
	Scores        map[string]float64 `json:"scores,omitempty"`

	// Context-management knobs (Phase 4e). AutoCacheSystem turns on the
	// system cache breakpoint, which every other case disables;
	// DynamicContext, when set, installs dynamicContext with this text.
	MaxTokenBudget  int            `json:"max_token_budget,omitempty"`
	HistoryWindow   int            `json:"history_window,omitempty"`
	Compactor       *compactorSpec `json:"compactor,omitempty"`
	DynamicContext  string         `json:"dynamic_context,omitempty"`
	AutoCacheSystem bool           `json:"auto_cache_system,omitempty"`

	// Budget and cost knobs (Phase 4f). Pricing installs a one-model price
	// table; TokenBudget a BudgetTracker (its handler and its guard);
	// ThinkingBudget the loop's hint, which the recording provider reads
	// on every request.
	Pricing        *pricingSpec `json:"pricing,omitempty"`
	TokenBudget    int          `json:"token_budget,omitempty"`
	ThinkingBudget int          `json:"thinking_budget,omitempty"`

	// HITL and control-flow knobs (Phase 4g). Permissions installs a
	// PermissionRuleSet. Approvals scripts ConfirmHITL: each prompt takes
	// the next answer, "approve", "deny" or "wait" (block until the
	// prompt's context ends, which ApprovalTimeoutMs turns into a
	// timeout); nil leaves ConfirmHITL unset. PlanApprovals scripts
	// ConfirmPlan the same way. PlanMode turns plan mode on before the
	// first action. Actions, when set, replace Inputs: each is one Run,
	// Resume, Continue or Regenerate.
	Permissions       *permissionSpec `json:"permissions,omitempty"`
	Approvals         []string        `json:"approvals,omitempty"`
	ApprovalTimeoutMs int             `json:"approval_timeout_ms,omitempty"`
	DeferApprovals    bool            `json:"defer_approvals,omitempty"`
	PlanMode          bool            `json:"plan_mode,omitempty"`
	PlanApprovals     []string        `json:"plan_approvals,omitempty"`
	Actions           []actionSpec    `json:"actions,omitempty"`

	// Hooks and extras (Phase 4h); see scenarios_hooks.go.
	Hooks    *hookSpec     `json:"hooks,omitempty"`
	Memory   *memorySpec   `json:"memory,omitempty"`
	Selector *selectorSpec `json:"selector,omitempty"`
}

// permissionSpec is a PermissionRuleSet's patterns.
type permissionSpec struct {
	Allow   []string `json:"allow,omitempty"`
	Deny    []string `json:"deny,omitempty"`
	Confirm []string `json:"confirm,omitempty"`
}

// actionSpec is one entry point of the loop: "run" (Input), "resume"
// (Decisions), "continue" or "regenerate".
type actionSpec struct {
	Kind      string          `json:"kind"`
	Input     string          `json:"input,omitempty"`
	Decisions map[string]bool `json:"decisions,omitempty"`
}

// askRecord is one approval prompt: ConfirmHITL's tool and arguments, or
// exit_plan_mode and the plan ConfirmPlan was shown.
type askRecord struct {
	Tool string `json:"tool"`
	Args string `json:"args"`
}

// approvals plays scripted answers to approval prompts and records each
// prompt. A prompt past the script is denied.
type approvals struct {
	mu      sync.Mutex
	answers []string
	asked   []askRecord
}

func (a *approvals) next(tool, args string) string {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.asked = append(a.asked, askRecord{Tool: tool, Args: args})
	if len(a.answers) == 0 {
		return "deny"
	}
	answer := a.answers[0]
	a.answers = a.answers[1:]
	return answer
}

func (a *approvals) take() []askRecord {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := a.asked
	a.asked = nil
	return out
}

// confirm is the ConfirmHITL the Approvals script installs.
func (a *approvals) confirm(ctx context.Context, tool, args string) bool {
	switch a.next(tool, args) {
	case "approve":
		return true
	case "wait":
		<-ctx.Done()
	}
	return false
}

// confirmPlan is the ConfirmPlan the PlanApprovals script installs.
func (a *approvals) confirmPlan(_ context.Context, p agent.PlanProposal) bool {
	return a.next(agent.ExitPlanModeToolName, p.Plan) == "approve"
}

// pricingSpec is agent.WithPriceTable over a one-entry table.
type pricingSpec struct {
	Model  string  `json:"model"`
	Input  float64 `json:"input"`
	Output float64 `json:"output"`
}

// compactorSpec is an agent.Compactor whose summarizer plays Script.
type compactorSpec struct {
	Script          []turnSpec `json:"script"`
	Prompt          string     `json:"prompt,omitempty"`
	MaxSummaryRunes int        `json:"max_summary_runes,omitempty"`
}

// dynamicContext is the DynamicContextFunc DynamicContext installs: the
// text and the session key, so a fixture shows the key reached it. The
// Rust runner installs the same one.
func dynamicContext(text string) agent.DynamicContextFunc {
	return func(_ context.Context, sessionKey string) string {
		return text + " (session " + sessionKey + ")"
	}
}

// tableScorer ranks an answer by a fixed table, the scorer Scores
// installs; the Rust runner installs the same one.
func tableScorer(scores map[string]float64) agent.Scorer {
	return agent.ScorerFunc(func(_ context.Context, r agent.RunResult) (float64, error) {
		s, ok := scores[r.Answer]
		if !ok {
			return 0, errors.New("unscored")
		}
		return s, nil
	})
}

// retrySpec is AgentLoop.Retry with the delay in milliseconds.
type retrySpec struct {
	MaxRetries  int `json:"max_retries"`
	BaseDelayMs int `json:"base_delay_ms"`
}

// customErrorHint is the formatter CustomErrorHint installs; the Rust
// runner installs the same format.
func customErrorHint(c agent.ToolErrorContext) string {
	return fmt.Sprintf("custom: %s failed at iteration %d with args %s: %v", c.ToolName, c.Iteration, c.ArgsJSON, c.Cause)
}

// turnSpec is one scripted model reply.
type turnSpec struct {
	Content   string            `json:"content,omitempty"`
	ToolCalls []toolCallRecord  `json:"tool_calls,omitempty"`
	Usage     *agent.TokenUsage `json:"usage,omitempty"`
	// Error fails the turn. With Content it fails after streaming the
	// text, the shape of a response cut mid-answer.
	Error string `json:"error,omitempty"`
	// AwaitTool holds the response open until a call to this tool has
	// started, proving it ran while the model was still streaming. The
	// turn fails if it does not start within syncTimeout.
	AwaitTool string `json:"await_tool,omitempty"`
}

// toolSpec is one stub tool: a fixed result or a fixed error.
type toolSpec struct {
	Name                 string `json:"name"`
	Result               string `json:"result,omitempty"`
	Error                string `json:"error,omitempty"`
	Inline               bool   `json:"inline,omitempty"`
	RequiresConfirmation bool   `json:"requires_confirmation,omitempty"`
	// Rendezvous makes each call wait until this many calls of the tool
	// are running at once; a call that waits longer than syncTimeout fails.
	// It proves calls in one wave run concurrently.
	Rendezvous int `json:"rendezvous,omitempty"`
	// DelayMs keeps each call running this long and counts it in the
	// run's peak of concurrent calls.
	DelayMs int `json:"delay_ms,omitempty"`
	// Echo appends ":" and the call's arguments to the result, so calls in
	// one wave answer differently and the anti-loop detector (Phase 4d)
	// stays quiet.
	Echo bool `json:"echo,omitempty"`
	// Degraded makes a successful call report a partial success.
	Degraded *degradedSpec `json:"degraded,omitempty"`
}

// degradedSpec is a tools.Degradation.
type degradedSpec struct {
	Reason     string   `json:"reason"`
	Artifacts  []string `json:"artifacts,omitempty"`
	Unreliable []string `json:"unreliable,omitempty"`
}

// syncTimeout bounds every wait a scenario sets up, so a loop that does
// not run tools concurrently fails the scenario instead of hanging it.
const syncTimeout = 5 * time.Second

// agentRun is what one Run produced: its events (correlation IDs
// normalized), every message list the model was sent, and the stored
// history afterwards.
type agentRun struct {
	Events   []json.RawMessage   `json:"events"`
	Requests [][]history.Message `json:"requests"`
	History  []history.Message   `json:"history"`
	// PeakInFlight is the most delayed tool calls that ran at once.
	PeakInFlight int `json:"peak_in_flight,omitempty"`
	// CompactorRequests is every message list the compactor's summarizer
	// was sent.
	CompactorRequests [][]history.Message `json:"compactor_requests,omitempty"`
	// ThinkingBudgets is the thinking budget each request carried, when
	// any did.
	ThinkingBudgets []int `json:"thinking_budgets,omitempty"`
	// Asked is every approval prompt the run raised, in order.
	Asked []askRecord `json:"asked,omitempty"`
	// StartError is the error Resume, Continue or Regenerate returned in
	// place of a stream.
	StartError string `json:"start_error,omitempty"`
	// Pending is the call IDs PendingApprovals lists after the run, in
	// cases that defer approvals.
	Pending []string `json:"pending,omitempty"`
	// PlanMode is whether plan mode is on after the run, in plan-mode
	// cases.
	PlanMode *bool `json:"plan_mode,omitempty"`

	// Phase 4h: what the hooks saw (the BeforeHook's inputs, the
	// BeforeLLMHook's calls, the event types the OnEvent handler saw, the
	// OnToolResult calls), the memory_consolidated events, the tool names
	// each request offered (selector cases), the stored notes after the
	// run (memory cases, sorted by key) and the consolidator's requests.
	HookRuns             []string            `json:"hook_runs,omitempty"`
	HookLLMCalls         int                 `json:"hook_llm_calls,omitempty"`
	HookEvents           []string            `json:"hook_events,omitempty"`
	HookToolResults      []toolResultRecord  `json:"hook_tool_results,omitempty"`
	Consolidated         []json.RawMessage   `json:"consolidated,omitempty"`
	ToolLists            [][]string          `json:"tool_lists,omitempty"`
	Notes                []noteSpec          `json:"notes,omitempty"`
	ConsolidatorRequests [][]history.Message `json:"consolidator_requests,omitempty"`
}

// toTurn plays t the way a streaming provider does: text first, then one
// tool_call_ready per call as its arguments complete, then the result.
// The Anthropic adapter is the Go provider that announces ready calls; the
// stock llmfake turn does not, so speculation could not be recorded.
func (t turnSpec) toTurn(st *caseState) llmfake.Turn {
	if t.Error != "" && t.Content == "" {
		return llmfake.Turn{Err: errors.New(t.Error)}
	}
	if t.Error != "" {
		return llmfake.Turn{Func: func(_ context.Context, _ []history.Message, _ *tools.Registry, stream chan<- agent.StreamEvent) (agent.LLMResult, error) {
			stream <- agent.Event(agent.ContentEvent{Text: t.Content})
			return agent.LLMResult{}, errors.New(t.Error)
		}}
	}
	return llmfake.Turn{Func: func(ctx context.Context, _ []history.Message, _ *tools.Registry, stream chan<- agent.StreamEvent) (agent.LLMResult, error) {
		res := agent.LLMResult{Content: t.Content}
		if t.Content != "" {
			stream <- agent.Event(agent.ContentEvent{Text: t.Content})
		}
		for _, c := range t.ToolCalls {
			stream <- agent.Event(agent.ToolCallReadyEvent{ID: c.ID, Name: c.Name, ArgsJSON: c.Args})
			res.ToolCalls = append(res.ToolCalls, agent.PendingToolCall{ID: c.ID, Name: c.Name, ArgsJSON: c.Args})
		}
		if t.AwaitTool != "" {
			select {
			case <-st.started(t.AwaitTool):
			case <-time.After(syncTimeout):
				return agent.LLMResult{}, fmt.Errorf("tool %s did not start while the response streamed", t.AwaitTool)
			case <-ctx.Done():
				return agent.LLMResult{}, ctx.Err()
			}
		}
		if t.Usage != nil {
			res.Usage = *t.Usage
		}
		return res, nil
	}}
}

// caseState is what a case's tools and turns share: start signals,
// rendezvous points and the concurrency peak.
type caseState struct {
	mu       sync.Mutex
	signals  map[string]chan struct{}
	meetings map[string]*meeting
	inFlight int
	peak     int
}

// meeting releases its callers once n of them have arrived.
type meeting struct {
	n, arrived int
	all        chan struct{}
}

func newCaseState() *caseState {
	return &caseState{signals: map[string]chan struct{}{}, meetings: map[string]*meeting{}}
}

// started is closed once a call to tool has begun.
func (s *caseState) started(tool string) chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	ch, ok := s.signals[tool]
	if !ok {
		ch = make(chan struct{})
		s.signals[tool] = ch
	}
	return ch
}

func (s *caseState) markStarted(tool string) {
	ch := s.started(tool)
	s.mu.Lock()
	defer s.mu.Unlock()
	select {
	case <-ch:
	default:
		close(ch)
	}
}

// meet blocks until n calls of tool have arrived.
func (s *caseState) meet(ctx context.Context, tool string, n int) error {
	s.mu.Lock()
	m, ok := s.meetings[tool]
	if !ok {
		m = &meeting{n: n, all: make(chan struct{})}
		s.meetings[tool] = m
	}
	m.arrived++
	if m.arrived == m.n {
		close(m.all)
	}
	s.mu.Unlock()
	select {
	case <-m.all:
		return nil
	case <-time.After(syncTimeout):
		return errors.New("rendezvous timed out: the calls did not run concurrently")
	case <-ctx.Done():
		return ctx.Err()
	}
}

// hold counts a call as in flight for d.
func (s *caseState) hold(ctx context.Context, d time.Duration) {
	s.mu.Lock()
	s.inFlight++
	s.peak = max(s.peak, s.inFlight)
	s.mu.Unlock()
	select {
	case <-time.After(d):
	case <-ctx.Done():
	}
	s.mu.Lock()
	s.inFlight--
	s.mu.Unlock()
}

// takePeak returns the peak since the last call and resets it.
func (s *caseState) takePeak() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.peak
	s.peak = 0
	return p
}

// stubTool answers every call with its spec's result or error.
type stubTool struct {
	spec toolSpec
	st   *caseState
}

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

func (t stubTool) Execute(ctx context.Context, args string) (tools.Result, error) {
	t.st.markStarted(t.spec.Name)
	if t.spec.Rendezvous > 0 {
		if err := t.st.meet(ctx, t.spec.Name, t.spec.Rendezvous); err != nil {
			return tools.Result{}, err
		}
	}
	if t.spec.DelayMs > 0 {
		t.st.hold(ctx, time.Duration(t.spec.DelayMs)*time.Millisecond)
	}
	if t.spec.Error != "" {
		return tools.Result{}, errors.New(t.spec.Error)
	}
	res := tools.Text(t.spec.Result)
	if t.spec.Echo {
		res = tools.Text(t.spec.Result + ":" + args)
	}
	if d := t.spec.Degraded; d != nil {
		res.Degraded = &tools.Degradation{Reason: d.Reason, Artifacts: d.Artifacts, Unreliable: d.Unreliable}
	}
	return res, nil
}

// recordingProvider keeps a copy of every message list it is sent, and
// the thinking budget each request carried.
type recordingProvider struct {
	inner    *llmfake.ScriptedProvider
	mu       sync.Mutex
	sent     [][]history.Message
	thinking []int
	tools    [][]string
}

func (p *recordingProvider) GenerateStream(ctx context.Context, msgs []history.Message, reg *tools.Registry, ch chan<- agent.StreamEvent) (agent.LLMResult, error) {
	names := []string{}
	if reg != nil {
		for _, t := range reg.All() {
			names = append(names, t.Descriptor().Name)
		}
	}
	p.mu.Lock()
	p.sent = append(p.sent, append([]history.Message(nil), msgs...))
	p.thinking = append(p.thinking, agent.ThinkingBudgetFromContext(ctx))
	p.tools = append(p.tools, names)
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

// takeTools returns the tool names of each request since the last call.
func (p *recordingProvider) takeTools() [][]string {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := p.tools
	p.tools = nil
	return out
}

// takeThinking returns the thinking budget of each request since the last
// call, or nil when none carried one.
func (p *recordingProvider) takeThinking() []int {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := p.thinking
	p.thinking = nil
	if slices.ContainsFunc(out, func(b int) bool { return b != 0 }) {
		return out
	}
	return nil
}

const agentSessionKey = "s-1"

// runAgentCase plays every input of c against a fresh loop and records it.
// Tool-chaining hints and the automatic system cache breakpoint are off
// unless the case turns them on; everything else is at its default unless
// the case sets it.
func runAgentCase(c agentCase) (agentCase, error) {
	st := newCaseState()
	scripted := &llmfake.ScriptedProvider{}
	for _, t := range c.Script {
		scripted.Turns = append(scripted.Turns, t.toTurn(st))
	}
	llm := &recordingProvider{inner: scripted}

	reg := tools.NewRegistry()
	for _, spec := range c.Tools {
		if err := reg.Register(stubTool{spec: spec, st: st}); err != nil {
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
	loop.AutoCacheSystem = c.AutoCacheSystem
	loop.MaxToolCallsPerTurn = c.MaxToolCallsPerTurn
	if c.MaxParallelToolCalls != nil {
		loop.MaxParallelToolCalls = *c.MaxParallelToolCalls
	}
	loop.MaxToolCallsPerSession = c.MaxToolCallsPerSession
	loop.SpeculativeTools = c.SpeculativeTools
	loop.DisableToolChainingHint = !c.ChainingHint
	if r := c.Retry; r != nil {
		loop.Retry = &agent.RetryConfig{MaxRetries: r.MaxRetries, BaseDelay: time.Duration(r.BaseDelayMs) * time.Millisecond}
	}
	if c.CustomErrorHint {
		loop.ToolErrorHintFormatter = customErrorHint
	}
	loop.Reflect = c.Reflect
	loop.ReflectPrompt = c.ReflectPrompt
	if c.Scores != nil {
		loop.Scorer = tableScorer(c.Scores)
	}

	loop.MaxTokenBudget = c.MaxTokenBudget
	loop.HistoryWindow = c.HistoryWindow
	if c.DynamicContext != "" {
		loop.DynamicContext = dynamicContext(c.DynamicContext)
	}
	var summarizer *recordingProvider
	if cs := c.Compactor; cs != nil {
		scripted := &llmfake.ScriptedProvider{}
		for _, t := range cs.Script {
			scripted.Turns = append(scripted.Turns, t.toTurn(st))
		}
		summarizer = &recordingProvider{inner: scripted}
		loop.Compactor = &agent.Compactor{LLM: summarizer, Prompt: cs.Prompt, MaxSummaryRunes: cs.MaxSummaryRunes}
	}

	if p := c.Pricing; p != nil {
		loop.PriceTable = agent.PriceTable{p.Model: {InputPerMTokens: p.Input, OutputPerMTokens: p.Output}}
		loop.PriceModel = p.Model
	}
	if c.TokenBudget > 0 {
		bt := agent.NewBudgetTracker(c.TokenBudget)
		loop.OnEvent(bt.Handler())
		loop.BeforeLLMHooks = append(loop.BeforeLLMHooks, bt.Guard())
	}
	loop.ThinkingBudget = c.ThinkingBudget

	asked, err := installApprovals(loop, c)
	if err != nil {
		return c, err
	}
	hooks := installHooks(loop, c)
	notes, consolidatorLLM, err := installMemory(loop, c, st)
	if err != nil {
		return c, err
	}
	if err := installSelector(loop, c, reg); err != nil {
		return c, err
	}

	labels := map[string]string{}
	for _, action := range c.actions() {
		var events []agent.StreamEvent
		seq, startErr := startAction(loop, action)
		if seq != nil {
			for ev := range seq {
				events = append(events, ev)
			}
		}
		if err := loop.Shutdown(context.Background()); err != nil {
			return c, err
		}
		msgs, err := sessions.History(context.Background(), agentSessionKey)
		if err != nil {
			return c, err
		}
		learnCorrelation(msgs, labels)
		run := agentRun{Events: make([]json.RawMessage, 0, len(events)), PeakInFlight: st.takePeak()}
		hooks.take(&run)
		if c.Selector != nil {
			run.ToolLists = llm.takeTools()
		}
		if notes != nil {
			stored, err := storedNotes(notes, c.Memory.SeedScope)
			if err != nil {
				return c, err
			}
			run.Notes = stored
		}
		if consolidatorLLM != nil {
			run.ConsolidatorRequests = consolidatorLLM.take()
			if len(run.ConsolidatorRequests) == 0 {
				run.ConsolidatorRequests = nil
			}
		}
		if startErr != nil {
			run.StartError = startErr.Error()
		}
		run.Asked = asked.take()
		if c.DeferApprovals {
			pending, err := loop.PendingApprovals(context.Background(), agentSessionKey)
			if err != nil {
				return c, err
			}
			for _, p := range pending {
				run.Pending = append(run.Pending, p.ID)
			}
		}
		if c.PlanMode {
			on := loop.IsPlanMode(agentSessionKey)
			run.PlanMode = &on
		}
		for _, ev := range events {
			normalizeCorrelation(&ev, labels)
			raw, err := json.Marshal(ev)
			if err != nil {
				return c, err
			}
			run.Events = append(run.Events, raw)
		}
		if c.UnorderedWaves {
			sortWaveEvents(run.Events)
		}
		run.Events = terminalLast(run.Events)
		run.Requests = llm.take()
		run.ThinkingBudgets = llm.takeThinking()
		for _, req := range run.Requests {
			normalizeHistory(req, labels)
		}
		if summarizer != nil {
			if sent := summarizer.take(); len(sent) > 0 {
				run.CompactorRequests = sent
			}
		}
		normalizeHistory(msgs, labels)
		run.History = msgs
		c.Runs = append(c.Runs, run)
	}
	return c, nil
}

// actions is the case's Actions, or one run per input.
func (c agentCase) actions() []actionSpec {
	if c.Actions != nil {
		return c.Actions
	}
	out := make([]actionSpec, 0, len(c.Inputs))
	for _, input := range c.Inputs {
		out = append(out, actionSpec{Kind: "run", Input: input})
	}
	return out
}

// installApprovals applies the case's Phase 4g knobs and returns the
// recorder of the prompts they raise.
func installApprovals(loop *agent.AgentLoop, c agentCase) (*approvals, error) {
	if p := c.Permissions; p != nil {
		rules, err := agent.NewPermissionRuleSet(p.Allow, p.Deny)
		if err != nil {
			return nil, err
		}
		if err := rules.AddConfirm(p.Confirm...); err != nil {
			return nil, err
		}
		loop.Permissions = rules
	}
	a := &approvals{answers: append([]string(nil), c.Approvals...)}
	if c.Approvals != nil {
		loop.ConfirmHITL = a.confirm
	}
	loop.ConfirmHITLTimeout = time.Duration(c.ApprovalTimeoutMs) * time.Millisecond
	loop.DeferApprovals = c.DeferApprovals
	if c.PlanApprovals != nil {
		// Plan answers follow tool answers in one script; a case uses one
		// kind or the other.
		a.answers = append(a.answers, c.PlanApprovals...)
		loop.ConfirmPlan = a.confirmPlan
	}
	if c.PlanMode {
		loop.SetPlanMode(agentSessionKey, true)
	}
	return a, nil
}

// startAction starts one entry point of the loop.
func startAction(loop *agent.AgentLoop, a actionSpec) (iter.Seq[agent.StreamEvent], error) {
	ctx := context.Background()
	switch a.Kind {
	case "run":
		return loop.RunText(ctx, agentSessionKey, a.Input), nil
	case "resume":
		return loop.Resume(ctx, agentSessionKey, a.Decisions)
	case "continue":
		return loop.Continue(ctx, agentSessionKey)
	case "regenerate":
		return loop.Regenerate(ctx, agentSessionKey)
	}
	return nil, fmt.Errorf("unknown action %q", a.Kind)
}

// terminalLast puts a run's terminal event (its last done or error) after
// the events v0.48.0 emits from deferred cleanups, which follow it:
// degraded, then run_cost. v0.49.0 emits them before the terminal event
// in that order (emitTerminal), as its docs always said, and the fixtures
// record the fixed order.
func terminalLast(events []json.RawMessage) []json.RawMessage {
	typeOf := func(raw json.RawMessage) string {
		var head struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal(raw, &head)
		return head.Type
	}
	at := -1
	for i := len(events) - 1; i >= 0; i-- {
		if t := typeOf(events[i]); t == "done" || t == "error" {
			at = i
			break
		}
	}
	if at < 0 || at == len(events)-1 {
		return events
	}
	tail := slices.Clone(events[at+1:])
	rank := map[string]int{"degraded": 0, "run_cost": 1}
	slices.SortStableFunc(tail, func(a, b json.RawMessage) int {
		return rank[typeOf(a)] - rank[typeOf(b)]
	})
	out := append(slices.Clone(events[:at]), tail...)
	return append(out, events[at])
}

// waveEventTypes are the events a tool wave emits per call.
var waveEventTypes = map[string]bool{"tool_call": true, "thought": true, "action_required": true, "tool_progress": true}

// sortWaveEvents sorts each maximal run of wave events by their JSON, so
// a fixture does not depend on which goroutine of a wave emitted first.
func sortWaveEvents(events []json.RawMessage) {
	isWave := func(raw json.RawMessage) bool {
		var head struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal(raw, &head)
		return waveEventTypes[head.Type]
	}
	for i := 0; i < len(events); {
		j := i
		for j < len(events) && isWave(events[j]) {
			j++
		}
		if j > i {
			slices.SortFunc(events[i:j], func(a, b json.RawMessage) int { return bytes.Compare(a, b) })
			i = j
			continue
		}
		i++
	}
}

// learnCorrelation labels each stored correlation ID after the tool call
// it answered: corr-<tool_call_id>. Labelling by call rather than by order
// of appearance keeps the fixture stable when a wave's calls start in a
// different order on each run.
func learnCorrelation(msgs []history.Message, labels map[string]string) {
	for _, m := range msgs {
		if m.CorrelationID != "" && m.ToolCallID != "" {
			labels[m.CorrelationID] = "corr-" + m.ToolCallID
		}
	}
}

// label maps a correlation ID to its stable label; one that never reached
// history (a run cut off mid-call) gets a fixed placeholder.
func label(id string, labels map[string]string) string {
	if s, ok := labels[id]; ok {
		return s
	}
	return "corr-unrecorded"
}

// normalizeHistory rewrites stored correlation IDs to their labels.
func normalizeHistory(msgs []history.Message, labels map[string]string) {
	for i := range msgs {
		if id := msgs[i].CorrelationID; id != "" {
			msgs[i].CorrelationID = label(id, labels)
		}
	}
}

// normalizeCorrelation replaces the random per-dispatch IDs in events with
// their labels.
func normalizeCorrelation(ev *agent.StreamEvent, labels map[string]string) {
	switch p := ev.Payload.(type) {
	case agent.ToolCallEvent:
		p.ID = label(p.ID, labels)
		ev.Payload = p
	case agent.ToolProgressEvent:
		p.ToolCallID = label(p.ToolCallID, labels)
		ev.Payload = p
	case agent.ContextTraceEvent:
		p.Changes = slices.Clone(p.Changes)
		for i := range p.Changes {
			if id := p.Changes[i].CorrelationID; id != "" {
				p.Changes[i].CorrelationID = label(id, labels)
			}
		}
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

// agentTools records Phase 4b tool execution: concurrent waves, the
// parallelism cap, the per-turn and per-session call caps, and speculative
// execution while the model streams.
func agentTools() (any, error) {
	two := 2
	cases := []agentCase{
		{
			Name: "parallel_wave", MaxIters: 15, Seed: systemSeed, UnorderedWaves: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("call_1", "meet", `{"n":1}`),
					call("call_2", "meet", `{"n":2}`),
					call("call_3", "meet", `{"n":3}`),
				}, Usage: usage(20, 6)},
				{Content: "All three met.", Usage: usage(40, 4)},
			},
			Tools:  []toolSpec{{Name: "meet", Result: "met", Rendezvous: 3, Echo: true}},
			Inputs: []string{"meet up"},
		},
		{
			Name: "parallel_cap", MaxIters: 15, Seed: systemSeed, UnorderedWaves: true,
			MaxParallelToolCalls: &two,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("call_1", "slow", `{"n":1}`),
					call("call_2", "slow", `{"n":2}`),
					call("call_3", "slow", `{"n":3}`),
					call("call_4", "slow", `{"n":4}`),
				}, Usage: usage(20, 8)},
				{Content: "Done.", Usage: usage(50, 2)},
			},
			Tools:  []toolSpec{{Name: "slow", Result: "ok", DelayMs: 40, Echo: true}},
			Inputs: []string{"run them all"},
		},
		{
			Name: "per_turn_cap", MaxIters: 15, Seed: systemSeed, UnorderedWaves: true,
			MaxToolCallsPerTurn: 2,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("call_1", "lookup", `{"q":"a"}`),
					call("call_2", "lookup", `{"q":"b"}`),
					call("call_3", "lookup", `{"q":"c"}`),
				}, Usage: usage(20, 6)},
				{Content: "a and b; c was dropped.", Usage: usage(40, 6)},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "found", Echo: true}},
			Inputs: []string{"look up a, b and c"},
		},
		{
			Name: "session_cap", MaxIters: 15, Seed: systemSeed,
			MaxToolCallsPerSession: 2,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("call_1", "lookup", `{"q":"a"}`)}, Usage: usage(20, 3)},
				{ToolCalls: []toolCallRecord{call("call_2", "lookup", `{"q":"b"}`)}, Usage: usage(30, 3)},
				// Go stops at the cap and never plays this turn; the Rust port
				// asks once more without tools and plays it as the answer.
				{Content: "I found a and b.", Usage: usage(40, 5)},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "found"}},
			Inputs: []string{"look up a then b"},
		},
		{
			Name: "session_cap_overshoot", MaxIters: 15, Seed: systemSeed, UnorderedWaves: true,
			MaxToolCallsPerSession: 2,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("call_1", "lookup", `{"q":"a"}`),
					call("call_2", "lookup", `{"q":"b"}`),
					call("call_3", "lookup", `{"q":"c"}`),
				}, Usage: usage(20, 6)},
				{Content: "I found a, b and c.", Usage: usage(40, 6)},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "found", Echo: true}},
			Inputs: []string{"look up a, b and c"},
		},
		{
			Name: "speculative_reuse", MaxIters: 15, Seed: systemSeed, SpeculativeTools: true,
			Script: []turnSpec{
				{Content: "Checking.", ToolCalls: []toolCallRecord{call("call_1", "probe", `{"q":"x"}`)},
					AwaitTool: "probe", Usage: usage(20, 5)},
				{Content: "It is ready.", Usage: usage(30, 4)},
			},
			Tools:  []toolSpec{{Name: "probe", Result: "ready"}},
			Inputs: []string{"check x"},
		},
		{
			Name: "speculative_skips_gated", MaxIters: 15, Seed: systemSeed, SpeculativeTools: true,
			UnorderedWaves: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("call_1", "delete_all", `{}`),
					call("call_2", "probe", `{"q":"x"}`),
				}, AwaitTool: "probe", Usage: usage(20, 6)},
				{Content: "Probed; delete needs approval.", Usage: usage(40, 6)},
			},
			Tools: []toolSpec{
				{Name: "delete_all", Result: "deleted", RequiresConfirmation: true},
				{Name: "probe", Result: "ready"},
			},
			Inputs: []string{"probe, then wipe"},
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

// agentResilience records Phase 4c: LLM retry with backoff, tool chaining
// through <output_of:...> references and its system hint, partial-success
// (degraded) tool results, and a custom tool-error formatter.
func agentResilience() (any, error) {
	retry := func(n int) *retrySpec { return &retrySpec{MaxRetries: n, BaseDelayMs: 1} }
	twoTools := []toolSpec{
		{Name: "fetch_user", Result: `{"id":"abc123","name":"Jane","age":41}`},
		{Name: "fetch_orders", Result: "orders", Echo: true},
	}
	cases := []agentCase{
		{
			Name: "retry_recovers", MaxIters: 15, Seed: systemSeed, Retry: retry(2),
			Script: []turnSpec{{Error: "overloaded"}, {Content: "Recovered.", Usage: usage(10, 2)}},
			Inputs: []string{"hi"},
		},
		{
			Name: "retry_backoff_doubles", MaxIters: 15, Seed: systemSeed, Retry: retry(3),
			Script: []turnSpec{{Error: "e1"}, {Error: "e2"}, {Error: "e3"}, {Content: "Third time lucky."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "retry_exhausted", MaxIters: 15, Seed: systemSeed, Retry: retry(1),
			Script: []turnSpec{{Error: "boom1"}, {Error: "boom2"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "retry_skipped_after_partial_content", MaxIters: 15, Seed: systemSeed, Retry: retry(2),
			Script: []turnSpec{{Content: "Half an ans", Error: "connection reset"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "tool_chaining", MaxIters: 15, Seed: systemSeed, ChainingHint: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("t2", "fetch_orders", `{"user_id":<output_of:t1.id>,"user":"<output_of:t1>","age":<output_of:t1.age>,"missing":<output_of:t1.nope>}`),
					call("t1", "fetch_user", `{"id":1}`),
				}, Usage: usage(20, 9)},
				{Content: "Jane has orders.", Usage: usage(40, 4)},
			},
			Tools:  twoTools,
			Inputs: []string{"orders for user 1"},
		},
		{
			Name: "chaining_hint_without_system_prompt", MaxIters: 15, ChainingHint: true,
			Script: []turnSpec{{Content: "Hello."}},
			Tools:  twoTools,
			Inputs: []string{"hi"},
		},
		{
			Name: "chaining_hint_needs_two_tools", MaxIters: 15, Seed: systemSeed, ChainingHint: true,
			Script: []turnSpec{{Content: "Hello."}},
			Tools:  []toolSpec{{Name: "fetch_user", Result: "{}"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "chaining_unknown_reference", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("t1", "fetch_user", `{"id":1}`),
					call("t2", "fetch_orders", `{"user_id":<output_of:t9.id>}`),
				}},
				{Content: "t9 does not exist."},
			},
			Tools:  twoTools,
			Inputs: []string{"orders"},
		},
		{
			Name: "chaining_failed_dependency", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("t1", "fetch_user", `{"id":1}`),
					call("t2", "fetch_orders", `{"user_id":<output_of:t1.id>}`),
				}},
				{Content: "The lookup failed."},
			},
			Tools: []toolSpec{
				{Name: "fetch_user", Error: "user service down"},
				{Name: "fetch_orders", Result: "orders", Echo: true},
			},
			Inputs: []string{"orders"},
		},
		{
			Name: "degraded_tool", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "publish", `{"post":"hello"}`)}},
				{Content: "Published; the index needs a rebuild."},
			},
			Tools: []toolSpec{{Name: "publish", Result: "posted", Degraded: &degradedSpec{
				Reason: "search index update failed", Artifacts: []string{"post/42"}, Unreliable: []string{"search index"},
			}}},
			Inputs: []string{"publish hello"},
		},
		{
			Name: "degraded_then_failure", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "publish", `{"post":"hello"}`)}},
				{Error: "boom"},
			},
			Tools:  []toolSpec{{Name: "publish", Result: "posted", Degraded: &degradedSpec{Reason: "cache not warmed"}}},
			Inputs: []string{"publish hello"},
		},
		{
			Name: "custom_error_hint", MaxIters: 15, Seed: systemSeed, CustomErrorHint: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "write", `{"path":"/x"}`)}},
				{Content: "The disk is full."},
			},
			Tools:  []toolSpec{{Name: "write", Error: "disk full"}},
			Inputs: []string{"save it"},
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
