package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/history/historyfake"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/builtin"
)

// workerSpec is one sub-agent: what its model replies and the tools it
// has. Worker, if set, is a sub-agent of its own. The calling agent reaches
// it as call_sub_agent; Name is the agent_name its calls pass.
type workerSpec struct {
	Name   string      `json:"name"`
	Script []turnSpec  `json:"script"`
	Tools  []toolSpec  `json:"tools,omitempty"`
	Worker *workerSpec `json:"worker,omitempty"`
	// Requests is every message list its model was sent.
	Requests [][]history.Message `json:"requests"`
}

// workerCase is one run of an agent with a sub-agent.
type workerCase struct {
	Name              string              `json:"name"`
	Script            []turnSpec          `json:"script"`
	Tools             []toolSpec          `json:"tools,omitempty"`
	Worker            *workerSpec         `json:"worker"`
	DynamicContext    string              `json:"dynamic_context,omitempty"`
	HideThoughts      bool                `json:"hide_thoughts,omitempty"`
	Approvals         []string            `json:"approvals,omitempty"`
	ApprovalTimeoutMs int                 `json:"approval_timeout_ms,omitempty"`
	Input             string              `json:"input"`
	Events            []json.RawMessage   `json:"events"`
	Asked             []askRecord         `json:"asked,omitempty"`
	Requests          [][]history.Message `json:"requests"`
	History           []history.Message   `json:"history"`
}

// delegate is a call of the sub-agent name.
func delegate(id, name, task string) toolCallRecord {
	args, _ := json.Marshal(builtin.SubAgentInput{TaskDescription: task, AgentName: name})
	return call(id, "call_sub_agent", string(args))
}

// agentSubagents records the sub-agent tool: forwarded events and their
// tags, the worker's requests, its report, its failure, the approvals it
// inherits, the caller's dynamic context, and a worker of a worker.
func agentSubagents() (any, error) {
	lookup := toolSpec{Name: "lookup", Result: "42"}
	cases := []workerCase{
		{
			Name: "events_are_forwarded_and_the_answer_is_reported",
			Script: []turnSpec{
				{Content: "Delegating.", ToolCalls: []toolCallRecord{delegate("c1", "researcher", "find x")}, Usage: usage(10, 2)},
				{Content: "x is 42."},
			},
			Worker: &workerSpec{Name: "researcher", Tools: []toolSpec{lookup}, Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("w1", "lookup", `{"q":"x"}`)}, Usage: usage(5, 1)},
				{Content: "Found 42."},
			}},
			Input: "what is x?",
		},
		{
			Name:         "the_callers_hidden_thoughts_include_the_workers",
			HideThoughts: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "researcher", "find x")}},
				{Content: "Nothing."},
			},
			Worker: &workerSpec{Name: "researcher", Script: []turnSpec{{Content: "No idea."}}},
			Input:  "what is x?",
		},
		{
			Name: "a_worker_failure_is_the_tools_error",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "researcher", "find x")}},
				{Content: "The worker failed."},
			},
			Worker: &workerSpec{Name: "researcher", Script: []turnSpec{{Error: "model is down"}}},
			Input:  "what is x?",
		},
		{
			Name: "a_nested_worker_names_every_hop",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "lead", "plan it")}},
				{Content: "Done."},
			},
			Worker: &workerSpec{
				Name: "lead",
				Script: []turnSpec{
					{ToolCalls: []toolCallRecord{delegate("w1", "junior", "do it")}},
					{Content: "The junior did it."},
				},
				Worker: &workerSpec{Name: "junior", Script: []turnSpec{{Content: "I did it."}}},
			},
			Input: "get it done",
		},
		{
			Name:      "an_approved_worker_call_runs",
			Approvals: []string{"approve"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "cleaner", "delete a")}},
				{Content: "Deleted."},
			},
			Worker: &workerSpec{Name: "cleaner", Tools: []toolSpec{gated}, Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("w1", "delete", `{"path":"a"}`)}},
				{Content: "Deleted a."},
			}},
			Input: "clean up",
		},
		{
			Name:      "a_denied_worker_call_is_named_in_the_report",
			Approvals: []string{"deny"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "cleaner", "delete a")}},
				{Content: "You declined."},
			},
			Worker: &workerSpec{Name: "cleaner", Tools: []toolSpec{gated}, Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("w1", "delete", `{"path":"a"}`)}},
				{Content: "I could not delete a."},
			}},
			Input: "clean up",
		},
		{
			Name:      "an_expired_prompt_is_named_in_the_report",
			Approvals: []string{"wait"}, ApprovalTimeoutMs: 50,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "cleaner", "delete a")}},
				{Content: "Nobody answered."},
			},
			Worker: &workerSpec{Name: "cleaner", Tools: []toolSpec{gated}, Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("w1", "delete", `{"path":"a"}`)}},
				{Content: "I could not delete a."},
			}},
			Input: "clean up",
		},
		{
			Name:           "the_callers_dynamic_context_reaches_the_worker",
			DynamicContext: "It is noon.",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{delegate("c1", "researcher", "tell the time")}},
				{Content: "Noon."},
			},
			Worker: &workerSpec{Name: "researcher", Script: []turnSpec{{Content: "It is noon."}}},
			Input:  "what time is it?",
		},
	}
	for i := range cases {
		if err := runWorkerCase(&cases[i]); err != nil {
			return nil, fmt.Errorf("%s: %w", cases[i].Name, err)
		}
	}
	return cases, nil
}

// scripted is a model that plays script and records its requests.
func scripted(script []turnSpec, st *caseState) *recordingProvider {
	p := &llmfake.ScriptedProvider{}
	for _, t := range script {
		p.Turns = append(p.Turns, t.toTurn(st))
	}
	return &recordingProvider{inner: p}
}

// registryWith holds the stubs and, if w is set, the sub-agent tool that
// runs it. models collects each worker's model.
func registryWith(specs []toolSpec, w *workerSpec, st *caseState, models map[*workerSpec]*recordingProvider) (*tools.Registry, error) {
	reg := tools.NewRegistry()
	for _, spec := range specs {
		if err := reg.Register(stubTool{spec: spec, st: st}); err != nil {
			return nil, err
		}
	}
	if w == nil {
		return reg, nil
	}
	inner, err := registryWith(w.Tools, w.Worker, st, models)
	if err != nil {
		return nil, err
	}
	models[w] = scripted(w.Script, st)
	return reg, reg.Register(builtin.NewCallSubAgentTool(historyfake.NewSessionManager(), inner, models[w]))
}

func runWorkerCase(c *workerCase) error {
	st := newCaseState()
	models := map[*workerSpec]*recordingProvider{}
	reg, err := registryWith(c.Tools, c.Worker, st, models)
	if err != nil {
		return err
	}
	llm := scripted(c.Script, st)
	sessions := historyfake.NewSessionManager()
	sessions.Seed(agentSessionKey, systemSeed)
	loop := agent.NewAgentLoop(sessions, reg, llm)
	loop.AutoCacheSystem = false
	loop.DisableToolChainingHint = true
	loop.EmitThoughts = !c.HideThoughts
	if c.DynamicContext != "" {
		loop.DynamicContext = dynamicContext(c.DynamicContext)
	}
	asked, err := installApprovals(loop, agentCase{Approvals: c.Approvals, ApprovalTimeoutMs: c.ApprovalTimeoutMs})
	if err != nil {
		return err
	}

	var events []json.RawMessage
	for ev := range loop.RunText(context.Background(), agentSessionKey, c.Input) {
		raw, err := json.Marshal(ev)
		if err != nil {
			return err
		}
		events = append(events, raw)
	}
	c.Asked = asked.take()
	ids := &idLabels{}
	if c.Events, err = relabel(ids, terminalLast(events)); err != nil {
		return err
	}
	if c.Requests, err = relabel(ids, llm.take()); err != nil {
		return err
	}
	for w, model := range models {
		if w.Requests, err = relabel(ids, model.take()); err != nil {
			return err
		}
	}
	msgs, err := sessions.History(context.Background(), agentSessionKey)
	if err != nil {
		return err
	}
	c.History, err = relabel(ids, msgs)
	return err
}

// idLabels renames what differs on each run: correlation IDs, to the order
// they first appear in, and worker session keys, which all become the same.
type idLabels struct{ seen []string }

var (
	correlationID = regexp.MustCompile(`"(id|tool_call_id|correlation_id)":"([0-9a-f]{8}-[0-9a-f-]{27}|[0-9a-f]{16,32})"`)
	workerKey     = regexp.MustCompile(`subagent-[a-z]+-\d+`)
)

func (l *idLabels) apply(text string) string {
	text = workerKey.ReplaceAllString(text, "WORKER")
	return correlationID.ReplaceAllStringFunc(text, func(m string) string {
		parts := correlationID.FindStringSubmatch(m)
		at := slices.Index(l.seen, parts[2])
		if at < 0 {
			at = len(l.seen)
			l.seen = append(l.seen, parts[2])
		}
		return fmt.Sprintf(`"%s":"corr-%d"`, parts[1], at+1)
	})
}

func relabel[T any](l *idLabels, v T) (T, error) {
	var out T
	raw, err := json.Marshal(v)
	if err != nil {
		return out, err
	}
	err = json.Unmarshal([]byte(l.apply(string(raw))), &out)
	return out, err
}

// taskStep is one call of a background-task or task-list tool, made from
// Session, and what it returned. "TASK-n" in Args and Result is the ID of
// the nth task started. The step "settle" calls nothing: it waits until no
// task runs.
type taskStep struct {
	Session string `json:"session"`
	Tool    string `json:"tool"`
	Args    string `json:"args,omitempty"`
	Result  string `json:"result,omitempty"`
	Error   string `json:"error,omitempty"`
	// Events is what the call put on the stream.
	Events []json.RawMessage `json:"events,omitempty"`
}

// asyncCase is a sequence of calls over one manager whose workers all play
// Script; a worker's "hold" tool runs until its task is cancelled.
type asyncCase struct {
	Name   string                       `json:"name"`
	Seed   map[string]history.AsyncTask `json:"seed,omitempty"`
	Script []turnSpec                   `json:"script"`
	Steps  []taskStep                   `json:"steps"`
	// Opening is the worker's first request; absent from a case that cancels
	// a running worker, which may or may not have sent one by then.
	Opening []history.Message `json:"opening,omitempty"`
}

// holdTool runs until its call is cancelled.
type holdTool struct{}

func (holdTool) Descriptor() tools.ToolDescriptor {
	return tools.ToolDescriptor{Name: "hold", Description: "holds", Parameters: tools.ToolSchema{Type: "object"}}
}

func (holdTool) Execute(ctx context.Context, _ string) (tools.Result, error) {
	<-ctx.Done()
	return tools.Result{}, ctx.Err()
}

const startReport = `{"task_description":"write the report","agent_name":"writer"}`

// agentAsyncTasks records the five background-task tools.
func agentAsyncTasks() (any, error) {
	byID := `{"task_id":"TASK-1"}`
	hold := []turnSpec{{ToolCalls: []toolCallRecord{call("w1", "hold", `{}`)}}}
	cases := []asyncCase{
		{
			Name:   "a_finished_task_reports_its_result",
			Script: []turnSpec{{Content: "The report."}},
			Steps: []taskStep{
				{Tool: "list_async_tasks", Args: `{}`},
				{Tool: "start_async_task", Args: startReport},
				{Tool: "settle"},
				{Tool: "check_async_task", Args: byID},
				{Tool: "list_async_tasks", Args: `{}`},
				{Tool: "cancel_async_task", Args: byID},
				{Session: "s-2", Tool: "check_async_task", Args: byID},
			},
		},
		{
			Name:   "a_running_task_is_steered_and_cancelled",
			Script: hold,
			Steps: []taskStep{
				{Tool: "start_async_task", Args: startReport},
				{Tool: "check_async_task", Args: byID},
				{Tool: "list_async_tasks", Args: `{}`},
				{Tool: "update_async_task", Args: `{"task_id":"TASK-1","instruction":"be brief"}`},
				{Tool: "cancel_async_task", Args: byID},
				{Tool: "settle"},
				{Tool: "check_async_task", Args: byID},
			},
		},
		{
			Name:   "a_failed_task_reports_its_error",
			Script: []turnSpec{{Error: "model is down"}},
			Steps: []taskStep{
				{Tool: "start_async_task", Args: startReport},
				{Tool: "settle"},
				{Tool: "check_async_task", Args: byID},
			},
		},
		{
			Name: "a_task_lost_with_its_process_is_interrupted",
			Seed: map[string]history.AsyncTask{
				"old-1": {TaskID: "old-1", AgentName: "writer", Status: "running"},
			},
			Steps: []taskStep{
				{Tool: "check_async_task", Args: `{"task_id":"old-1"}`},
				{Tool: "list_async_tasks", Args: `{}`},
				{Tool: "update_async_task", Args: `{"task_id":"old-1","instruction":"go on"}`},
			},
		},
	}
	for i := range cases {
		if err := runAsyncCase(&cases[i]); err != nil {
			return nil, fmt.Errorf("%s: %w", cases[i].Name, err)
		}
	}
	return cases, nil
}

func runAsyncCase(c *asyncCase) error {
	sessions := historyfake.NewSessionManager()
	ctx := context.Background()
	if c.Seed != nil {
		if err := sessions.SaveAsyncTasks(ctx, agentSessionKey, c.Seed); err != nil {
			return err
		}
	}
	inner := tools.NewRegistry()
	if err := inner.Register(holdTool{}); err != nil {
		return err
	}
	model := scripted(c.Script, newCaseState())
	manager := agent.NewAsyncTaskManager(sessions, inner, model)
	reg := tools.NewRegistry()
	for _, t := range []tools.Tool{
		builtin.NewStartAsyncTaskTool(manager), builtin.NewCheckAsyncTaskTool(manager),
		builtin.NewUpdateAsyncTaskTool(manager), builtin.NewCancelAsyncTaskTool(manager),
		builtin.NewListAsyncTasksTool(manager),
	} {
		if err := reg.Register(t); err != nil {
			return err
		}
	}

	var started []string
	label := func(text string) string {
		for i, id := range started {
			text = strings.ReplaceAll(text, id, fmt.Sprintf("TASK-%d", i+1))
		}
		return text
	}
	for i := range c.Steps {
		step := &c.Steps[i]
		if step.Session == "" {
			step.Session = agentSessionKey
		}
		if step.Tool == "settle" {
			if err := settle(ctx, sessions); err != nil {
				return err
			}
			continue
		}
		args := step.Args
		for i, id := range started {
			args = strings.ReplaceAll(args, fmt.Sprintf("TASK-%d", i+1), id)
		}
		if err := callTool(ctx, reg, step, args); err != nil {
			return err
		}
		if _, id, ok := strings.Cut(step.Result, "started. task_id: "); ok {
			started = append(started, id)
		}
		step.Result, step.Error = label(step.Result), label(step.Error)
	}
	raced := slices.ContainsFunc(c.Steps, func(s taskStep) bool {
		return strings.HasSuffix(s.Result, "has been cancelled.")
	})
	if sent := model.take(); len(sent) > 0 && !raced {
		c.Opening = sent[0]
	}
	return nil
}

// settle waits until the session's tasks have their final record: a
// cancelled one is marked first and gets its result when its worker stops.
func settle(ctx context.Context, sessions *historyfake.SessionManager) error {
	deadline := time.Now().Add(syncTimeout)
	for time.Now().Before(deadline) {
		tasks, err := sessions.AsyncTasks(ctx, agentSessionKey)
		if err != nil {
			return err
		}
		settled := true
		for _, t := range tasks {
			settled = settled && t.Status != "running" && t.Result != ""
		}
		if settled {
			// The worker drops its handle just after the record.
			time.Sleep(20 * time.Millisecond)
			return nil
		}
		time.Sleep(time.Millisecond)
	}
	return errors.New("tasks did not settle")
}

// callTool runs step as the loop would, recording what it emitted.
func callTool(ctx context.Context, reg *tools.Registry, step *taskStep, args string) error {
	tool, ok := reg.Get(step.Tool)
	if !ok {
		return fmt.Errorf("no tool %s", step.Tool)
	}
	ctx = agent.WithSessionKey(ctx, step.Session)
	ctx = agent.WithSubAgentEmitter(ctx, func(ev agent.StreamEvent) {
		if raw, err := json.Marshal(ev); err == nil {
			step.Events = append(step.Events, raw)
		}
	})
	res, err := tool.Execute(ctx, args)
	if err != nil {
		step.Error = err.Error()
		return nil
	}
	step.Result = res.Text
	return nil
}

var taskTimes = regexp.MustCompile(`,"(created|updated)_at":"[^"]*"`)

// toolsTaskList records the task-list tools. Go's timestamps are left out:
// Rust does not keep them.
func toolsTaskList() (any, error) {
	steps := []taskStep{
		{Tool: "list_tasks", Args: `{}`},
		{Tool: "create_task", Args: `{"title":" Write tests ","notes":"all of them"}`},
		{Tool: "create_task", Args: `{"title":"Ship it"}`},
		{Tool: "create_task", Args: `{"title":"  "}`},
		{Tool: "update_task", Args: `{"id":"t1","status":"in_progress"}`},
		{Tool: "update_task", Args: `{"id":"t1","status":"completed","notes":"done early"}`},
		{Tool: "update_task", Args: `{"id":"t9","status":"completed"}`},
		{Tool: "list_tasks", Args: `{}`},
		{Session: "s-2", Tool: "list_tasks", Args: `{}`},
		{Session: "s-2", Tool: "create_task", Args: `{"title":"Other session"}`},
	}
	reg := tools.NewRegistry()
	if err := builtin.RegisterTaskTools(reg, builtin.NewInMemoryTaskStore()); err != nil {
		return nil, err
	}
	for i := range steps {
		if steps[i].Session == "" {
			steps[i].Session = agentSessionKey
		}
		if err := callTool(context.Background(), reg, &steps[i], steps[i].Args); err != nil {
			return nil, err
		}
		steps[i].Result = taskTimes.ReplaceAllString(steps[i].Result, "")
	}
	return steps, nil
}
