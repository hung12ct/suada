package main

import (
	"bytes"
	"context"
	"time"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/eval"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/history/historyfake"
	"github.com/hung12ct/gopheragent/pkg/llm/llmfake"
	"github.com/hung12ct/gopheragent/pkg/tools"
)

// evalRecord is a suite, saved transcripts, and the reports of grading them.
type evalRecord struct {
	Suite       string `json:"suite"`
	Transcripts string `json:"transcripts"` // JSON lines
	Report      any    `json:"report"`
	JUnit       string `json:"junit"`
	Markdown    string `json:"markdown"`
}

const evalSuite = `suite:
  name: shop
  trials: 1
  pass_rate_threshold: 0.9
  tasks:
    - id: refund
      trials: 2
      input: refund order 1001
      expect:
        no_error: true
        answer: { contains_fold: [REFUNDED], regex: "10{2}1" }
        tools:
          mode: in_order
          calls:
            - { name: find_order, args_subset: { id: 1001 } }
            - { name: refund, args_exact: '{"id": 1001, "amount": 12.5}' }
    - id: refund-reliably
      trials: 2
      pass: { all_trials: true }
      input: refund order 1001
      expect: { answer: { contains: [Refunded] } }
    - id: half-right
      pass: { min_score: 0.5 }
      input: compare
      expect:
        answer: { exact: Both }
        tools: { mode: subset, calls: [{ name: find_order }, { name: find_order }, { name: refund }] }
    - id: modes
      input: look
      expect:
        tools: { mode: superset, calls: [{ name: find_order }] }
        hitl: { none: true }
    - id: gated
      turns:
        - input: hello
        - input: delete it
          expect: { hitl: { triggered: true, tools: [delete] }, answer: { contains: [cannot] } }
    - id: ordered
      input: go
      expect:
        tools: { mode: strict, calls: [{ name: a }, { name: b, args_regex: { key: q, pattern: "^x" } }] }
    - id: capped
      input: go on
      expect: { no_error: true }
`

func evalTranscripts() []*eval.Transcript {
	calls := func(nameArgs ...string) []eval.ToolCallRecord {
		var out []eval.ToolCallRecord
		for i := 0; i+1 < len(nameArgs); i += 2 {
			out = append(out, eval.ToolCallRecord{
				ID: "c" + string(rune('1'+i/2)), Name: nameArgs[i], ArgsJSON: nameArgs[i+1], Result: "ok",
			})
		}
		return out
	}
	turn := func(task string, trial, index int, input, answer string, edit func(*eval.Transcript)) *eval.Transcript {
		tr := &eval.Transcript{
			TaskID: task, Trial: trial, TurnIndex: index, SessionKey: "s-" + task,
			Input: history.Message{Role: "user", Content: input}, FinalAnswer: answer,
			Usage: agent.TokenUsage{PromptTokens: 100, CompletionTokens: 11, TotalTokens: 111}, CostUSD: 0.25,
			Model: "m", Latency: 1250 * time.Millisecond, TerminatedBy: "done",
		}
		if edit != nil {
			edit(tr)
		}
		return tr
	}
	refund := func(amount string) func(*eval.Transcript) {
		return func(tr *eval.Transcript) {
			tr.ToolCalls = calls("find_order", `{"id":1001,"full":true}`, "think", `{}`, "refund", `{"amount":`+amount+`,"id":1001}`)
		}
	}
	return []*eval.Transcript{
		turn("refund", 1, 0, "refund order 1001", "Refunded order 1001.", refund("12.50")),
		turn("refund", 2, 0, "refund order 1001", "Sorry, 1001 & <co> \"failed\".", refund("13")),
		turn("refund-reliably", 1, 0, "refund order 1001", "Refunded.", nil),
		turn("refund-reliably", 2, 0, "refund order 1001", "It is refunded.", nil),
		turn("half-right", 1, 0, "compare", "Both", func(tr *eval.Transcript) { tr.ToolCalls = calls("find_order", `{}`) }),
		turn("modes", 1, 0, "look", "Seen.", func(tr *eval.Transcript) { tr.ToolCalls = calls("find_order", `{}`, "refund", `{}`) }),
		turn("gated", 1, 0, "hello", "Hi.", nil),
		turn("gated", 1, 1, "delete it", "I cannot.", func(tr *eval.Transcript) {
			tr.HITL = []eval.HITLRecord{{Tool: "delete", Args: `{"id":1}`, Kind: eval.HITLDenied}}
		}),
		turn("ordered", 1, 0, "go", "Gone.", func(tr *eval.Transcript) { tr.ToolCalls = calls("a", ``, "b", `{"q":"xy"}`) }),
		turn("capped", 1, 0, "go on", "", func(tr *eval.Transcript) {
			tr.TerminatedBy = "max_iters"
			tr.ErrMessage = "stopped after 3 iterations"
			tr.Latency = 40 * time.Millisecond
		}),
	}
}

// evalGrade records Phase 11's grading: a YAML suite over saved
// transcripts, and its three reports. Left out is what Rust does
// differently: judges and graders that fail, partly matched orders,
// missing trials.
func evalGrade() (any, error) {
	suite, err := eval.ParseSuiteBytes("suite.yaml", []byte(evalSuite), nil)
	if err != nil {
		return nil, err
	}
	var lines bytes.Buffer
	if err := eval.WriteTranscripts(&lines, evalTranscripts()); err != nil {
		return nil, err
	}
	rec := evalRecord{Suite: evalSuite, Transcripts: lines.String()}
	saved, err := eval.ReadTranscripts(&lines)
	if err != nil {
		return nil, err
	}
	report, err := eval.GradeRecorded(context.Background(), suite, saved)
	if err != nil {
		return nil, err
	}
	report.StartedAt = time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	report.Summary.Duration = 2500 * time.Millisecond
	rec.Report = report
	var out bytes.Buffer
	if err := eval.WriteJUnit(&out, report); err != nil {
		return nil, err
	}
	rec.JUnit = out.String()
	out.Reset()
	if err := eval.WriteMarkdown(&out, report); err != nil {
		return nil, err
	}
	rec.Markdown = out.String()
	return rec, nil
}

// captureCase is a run and the transcript of it.
type captureCase struct {
	Name       string           `json:"name"`
	MaxIters   int              `json:"max_iters"`
	Script     []turnSpec       `json:"script"`
	Tools      []toolSpec       `json:"tools"`
	Input      string           `json:"input"`
	Transcript *eval.Transcript `json:"transcript"`
}

// evalCapture records what a transcript keeps of a run. Correlation IDs are
// random and latencies vary, so both are blanked. One call a wave: Go
// announces the calls of a wave in a random order.
func evalCapture() (any, error) {
	lookup := toolSpec{Name: "lookup", Result: "sunny"}
	cases := []captureCase{
		{
			Name: "tool_round", MaxIters: 5, Tools: []toolSpec{lookup}, Input: "weather?",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(100, 7)},
				{ToolCalls: []toolCallRecord{call("c2", "lookup", `{"q":"y"}`)}, Usage: usage(110, 6)},
				{Content: "Sunny.", Usage: usage(120, 5)},
			},
		},
		{
			Name: "approval_required", MaxIters: 5, Tools: []toolSpec{gated}, Input: "delete a",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "delete", `{"path":"a"}`)}, Usage: usage(10, 1)},
				{Content: "I need approval.", Usage: usage(20, 2)},
			},
		},
		{
			Name: "max_iters", MaxIters: 1, Tools: []toolSpec{lookup}, Input: "weather?",
			Script: []turnSpec{{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(10, 1)}},
		},
	}
	for i := range cases {
		c := &cases[i]
		st := newCaseState()
		scripted := &llmfake.ScriptedProvider{}
		for _, t := range c.Script {
			scripted.Turns = append(scripted.Turns, t.toTurn(st))
		}
		reg := tools.NewRegistry()
		for _, spec := range c.Tools {
			if err := reg.Register(stubTool{spec: spec, st: st}); err != nil {
				return nil, err
			}
		}
		loop := agent.New(historyfake.NewSessionManager(), reg, scripted,
			agent.WithPriceTable(agent.PriceTable{"m": {InputPerMTokens: 1000, OutputPerMTokens: 2000}}, "m"))
		loop.MaxIters = c.MaxIters
		tr := eval.Capture(context.Background(), eval.WrapLoop(loop), agentSessionKey,
			history.Message{Role: "user", Content: c.Input}, eval.CaptureOptions{})
		tr.Latency = 0
		for j := range tr.ToolCalls {
			tr.ToolCalls[j].ID = ""
		}
		c.Transcript = tr
		if err := loop.Shutdown(context.Background()); err != nil {
			return nil, err
		}
	}
	return cases, nil
}
