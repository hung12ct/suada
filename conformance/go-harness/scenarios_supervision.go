package main

import (
	"fmt"
)

// searchCall is one turn that calls search with args.
func searchCall(id, args string) turnSpec {
	return turnSpec{ToolCalls: []toolCallRecord{call(id, "search", args)}}
}

// agentAntiLoop records Phase 4d's loop detector: the warning appended to
// a repeated call's result, the kill that ends the run, the same-result
// streak, a tool switch that resets the streak, and failing calls. Two
// deliberate departures are left to Rust tests: calls within one wave are
// one decision (Go counts each, in completion order), and a user message
// starts the streak over (Go seeds it from earlier turns).
func agentAntiLoop() (any, error) {
	search := []toolSpec{{Name: "search", Result: "nothing found"}}
	cases := []agentCase{
		{
			Name: "same_args_warns_then_kills", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				searchCall("c1", `{"q":"x"}`), searchCall("c2", `{"q":"x"}`), searchCall("c3", `{"q":"x"}`),
				searchCall("c4", `{"q":"x"}`), searchCall("c5", `{"q":"x"}`), {Content: "Never sent."},
			},
			Tools:  search,
			Inputs: []string{"find x"},
		},
		{
			Name: "same_result_warns", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				searchCall("c1", `{"q":"a"}`), searchCall("c2", `{"q":"b"}`), searchCall("c3", `{"q":"c"}`),
				searchCall("c4", `{"q":"d"}`), {Content: "Nothing matches."},
			},
			Tools:  search,
			Inputs: []string{"find anything"},
		},
		{
			Name: "tool_switch_resets_the_streak", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				searchCall("c1", `{"q":"x"}`), searchCall("c2", `{"q":"x"}`),
				{ToolCalls: []toolCallRecord{call("c3", "fetch", `{"id":1}`)}},
				searchCall("c4", `{"q":"x"}`), {Content: "Done."},
			},
			Tools:  append([]toolSpec{{Name: "fetch", Result: "page"}}, search...),
			Inputs: []string{"find x"},
		},
		{
			Name: "failing_calls_repeat", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				searchCall("c1", `{"q":"x"}`), searchCall("c2", `{"q":"x"}`), searchCall("c3", `{"q":"x"}`),
				{Content: "Search is down."},
			},
			Tools:  []toolSpec{{Name: "search", Error: "backend unavailable"}},
			Inputs: []string{"find x"},
		},
	}
	return recordCases(cases)
}

// agentReflect records Phase 4d's self-critique rounds: a revision
// adopted, a verbatim repeat (no change), a custom prompt, a failed round,
// rounds after a tool turn, and a scorer that keeps the best round (ties
// and regressions lose, an unranked answer loses, an unranked original
// lets any ranked revision win).
func agentReflect() (any, error) {
	cases := []agentCase{
		{
			Name: "reflect_revises", MaxIters: 15, Seed: systemSeed, Reflect: 1,
			Script: []turnSpec{{Content: "Paris is in Germany.", Usage: usage(10, 5)}, {Content: "  Paris is in France.\n"}},
			Inputs: []string{"where is Paris?"},
		},
		{
			Name: "reflect_repeat_keeps_the_answer", MaxIters: 15, Seed: systemSeed, Reflect: 2,
			Script: []turnSpec{{Content: "42."}, {Content: "42."}, {Content: ""}},
			Inputs: []string{"answer?"},
		},
		{
			Name: "reflect_custom_prompt", MaxIters: 15, Seed: systemSeed, Reflect: 1, ReflectPrompt: "Check every JOIN.",
			Script: []turnSpec{{Content: "SELECT 1"}, {Content: "SELECT 1 FROM t"}},
			Inputs: []string{"write sql"},
		},
		{
			Name: "reflect_error_keeps_the_draft", MaxIters: 15, Seed: systemSeed, Reflect: 2,
			Script: []turnSpec{{Content: "Draft."}, {Error: "overloaded"}},
			Inputs: []string{"hi"},
		},
		{
			Name: "reflect_after_tools", MaxIters: 15, Seed: systemSeed, Reflect: 1,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"weather"}`)}},
				{Content: "It is sunny."},
				{Content: "It is sunny and 21°C."},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "sunny, 21C"}},
			Inputs: []string{"weather?"},
		},
		{
			Name: "scorer_keeps_the_best_round", MaxIters: 15, Seed: systemSeed, Reflect: 3,
			Scores: map[string]float64{"Draft.": 5.5, "Worse.": 2.25, "Better.": 8.5, "Tied.": 8.5},
			Script: []turnSpec{{Content: "Draft."}, {Content: "Worse."}, {Content: "Better."}, {Content: "Tied."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "scorer_unranked_answers", MaxIters: 15, Seed: systemSeed, Reflect: 2,
			Scores: map[string]float64{"Ranked.": 0},
			Script: []turnSpec{{Content: "Draft."}, {Content: "Ranked."}, {Content: "Unranked."}},
			Inputs: []string{"hi"},
		},
	}
	return recordCases(cases)
}

// recordCases runs every case and returns what each one recorded.
func recordCases(cases []agentCase) (any, error) {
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
