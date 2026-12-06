package main

import (
	"fmt"

	"github.com/hung12ct/gopheragent/pkg/agent"
)

// billed is usage whose provider reported what it charged.
func billed(prompt, completion int, usd float64) *agent.TokenUsage {
	u := usage(prompt, completion)
	u.CostUSD = usd
	return u
}

// sonnet prices the cost cases: $3 in, $15 out per million tokens.
var sonnet = &pricingSpec{Model: "sonnet", Input: 3, Output: 15}

// agentBudget records Phase 4f: the run-cost rollup on every terminal path
// (table estimates, provider-billed calls, both mixed, a negative charge),
// the token budget's guard, and the thinking budget on each request.
func agentBudget() (any, error) {
	lookup := []toolSpec{{Name: "lookup", Result: "sunny"}}
	cases := []agentCase{
		{
			Name: "price_table_tool_round", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(1000, 100)},
				{Content: "Sunny.", Usage: usage(1500, 200)},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "provider_cost_without_table", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Content: "Hi.", Usage: billed(40, 10, 0.004)}},
			Inputs: []string{"hi"},
		},
		{
			Name: "billed_and_estimated_calls_mix", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: billed(1000, 100, 0.01)},
				{Content: "Sunny.", Usage: usage(1500, 200)},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "negative_charge_is_estimated", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{{Content: "Hi.", Usage: billed(2000, 100, -0.5)}},
			Inputs: []string{"hi"},
		},
		{
			Name: "no_usage_no_cost_event", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{{Content: "Hi."}},
			Inputs: []string{"hi"},
		},
		{
			Name: "no_table_no_charge_no_cost_event", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Content: "Hi.", Usage: usage(40, 10)}},
			Inputs: []string{"hi"},
		},
		{
			Name: "cost_reported_at_the_iteration_cap", MaxIters: 2, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(1000, 100)},
				{ToolCalls: []toolCallRecord{call("c2", "lookup", `{"q":"y"}`)}, Usage: usage(1200, 100)},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "cost_reported_on_a_failed_call", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(1000, 100)},
				{Error: "overloaded"},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "cost_after_a_degraded_tool_on_failure", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "publish", `{}`)}, Usage: usage(1000, 100)},
				{Error: "overloaded"},
			},
			Tools:  []toolSpec{{Name: "publish", Result: "posted", Degraded: &degradedSpec{Reason: "index not updated"}}},
			Inputs: []string{"publish it"},
		},
		{
			Name: "cost_spans_an_unknown_tool", MaxIters: 15, Seed: systemSeed, Pricing: sonnet,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "missing", `{}`)}, Usage: usage(1000, 100)},
				{Content: "Sorry.", Usage: usage(1200, 50)},
			},
			Tools:  lookup,
			Inputs: []string{"do it"},
		},
		{
			Name: "token_budget_under_the_limit", MaxIters: 15, Seed: systemSeed, TokenBudget: 1000,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(300, 20)},
				{Content: "Sunny.", Usage: usage(400, 30)},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "token_budget_stops_the_next_call", MaxIters: 15, Seed: systemSeed, TokenBudget: 100,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}, Usage: usage(90, 20)},
				{Content: "never sent"},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "thinking_budget_rides_every_call", MaxIters: 15, Seed: systemSeed, ThinkingBudget: 2048,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{Content: "Sunny."},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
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
