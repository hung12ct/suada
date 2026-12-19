package main

import "github.com/hung12ct/gopheragent/pkg/history"

// agentHITL records Phase 4g: the permission policy (deny over allow over
// confirm, globs on the arguments), the approval gate (approve, deny,
// timeout, unconfigured), identical gated calls in one wave asked once,
// deferred approvals answered by Resume, Continue, Regenerate, and plan
// mode with its gate.
//
// Every wave here holds one call the gate stops, or identical ones: Go
// asks from one goroutine per call, so two different gated calls in a
// wave would take the scripted answers in a random order.
func agentHITL() (any, error) {
	cases := append(permissionCases(), approvalCases()...)
	cases = append(cases, deferCases()...)
	cases = append(cases, controlCases()...)
	cases = append(cases, planCases()...)
	for i, c := range cases {
		rec, err := runAgentCase(c)
		if err != nil {
			return nil, err
		}
		cases[i] = rec
	}
	return cases, nil
}

// gated is a tool that always asks for approval.
var gated = toolSpec{Name: "delete", Result: "deleted", RequiresConfirmation: true}

func permissionCases() []agentCase {
	return []agentCase{
		{
			Name: "permission_deny_blocks_an_ungated_tool", MaxIters: 15, Seed: systemSeed,
			Permissions: &permissionSpec{Deny: []string{"lookup"}},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{Content: "I may not look that up."},
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "sunny"}},
			Inputs: []string{"weather?"},
		},
		{
			Name: "permission_allow_bypasses_confirmation", MaxIters: 15, Seed: systemSeed,
			Permissions: &permissionSpec{Allow: []string{`delete(*"tmp/*"*)`}},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "delete", `{"path":"tmp/a"}`)}},
				{Content: "Deleted."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"clean tmp"},
		},
		{
			Name: "permission_allow_misses_other_arguments", MaxIters: 15, Seed: systemSeed,
			Permissions: &permissionSpec{Allow: []string{`delete(*"tmp/*"*)`}},
			Approvals:   []string{"approve"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "delete", `{"path":"home/a"}`)}},
				{Content: "Deleted."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"clean home"},
		},
		{
			Name: "permission_confirm_escalates_an_ungated_tool", MaxIters: 15, Seed: systemSeed,
			Permissions: &permissionSpec{Confirm: []string{`write(*"/etc/*"*)`}},
			Approvals:   []string{"approve"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "write", `{"path":"/etc/hosts"}`)}},
				{ToolCalls: []toolCallRecord{call("c2", "write", `{"path":"/tmp/x"}`)}},
				{Content: "Written."},
			},
			Tools:  []toolSpec{{Name: "write", Result: "ok", Echo: true}},
			Inputs: []string{"write both"},
		},
		{
			Name: "permission_deny_wins_over_allow", MaxIters: 15, Seed: systemSeed,
			Permissions: &permissionSpec{Allow: []string{"shell"}, Deny: []string{`shell(*rm ?rf*)`}},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "shell", `{"cmd":"rm -rf /"}`)}},
				{ToolCalls: []toolCallRecord{call("c2", "shell", `{"cmd":"ls"}`)}},
				{Content: "Listed."},
			},
			Tools:  []toolSpec{{Name: "shell", Result: "files", Echo: true}},
			Inputs: []string{"tidy up"},
		},
		{
			Name: "permission_allow_wins_over_confirm", MaxIters: 15, Seed: systemSeed,
			Permissions: &permissionSpec{Allow: []string{`write(*"/tmp/*"*)`}, Confirm: []string{"write"}},
			Approvals:   []string{"deny"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "write", `{"path":"/tmp/x"}`)}},
				{ToolCalls: []toolCallRecord{call("c2", "write", `{"path":"/var/x"}`)}},
				{Content: "Half done."},
			},
			Tools:  []toolSpec{{Name: "write", Result: "ok", Echo: true}},
			Inputs: []string{"write both"},
		},
	}
}

func approvalCases() []agentCase {
	deleteA := call("c1", "delete", `{"path":"a"}`)
	return []agentCase{
		{
			Name: "approved_call_runs", MaxIters: 15, Seed: systemSeed,
			Approvals: []string{"approve"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "Deleted."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"delete a"},
		},
		{
			Name: "denied_call_reports_the_denial", MaxIters: 15, Seed: systemSeed,
			Approvals: []string{"deny"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "You declined."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"delete a"},
		},
		{
			Name: "unanswered_prompt_times_out", MaxIters: 15, Seed: systemSeed,
			Approvals: []string{"wait"}, ApprovalTimeoutMs: 50,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "The approval window closed."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"delete a"},
		},
		{
			Name: "no_approver_fails_closed", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "Approval is not wired up."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"delete a"},
		},
		{
			Name: "identical_gated_calls_are_asked_once", MaxIters: 15, Seed: systemSeed,
			Approvals: []string{"approve"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("c1", "delete", `{"path":"a","force":true}`),
					call("c2", "delete", `{ "force": true, "path": "a" }`),
				}},
				{Content: "Deleted once."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"delete a twice"},
		},
		{
			Name: "identical_gated_calls_share_a_denial", MaxIters: 15, Seed: systemSeed,
			Approvals: []string{"deny"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("c1", "delete", `{"path":"a"}`),
					call("c2", "delete", `{"path":"a"}`),
				}},
				{Content: "Declined."},
			},
			Tools:  []toolSpec{gated},
			Inputs: []string{"delete a twice"},
		},
	}
}

func deferCases() []agentCase {
	deleteA := call("c1", "delete", `{"path":"a"}`)
	return []agentCase{
		{
			Name: "deferred_approval_resumed_approved", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "Deleted."},
			},
			Tools: []toolSpec{gated},
			Actions: []actionSpec{
				{Kind: "run", Input: "delete a"},
				{Kind: "resume", Decisions: map[string]bool{"c1": true}},
			},
		},
		{
			Name: "deferred_approval_resumed_denied", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "You declined."},
			},
			Tools: []toolSpec{gated},
			Actions: []actionSpec{
				{Kind: "run", Input: "delete a"},
				{Kind: "resume", Decisions: map[string]bool{"c1": false}},
			},
		},
		{
			Name: "deferred_wave_waits_for_its_approval", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true, UnorderedWaves: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA, call("c2", "lookup", `{"q":"x"}`)}},
				{Content: "Done."},
			},
			Tools: []toolSpec{gated, {Name: "lookup", Result: "sunny"}},
			Actions: []actionSpec{
				{Kind: "run", Input: "delete a and look up x"},
				{Kind: "resume", Decisions: map[string]bool{"c1": true}},
			},
		},
		{
			Name: "deferred_call_holds_back_later_waves", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{
					call("c1", "delete", `{"path":"a"}`),
					call("c2", "lookup", `{"q":"<output_of:c1>"}`),
				}},
				{Content: "Done."},
			},
			Tools: []toolSpec{gated, {Name: "lookup", Result: "found", Echo: true}},
			Actions: []actionSpec{
				{Kind: "run", Input: "delete a then look it up"},
				{Kind: "resume", Decisions: map[string]bool{"c1": true}},
			},
		},
		{
			Name: "resume_without_a_decision_defers_again", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "Deleted."},
			},
			Tools: []toolSpec{gated},
			Actions: []actionSpec{
				{Kind: "run", Input: "delete a"},
				{Kind: "resume"},
				{Kind: "resume", Decisions: map[string]bool{"c1": true}},
			},
		},
		{
			Name: "resume_refuses_unknown_and_missing_approvals", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "Deleted."},
			},
			Tools: []toolSpec{gated},
			Actions: []actionSpec{
				{Kind: "resume"},
				{Kind: "run", Input: "delete a"},
				{Kind: "resume", Decisions: map[string]bool{"zz": true}},
				{Kind: "resume", Decisions: map[string]bool{"c1": true}},
				{Kind: "resume", Decisions: map[string]bool{"c1": true}},
			},
		},
		{
			Name: "new_run_seals_a_pending_approval", MaxIters: 15, Seed: systemSeed,
			DeferApprovals: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{deleteA}},
				{Content: "Never mind then."},
			},
			Tools: []toolSpec{gated},
			Actions: []actionSpec{
				{Kind: "run", Input: "delete a"},
				{Kind: "run", Input: "forget it"},
			},
		},
	}
}

func controlCases() []agentCase {
	lookup := []toolSpec{{Name: "lookup", Result: "sunny", Echo: true}}
	return []agentCase{
		{
			Name: "continue_after_the_iteration_cap", MaxIters: 2, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"a"}`)}},
				{ToolCalls: []toolCallRecord{call("c2", "lookup", `{"q":"b"}`)}},
				{Content: "Both sunny."},
			},
			Tools: lookup,
			Actions: []actionSpec{
				{Kind: "run", Input: "weather a and b?"},
				{Kind: "continue"},
			},
		},
		{
			Name: "continue_after_a_clean_answer_is_refused", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Content: "Hello."}},
			Actions: []actionSpec{
				{Kind: "continue"},
				{Kind: "run", Input: "hi"},
				{Kind: "continue"},
			},
		},
		{
			Name: "continue_seals_dangling_calls", MaxIters: 15,
			Seed: append(append([]history.Message(nil), systemSeed...),
				history.Message{Role: "user", Content: "weather?"},
				history.Message{Role: "assistant", ToolCalls: []history.ToolCall{{ID: "c1", Name: "lookup", Arguments: `{"q":"x"}`}}},
			),
			Script:  []turnSpec{{Content: "Let me answer anyway."}},
			Tools:   lookup,
			Actions: []actionSpec{{Kind: "continue"}},
		},
		{
			Name: "continue_answers_a_pending_user_message", MaxIters: 15,
			Seed: append(append([]history.Message(nil), systemSeed...),
				history.Message{Role: "user", Content: "hi"},
			),
			Script:  []turnSpec{{Content: "Hello."}},
			Actions: []actionSpec{{Kind: "continue"}},
		},
		{
			Name: "regenerate_replays_the_last_user_message", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{{Content: "Hello."}, {Content: "Hi there."}},
			Actions: []actionSpec{
				{Kind: "regenerate"},
				{Kind: "run", Input: "hi"},
				{Kind: "regenerate"},
			},
		},
		{
			Name: "regenerate_drops_the_whole_tool_turn", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{Content: "First."},
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{Content: "Sunny."},
				{Content: "Sunny, again."},
			},
			Tools: lookup,
			Actions: []actionSpec{
				{Kind: "run", Input: "hi"},
				{Kind: "run", Input: "weather?"},
				{Kind: "regenerate"},
			},
		},
	}
}

func planCases() []agentCase {
	exitPlan := func(id string) toolCallRecord {
		return call(id, "exit_plan_mode", `{"plan":"- Look up the weather\n- Answer"}`)
	}
	lookup := []toolSpec{{Name: "lookup", Result: "sunny", Echo: true}}
	return []agentCase{
		{
			Name: "plan_mode_blocks_tools_until_the_plan_is_approved", MaxIters: 15, Seed: systemSeed,
			PlanMode: true, PlanApprovals: []string{"approve"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"x"}`)}},
				{ToolCalls: []toolCallRecord{exitPlan("c2")}},
				{ToolCalls: []toolCallRecord{call("c3", "lookup", `{"q":"y"}`)}},
				{Content: "Sunny."},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "denied_plan_stays_in_plan_mode", MaxIters: 15, Seed: systemSeed,
			PlanMode: true, PlanApprovals: []string{"deny"},
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{exitPlan("c1")}},
				{Content: "I will revise the plan."},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "plan_without_an_approver_needs_action", MaxIters: 15, Seed: systemSeed,
			PlanMode: true,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{exitPlan("c1")}},
				{Content: "Waiting for approval."},
			},
			Tools:  lookup,
			Inputs: []string{"weather?"},
		},
		{
			Name: "plan_hint_joins_the_chaining_hint", MaxIters: 15, Seed: systemSeed,
			PlanMode: true, ChainingHint: true,
			Script: []turnSpec{{Content: "- Look up\n- Answer"}},
			Tools:  []toolSpec{{Name: "lookup", Result: "sunny"}, {Name: "convert", Result: "20C"}},
			Inputs: []string{"weather?"},
		},
		{
			Name: "plan_hint_without_a_system_prompt", MaxIters: 15,
			PlanMode: true,
			Script:   []turnSpec{{Content: "- Answer"}},
			Inputs:   []string{"hi"},
		},
	}
}
