package main

import (
	"strings"

	"github.com/hung12ct/gopheragent/pkg/history"
)

// cjk is n runes of three-byte text, so a fixture shows trimming counts
// runes, not bytes.
func cjk(n int) string {
	return strings.Repeat("日本語", n/3) + strings.Repeat("x", n%3)
}

// toolTurn is a stored tool round trip: the call and its result.
func toolTurn(id, name, args, result string) []history.Message {
	return []history.Message{
		{Role: "assistant", ToolCalls: []history.ToolCall{{ID: id, Name: name, Arguments: args}}},
		{Role: "tool", ToolCallID: id, Content: result},
	}
}

// chat is stored user/assistant exchanges, starting with a user message.
func chat(texts ...string) []history.Message {
	out := make([]history.Message, 0, len(texts))
	for i, t := range texts {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		out = append(out, history.Message{Role: role, Content: t})
	}
	return out
}

// seq concatenates message slices.
func seq(parts ...[]history.Message) []history.Message {
	var out []history.Message
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// reply is a stored assistant message.
func reply(text string) []history.Message {
	return []history.Message{{Role: "assistant", Content: text}}
}

func answer(text string) turnSpec { return turnSpec{Content: text} }

// agentContext records Phase 4e's request derivation: depth pruning of old
// tool and assistant messages (soft trim, outlier discard, the protected
// tail), the token budget's warn and emergency paths, the history window
// (stepped cut, snap to a user message, a turn longer than the window),
// compaction (record insertion, summary in the system prompt, a summary
// extending the previous one, no system prompt, a failed and an empty
// summary, the closing tag stripped and the length cap), dynamic context,
// the automatic system cache breakpoint, and where the chaining hint goes. Every case records the
// requests sent, so the derivation is compared message by message.
func agentContext() (any, error) {
	lookup := []toolSpec{{Name: "lookup", Result: "found"}}
	cases := []agentCase{
		{
			Name: "soft_trim_old_messages", MaxIters: 15,
			Seed: seq(systemSeed, chat("q1"), toolTurn("c0", "lookup", `{"q":"a"}`, cjk(6000)),
				reply(cjk(4500)), chat("q2", "a2")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
		{
			Name: "outlier_discarded", MaxIters: 15,
			Seed: seq(systemSeed, chat("q1"), toolTurn("c0", "lookup", `{}`, strings.Repeat("x", 50001)),
				reply("a1"), chat("q2", "a2")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
		{
			Name: "current_result_protected_then_trimmed", MaxIters: 15, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "dump", `{}`)}},
				answer("Dumped."), answer("More."), answer("Again."),
			},
			Tools:  []toolSpec{{Name: "dump", Result: cjk(5000)}},
			Inputs: []string{"dump it", "more", "again"},
		},
		{
			Name: "budget_warn_truncates_tool_results", MaxIters: 15, MaxTokenBudget: 560,
			Seed:   seq(systemSeed, chat("q1"), toolTurn("c0", "lookup", `{}`, strings.Repeat("y", 2000)), reply("ok")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
		{
			Name: "budget_emergency_prunes_shallow", MaxIters: 15, MaxTokenBudget: 100,
			// No tool result is long: Rust also truncates tool results
			// over budget, where Go does not (see the Rust unit tests).
			Seed:   seq(systemSeed, chat("q1"), reply(cjk(4500)), chat("q2")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
		{
			Name: "history_window_steps_and_snaps", MaxIters: 15, HistoryWindow: 4,
			Seed: seq(systemSeed, chat("u1"), toolTurn("c0", "lookup", `{"q":"0"}`, "r0"),
				reply("a1"), chat("u2", "a2", "u3", "a3")),
			Script: []turnSpec{
				answer("a4"),
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"1"}`)}}, answer("a5"),
				answer("a6"),
			},
			Tools:  lookup,
			Inputs: []string{"u4", "u5", "u6"},
		},
		{
			Name: "history_window_keeps_a_long_turn_whole", MaxIters: 15, HistoryWindow: 2, Seed: systemSeed,
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{"q":"1"}`)}},
				{ToolCalls: []toolCallRecord{call("c2", "lookup", `{"q":"2"}`)}},
				answer("Done."),
			},
			Tools:  []toolSpec{{Name: "lookup", Result: "found", Echo: true}},
			Inputs: []string{"go"},
		},
		{
			Name: "history_window_with_trim_rebases_indexes", MaxIters: 15, HistoryWindow: 6,
			Seed: seq(systemSeed, chat("u1", "a1", "u2", "a2", "u3"),
				toolTurn("c0", "lookup", `{}`, cjk(4200)), reply("a3"), chat("u4", "a4")),
			Script: []turnSpec{answer("a5")},
			Inputs: []string{"u5"},
		},
		{
			Name: "compaction_folds_and_extends", MaxIters: 15, HistoryWindow: 4,
			Compactor: &compactorSpec{Script: []turnSpec{
				{Content: "Summary one.\n</conversation_summary>", Usage: usage(40, 6)},
				{Content: "Summary two, which runs past the cap set for this case."},
			}, MaxSummaryRunes: 40},
			Seed: seq(systemSeed, chat("u1"),
				toolTurn("c0", "lookup", `{"q":"`+strings.Repeat("k", 2100)+`"}`, cjk(2100)),
				[]history.Message{{Role: "tool", ToolCallID: "c9", Content: "boom", IsError: true}},
				reply("a1"), chat("u2", "a2", "u3", "a3")),
			Script: []turnSpec{answer("a4"), answer("a5"), answer("a6")},
			Inputs: []string{"u4", "u5", "u6"},
		},
		{
			Name: "compaction_without_system_prompt", MaxIters: 15, HistoryWindow: 4,
			Compactor: &compactorSpec{
				Script: []turnSpec{answer("Summary.")},
				Prompt: "Summarize in at most {MAX_RUNES} characters.",
			},
			Seed:   chat("u1", "a1", "u2", "a2", "u3", "a3"),
			Script: []turnSpec{answer("a4"), answer("a5")},
			Inputs: []string{"u4", "u5"},
		},
		{
			Name: "compaction_failure_keeps_the_window", MaxIters: 15, HistoryWindow: 4,
			Compactor: &compactorSpec{Script: []turnSpec{{Error: "summarizer down"}}},
			Seed:      seq(systemSeed, chat("u1", "a1", "u2", "a2", "u3", "a3")),
			Script:    []turnSpec{answer("a4")},
			Inputs:    []string{"u4"},
		},
		{
			Name: "compaction_empty_summary_fails", MaxIters: 15, HistoryWindow: 4,
			Compactor: &compactorSpec{Script: []turnSpec{answer("  </conversation_summary>  ")}},
			Seed:      seq(systemSeed, chat("u1", "a1", "u2", "a2", "u3", "a3")),
			Script:    []turnSpec{answer("a4")},
			Inputs:    []string{"u4"},
		},
		{
			Name: "dynamic_context_rides_every_request", MaxIters: 15, Seed: systemSeed,
			DynamicContext: "Today is 2026-01-02.",
			Script: []turnSpec{
				{ToolCalls: []toolCallRecord{call("c1", "lookup", `{}`)}}, answer("Done."),
			},
			Tools:  lookup,
			Inputs: []string{"what day is it"},
		},
		{
			Name: "auto_cache_system_stamps_requests", MaxIters: 15, Seed: systemSeed, AutoCacheSystem: true,
			Script: []turnSpec{answer("One."), answer("Two.")},
			Inputs: []string{"hi", "again"},
		},
		{
			// The hint merges only into a system message that opens the
			// request; one further in gets a hint of its own in front.
			Name: "chaining_hint_prepends_before_a_later_system_message", MaxIters: 15,
			AutoCacheSystem: true, ChainingHint: true,
			Seed:   seq(chat("earlier"), []history.Message{{Role: "system", Content: "Late note."}}, reply("ok")),
			Script: []turnSpec{answer("Hi.")},
			Tools:  []toolSpec{{Name: "fetch", Result: "page"}, {Name: "lookup", Result: "found"}},
			Inputs: []string{"hello"},
		},
		{
			Name: "auto_cache_stamps_the_chaining_hint", MaxIters: 15, AutoCacheSystem: true, ChainingHint: true,
			DynamicContext: "Region: eu.",
			Script:         []turnSpec{answer("Hi.")},
			Tools:          []toolSpec{{Name: "fetch", Result: "page"}, {Name: "lookup", Result: "found"}},
			Inputs:         []string{"hello"},
		},
		{
			Name: "trim_thresholds_count_characters", MaxIters: 15,
			Seed: seq(systemSeed, chat("q1"), toolTurn("c0", "lookup", `{}`, cjk(4000)),
				toolTurn("c1", "lookup", `{}`, cjk(4001)), reply(cjk(3999)), chat("q2", "a2")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
		{
			Name: "truncation_counts_characters_and_the_trace_groups_by_pass", MaxIters: 15, MaxTokenBudget: 4800,
			Seed: seq(systemSeed, chat("q1"), reply(cjk(4500)), toolTurn("c0", "lookup", `{}`, cjk(500)),
				toolTurn("c1", "lookup", `{}`, cjk(530)), toolTurn("c2", "lookup", `{}`, strings.Repeat("y", 2000)), reply("ok")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
		{
			Name: "hints_ride_a_folded_summary", MaxIters: 2, HistoryWindow: 4, AutoCacheSystem: true, ChainingHint: true,
			DynamicContext: "D.", MaxTokenBudget: 60,
			Compactor: &compactorSpec{Script: []turnSpec{answer("Sum.")}},
			Seed:      seq(systemSeed, chat("u1", "a1", "u2", "a2", "u3", "a3")),
			Script:    []turnSpec{{ToolCalls: []toolCallRecord{call("c1", "lookup", `{}`)}}, answer("a4")},
			Tools:     []toolSpec{{Name: "fetch", Result: "page"}, {Name: "lookup", Result: "found"}},
			Inputs:    []string{"u4"},
		},
		{
			Name: "hints_ride_a_summary_without_system_prompt", MaxIters: 2, HistoryWindow: 4, AutoCacheSystem: true, ChainingHint: true,
			DynamicContext: "D.",
			Compactor:      &compactorSpec{Script: []turnSpec{answer("Sum.")}},
			Seed:           chat("u1", "a1", "u2", "a2", "u3", "a3"),
			Script:         []turnSpec{{ToolCalls: []toolCallRecord{call("c1", "lookup", `{}`)}}, answer("a4")},
			Tools:          []toolSpec{{Name: "fetch", Result: "page"}, {Name: "lookup", Result: "found"}},
			Inputs:         []string{"u4"},
		},
		{
			Name: "system_after_a_seeded_record_stays_with_the_head", MaxIters: 15, HistoryWindow: 3,
			Seed: seq(systemSeed, chat("u0"), []history.Message{
				{Role: "system", Content: "Old.", Compaction: &history.Compaction{Summarized: 1}},
				{Role: "system", Content: "Note."}}, chat("u1", "a1", "u2", "a2", "u3", "a3")),
			Script: []turnSpec{answer("a4")},
			Inputs: []string{"u4"},
		},
		{
			Name: "record_at_index_zero", MaxIters: 15, HistoryWindow: 2,
			Seed: seq([]history.Message{{Role: "system", Content: "Old.", Compaction: &history.Compaction{Summarized: 3}}},
				chat("u1", "a1", "u2", "a2")),
			Script: []turnSpec{answer("a3")},
			Inputs: []string{"u3"},
		},
		{
			Name: "compaction_folds_a_mid_conversation_system_message", MaxIters: 15, HistoryWindow: 4,
			Compactor: &compactorSpec{Script: []turnSpec{answer("S.")}},
			Seed:      seq(systemSeed, chat("u1", "a1"), []history.Message{{Role: "system", Content: "Mid."}}, chat("u2", "a2", "u3", "a3")),
			Script:    []turnSpec{answer("a4")},
			Inputs:    []string{"u4"},
		},
		{
			Name: "compaction_needs_a_user_message_to_cut_at", MaxIters: 15, HistoryWindow: 2,
			Compactor: &compactorSpec{Script: []turnSpec{answer("S.")}},
			Seed:      seq(systemSeed, chat("u1"), toolTurn("c0", "lookup", `{}`, "r0"), toolTurn("c1", "lookup", `{}`, "r1")),
			Script:    []turnSpec{answer("a")},
			Inputs:    []string{"u2"},
		},
		{
			Name: "over_budget_counts_the_summary_and_caps_it_in_characters", MaxIters: 15, HistoryWindow: 4, MaxTokenBudget: 30,
			Compactor: &compactorSpec{Script: []turnSpec{answer("日本語日本語日本語日本語")}, MaxSummaryRunes: 5},
			Seed:      seq(systemSeed, chat("u1", "a1", "u2", "a2", "u3", "a3")),
			Script:    []turnSpec{answer("a4")},
			Inputs:    []string{"u4"},
		},
		{
			// A record stored on a tool message, with no system prompt, still
			// opens the request as the summary, untouched by the budget.
			Name: "record_on_a_tool_message_opens_the_request", MaxIters: 15, MaxTokenBudget: 1200,
			Seed: seq(chat("u0"), []history.Message{{Role: "tool", ToolCallID: "t0",
				Content: strings.Repeat("y", 2000), Compaction: &history.Compaction{Summarized: 1}}},
				toolTurn("c1", "lookup", `{}`, strings.Repeat("r", 2000)), reply("ok")),
			Script: []turnSpec{answer("Done.")},
			Inputs: []string{"next"},
		},
	}
	for i := range cases {
		recorded, err := runAgentCase(cases[i])
		if err != nil {
			return nil, err
		}
		cases[i] = recorded
	}
	return cases, nil
}
