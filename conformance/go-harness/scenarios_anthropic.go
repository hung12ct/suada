package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm/anthropic"
	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/toolsfake"
)

// httpResponse is one scripted reply of the fake Messages endpoint.
type httpResponse struct {
	Status  int               `json:"status"`
	Headers map[string]string `json:"headers,omitempty"`
	Body    string            `json:"body"`
}

type toolDef struct {
	Name        string           `json:"name"`
	Description string           `json:"description"`
	Schema      tools.ToolSchema `json:"schema"`
}

type structuredDef struct {
	Name   string         `json:"name"`
	Schema map[string]any `json:"schema"`
	Strict bool           `json:"strict,omitempty"`
}

// anthropicCase is one provider call against a scripted endpoint: the
// configuration and input, the replies served, and what was observed.
type anthropicCase struct {
	Name             string            `json:"name"`
	Model            string            `json:"model"`
	MaxTokens        int64             `json:"max_tokens,omitempty"`
	Effort           string            `json:"effort,omitempty"`
	Temperature      *float64          `json:"temperature,omitempty"`
	TopP             *float64          `json:"top_p,omitempty"`
	ThinkingBudget   int               `json:"thinking_budget,omitempty"`
	StructuredOutput *structuredDef    `json:"structured_output,omitempty"`
	Tools            []toolDef         `json:"tools,omitempty"`
	Messages         []history.Message `json:"messages"`
	Responses        []httpResponse    `json:"responses"`

	// Observed.
	Requests []requestRecord `json:"requests"`
	Call     callRecord      `json:"call"`
}

type requestRecord struct {
	Method  string            `json:"method"`
	Path    string            `json:"path"`
	Headers map[string]string `json:"headers"`
	Body    json.RawMessage   `json:"body"`
}

// recordedHeaders are the request headers the fixture pins. The SDK sends
// many more (x-stainless-*), which carry no protocol meaning.
var recordedHeaders = []string{"Anthropic-Version", "X-Api-Key", "Content-Type"}

func sse(event, data string) string {
	return fmt.Sprintf("event: %s\ndata: %s\n\n", event, data)
}

func sseBody(frames ...string) httpResponse {
	body := ""
	for _, f := range frames {
		body += f
	}
	return httpResponse{Status: 200, Headers: map[string]string{"Content-Type": "text/event-stream"}, Body: body}
}

func messageStart(usage string) string {
	return sse("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":`+usage+`}}`)
}

func textBlock(index int, chunks ...string) []string {
	out := []string{sse("content_block_start", fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":{"type":"text","text":""}}`, index))}
	for _, c := range chunks {
		b, _ := json.Marshal(c)
		out = append(out, sse("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"text_delta","text":%s}}`, index, b)))
	}
	return append(out, sse("content_block_stop", fmt.Sprintf(`{"type":"content_block_stop","index":%d}`, index)))
}

func toolBlock(index int, id, name string, stop bool, chunks ...string) []string {
	out := []string{sse("content_block_start", fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":{"type":"tool_use","id":%q,"name":%q,"input":{}}}`, index, id, name))}
	for _, c := range chunks {
		b, _ := json.Marshal(c)
		out = append(out, sse("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"input_json_delta","partial_json":%s}}`, index, b)))
	}
	if stop {
		out = append(out, sse("content_block_stop", fmt.Sprintf(`{"type":"content_block_stop","index":%d}`, index)))
	}
	return out
}

func thinkingBlock(index int, text, signature string) []string {
	t, _ := json.Marshal(text)
	return []string{
		sse("content_block_start", fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":{"type":"thinking","thinking":"","signature":""}}`, index)),
		sse("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"thinking_delta","thinking":%s}}`, index, t)),
		sse("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"signature_delta","signature":%q}}`, index, signature)),
		sse("content_block_stop", fmt.Sprintf(`{"type":"content_block_stop","index":%d}`, index)),
	}
}

func messageEnd(stopReason string, outputTokens int) []string {
	return []string{
		sse("message_delta", fmt.Sprintf(`{"type":"message_delta","delta":{"stop_reason":%q,"stop_sequence":null},"usage":{"output_tokens":%d}}`, stopReason, outputTokens)),
		sse("message_stop", `{"type":"message_stop"}`),
	}
}

func frames(groups ...[]string) httpResponse {
	var all []string
	for _, g := range groups {
		all = append(all, g...)
	}
	return sseBody(all...)
}

func one(frame string) []string { return []string{frame} }

func ptr[T any](v T) *T { return &v }

func errorBody(kind, message string) string {
	return fmt.Sprintf(`{"type":"error","error":{"type":%q,"message":%q}}`, kind, message)
}

const usageSmall = `{"input_tokens":10,"output_tokens":1}`

// anthropicCases lists the recorded provider calls.
func anthropicCases() []anthropicCase {
	user := []history.Message{{Role: "user", Content: "hi"}}
	searchSchema := tools.ToolSchema{Type: "object", Properties: map[string]any{"q": map[string]any{"type": "string"}}, Required: []string{"q"}}
	return []anthropicCase{
		{
			Name:  "text_end_turn",
			Model: "claude-opus-5-5", MaxTokens: 2048,
			Messages: []history.Message{
				{Role: "system", Content: "You are terse.", CacheHint: true},
				{Role: "system", Content: "Answer in English."},
				{Role: "user", Content: "Say hello", CacheHint: true},
			},
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), one(sse("ping", `{"type":"ping"}`)), textBlock(0, "Hello", " world"), messageEnd("end_turn", 8))},
		},
		{
			Name:  "tool_round_trip",
			Model: "claude-opus-5-5", MaxTokens: 4096,
			Tools: []toolDef{
				{Name: "search", Description: "Search the web", Schema: searchSchema},
				{Name: "clock", Description: "Current time", Schema: tools.ToolSchema{Type: "object"}},
			},
			Messages: []history.Message{
				{Role: "system", Content: "Use tools."},
				{Role: "user", Content: "What is in this picture?", Parts: []history.MediaPart{
					history.NewTextPart(""),
					history.NewImagePartBytes("image/jpeg", []byte{0xff, 0xd8, 0xff}),
					history.NewImagePartBytes("", []byte{0x89, 'P', 'N', 'G'}),
					history.NewImagePartURL("image/png", "https://example.com/cat.png"),
					history.NewTextPart("Be brief."),
				}, CacheHint: true},
				{Role: "assistant", Content: "Looking.", ToolCalls: []history.ToolCall{
					{ID: "t1", Name: "search", Arguments: `{"q": "cat", "n": 2}`},
					{ID: "t2", Name: "clock", Arguments: `{}`},
					{ID: "t3", Name: "search", Arguments: `{"q":"dog"}`},
				}},
				{Role: "tool", ToolCallID: "t1", Content: "a cat"},
				{Role: "tool", ToolCallID: "t2", Content: "timeout", IsError: true, CacheHint: true},
				{Role: "user", Content: "And now?"},
				{Role: "assistant", ToolCalls: []history.ToolCall{{ID: "t4", Name: "clock", Arguments: `{}`}}, CacheHint: true},
				{Role: "tool", ToolCallID: "t4", Content: "12:00"},
				{Role: "assistant", Content: "It is noon."},
				{Role: "user", Content: "Search both."},
			},
			Responses: []httpResponse{frames(
				one(messageStart(`{"input_tokens":120,"output_tokens":1}`)),
				textBlock(0, "Searching."),
				toolBlock(1, "toolu_a", "search", true, `{"q": "ca`, `t", "n": 3}`),
				toolBlock(2, "toolu_b", "clock", true),
				messageEnd("tool_use", 40),
			)},
		},
		{
			Name:  "thinking_adaptive",
			Model: "claude-opus-5-5", MaxTokens: 16000, ThinkingBudget: 4096, Temperature: ptr(0.2),
			Messages: user,
			Responses: []httpResponse{frames(
				one(messageStart(usageSmall)),
				thinkingBlock(0, "Let me think.", "sig_abc"),
				textBlock(1, "Done."),
				messageEnd("end_turn", 30),
			)},
		},
		{
			Name:  "thinking_legacy_budget",
			Model: "claude-sonnet-4-5-20250929", MaxTokens: 8192, ThinkingBudget: 200, TopP: ptr(0.9), Effort: "high",
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "ok"), messageEnd("end_turn", 2))},
		},
		{
			Name:  "thinking_legacy_too_small",
			Model: "claude-haiku-4-5", MaxTokens: 1024, ThinkingBudget: 4096, Temperature: ptr(0.0),
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "ok"), messageEnd("end_turn", 2))},
		},
		{
			Name:  "effort_and_sampling",
			Model: "claude-sonnet-5-5", MaxTokens: 1000, Effort: "xhigh", Temperature: ptr(0.0), TopP: ptr(0.5),
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "ok"), messageEnd("end_turn", 2))},
		},
		{
			Name: "budget_with_explicit_effort", Model: "claude-sonnet-5-5", MaxTokens: 1000, ThinkingBudget: 32000, Effort: "low",
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "ok"), messageEnd("end_turn", 2))},
		},
		{
			Name: "structured_output", Model: "claude-opus-5-5", MaxTokens: 1000,
			StructuredOutput: &structuredDef{Name: "person", Strict: true, Schema: map[string]any{
				"type":        "object",
				"description": "A person",
				"properties": map[string]any{
					"name":  map[string]any{"type": "string", "minLength": 1, "maxLength": 40},
					"age":   map[string]any{"type": "integer", "minimum": 0, "maximum": 150.5},
					"email": map[string]any{"type": "string", "format": "email"},
					"site":  map[string]any{"type": "string", "format": "iri"},
					"tags": map[string]any{"type": "array", "minItems": 1, "maxItems": 5, "uniqueItems": true,
						"items": map[string]any{"type": "string"}},
					"pets": map[string]any{"type": "array", "minItems": 2,
						"items": map[string]any{"$ref": "#/$defs/pet"}},
					"either": map[string]any{"anyOf": []any{
						map[string]any{"type": "string"},
						map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "number", "multipleOf": 0.5}}},
					}},
					"meta": map[string]any{"type": []any{"object", "null"}, "additionalProperties": map[string]any{"type": "string", "maxLength": 3}},
				},
				"required": []any{"name"},
				"$defs": map[string]any{
					"pet": map[string]any{"type": "object", "properties": map[string]any{"kind": map[string]any{"type": "string"}}},
				},
			}},
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, `{"name":"An"}`), messageEnd("end_turn", 9))},
		},
		{
			Name: "usage_with_cache", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages: []history.Message{
				{Role: "user", Content: "Describe", Parts: []history.MediaPart{history.NewImagePartURL("image/png", "data:image/png;base64,iVBORw==")}},
			},
			Responses: []httpResponse{frames(
				one(messageStart(`{"input_tokens":5,"cache_creation_input_tokens":200,"cache_read_input_tokens":3000,"output_tokens":1}`)),
				textBlock(0, "ok"),
				messageEnd("end_turn", 7),
			)},
		},
		{
			Name: "max_tokens_text", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, `{"name":"ab`), messageEnd("max_tokens", 1024))},
		},
		{
			Name: "max_tokens_in_tool_use", Model: "claude-opus-5-5", MaxTokens: 1024,
			Tools:    []toolDef{{Name: "search", Description: "Search the web", Schema: searchSchema}},
			Messages: user,
			Responses: []httpResponse{frames(
				one(messageStart(usageSmall)),
				textBlock(0, "Calling."),
				toolBlock(1, "toolu_ok", "search", true, `{"q":"a"}`),
				toolBlock(2, "toolu_cut", "search", true, `{"q":"some long qu`),
				messageEnd("max_tokens", 1024),
			)},
		},
		{
			Name: "refusal", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "I can't"), messageEnd("refusal", 3))},
		},
		{
			Name: "pause_turn", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "Working"), messageEnd("pause_turn", 3))},
		},
		{
			Name: "context_window_exceeded", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages:  user,
			Responses: []httpResponse{frames(one(messageStart(usageSmall)), textBlock(0, "Partial"), messageEnd("model_context_window_exceeded", 3))},
		},
		{
			Name: "unknown_blocks_ignored", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages: user,
			Responses: []httpResponse{frames(
				one(messageStart(usageSmall)),
				one(sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"xyz"}}`)),
				one(sse("content_block_stop", `{"type":"content_block_stop","index":0}`)),
				textBlock(1, "visible"),
				one(sse("future_event", `{"type":"future_event","x":1}`)),
				messageEnd("end_turn", 3),
			)},
		},
		{
			Name: "http_401", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{{Status: 401, Headers: map[string]string{"Content-Type": "application/json"}, Body: errorBody("authentication_error", "invalid x-api-key")}},
		},
		{
			Name: "http_403", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{{Status: 403, Headers: map[string]string{"Content-Type": "application/json"}, Body: errorBody("permission_error", "model not allowed")}},
		},
		{
			Name: "http_400", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{{Status: 400, Headers: map[string]string{"Content-Type": "application/json"}, Body: errorBody("invalid_request_error", "max_tokens: too large")}},
		},
		{
			Name: "http_529_then_ok", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{
				{Status: 529, Headers: map[string]string{"Content-Type": "application/json", "Retry-After-Ms": "1"}, Body: errorBody("overloaded_error", "Overloaded")},
				{Status: 429, Headers: map[string]string{"Content-Type": "application/json", "Retry-After": "0"}, Body: errorBody("rate_limit_error", "slow down")},
				frames(one(messageStart(usageSmall)), textBlock(0, "ok"), messageEnd("end_turn", 2)),
			},
		},
		{
			Name: "http_500_should_not_retry", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{{Status: 500, Headers: map[string]string{"Content-Type": "application/json", "X-Should-Retry": "false"}, Body: errorBody("api_error", "internal")}},
		},
		{
			Name: "http_400_should_retry", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{
				{Status: 400, Headers: map[string]string{"Content-Type": "application/json", "X-Should-Retry": "true", "Retry-After-Ms": "1"}, Body: errorBody("invalid_request_error", "transient")},
				frames(one(messageStart(usageSmall)), textBlock(0, "ok"), messageEnd("end_turn", 2)),
			},
		},
		{
			Name: "stream_error_event", Model: "claude-opus-5-5", MaxTokens: 1024, Messages: user,
			Responses: []httpResponse{frames(
				one(messageStart(usageSmall)),
				textBlock(0, "partial"),
				one(sse("error", errorBody("overloaded_error", "Overloaded"))),
			)},
		},
		{
			Name: "media_on_assistant", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages: []history.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", Content: "see", Parts: []history.MediaPart{history.NewImagePartURL("image/png", "https://example.com/a.png")}},
				{Role: "user", Content: "ok"},
			},
		},
		{
			Name: "corrupt_tool_arguments", Model: "claude-opus-5-5", MaxTokens: 1024,
			Messages: []history.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", ToolCalls: []history.ToolCall{{ID: "t1", Name: "search", Arguments: `{"q":`}}},
				{Role: "tool", ToolCallID: "t1", Content: "r"},
			},
		},
	}
}

// anthropicProvider records every anthropicCases call. Each case gets its
// own fake endpoint, reached through ANTHROPIC_BASE_URL, which the SDK
// client reads at construction.
func anthropicProvider() (any, error) {
	cases := anthropicCases()
	for i := range cases {
		if err := runAnthropicCase(&cases[i]); err != nil {
			return nil, fmt.Errorf("%s: %w", cases[i].Name, err)
		}
	}
	return map[string]any{"cases": cases}, nil
}

func runAnthropicCase(c *anthropicCase) error {
	var mu sync.Mutex
	c.Requests = []requestRecord{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		n := len(c.Requests)
		rec := requestRecord{Method: r.Method, Path: r.URL.Path, Headers: map[string]string{}, Body: body}
		for _, h := range recordedHeaders {
			rec.Headers[h] = r.Header.Get(h)
		}
		c.Requests = append(c.Requests, rec)
		mu.Unlock()
		if n >= len(c.Responses) {
			w.WriteHeader(599)
			return
		}
		resp := c.Responses[n]
		for k, v := range resp.Headers {
			w.Header().Set(k, v)
		}
		w.WriteHeader(resp.Status)
		_, _ = io.WriteString(w, resp.Body)
	}))
	defer srv.Close()

	if err := os.Setenv("ANTHROPIC_BASE_URL", srv.URL+"/"); err != nil {
		return err
	}
	_ = os.Unsetenv("ANTHROPIC_AUTH_TOKEN")
	var opts []anthropic.Option
	if c.MaxTokens > 0 {
		opts = append(opts, anthropic.WithMaxTokens(c.MaxTokens))
	}
	if c.Effort != "" {
		opts = append(opts, anthropic.WithEffort(c.Effort))
	}
	if c.Temperature != nil {
		opts = append(opts, anthropic.WithTemperature(*c.Temperature))
	}
	if c.TopP != nil {
		opts = append(opts, anthropic.WithTopP(*c.TopP))
	}
	p, err := anthropic.New("test-key", c.Model, opts...)
	if err != nil {
		return err
	}

	var reg *tools.Registry
	if len(c.Tools) > 0 {
		reg = tools.NewRegistry()
		for _, t := range c.Tools {
			if err := reg.Register(toolsfake.NewTool(t.Name).WithDescription(t.Description).WithSchema(t.Schema)); err != nil {
				return err
			}
		}
	}
	ctx := context.Background()
	if c.ThinkingBudget > 0 {
		ctx = agent.WithThinkingBudget(ctx, c.ThinkingBudget)
	}
	if so := c.StructuredOutput; so != nil {
		ctx = agent.WithStructuredOutput(ctx, agent.StructuredOutput{Name: so.Name, Schema: so.Schema, Strict: so.Strict})
	}
	c.Call, err = generate(ctx, p, c.Messages, reg)
	// The endpoint's port changes per run; keep fixtures byte-stable.
	c.Call.Error = strings.ReplaceAll(c.Call.Error, srv.URL, "http://fake")
	return err
}
