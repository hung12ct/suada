package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"

	"github.com/hung12ct/gopheragent/pkg/agent"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm/openai"
	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/toolsfake"
)

// openaiCase is one Chat Completions call against a scripted endpoint: the
// configuration and input, the replies served, and what was observed.
type openaiCase struct {
	Name string `json:"name"`
	// Compat builds the provider with NewCompat instead of New.
	Compat           bool              `json:"compat,omitempty"`
	Model            string            `json:"model"`
	JSONMode         string            `json:"json_mode,omitempty"` // "schema" or "object"
	ImageInput       bool              `json:"image_input,omitempty"`
	Headers          map[string]string `json:"headers,omitempty"`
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

var openaiHeaders = []string{"Authorization", "Content-Type", "X-Title"}

// chatChunk is one chat.completion.chunk frame with a single choice.
func chatChunk(delta, finish string) string {
	if finish == "" {
		finish = "null"
	} else {
		finish = fmt.Sprintf("%q", finish)
	}
	return fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":%s,"logprobs":null,"finish_reason":%s}],"usage":null}`+"\n\n", delta, finish)
}

func chatText(chunks ...string) []string {
	out := []string{chatChunk(`{"role":"assistant","content":"","refusal":null}`, "")}
	for _, c := range chunks {
		b, _ := json.Marshal(c)
		out = append(out, chatChunk(fmt.Sprintf(`{"content":%s}`, b), ""))
	}
	return out
}

// chatTool streams one tool call: its ID and name, then argument chunks.
func chatTool(index int, id, name string, chunks ...string) []string {
	out := []string{chatChunk(fmt.Sprintf(`{"tool_calls":[{"index":%d,"id":%q,"type":"function","function":{"name":%q,"arguments":""}}]}`, index, id, name), "")}
	for _, c := range chunks {
		b, _ := json.Marshal(c)
		out = append(out, chatChunk(fmt.Sprintf(`{"tool_calls":[{"index":%d,"function":{"arguments":%s}}]}`, index, b), ""))
	}
	return out
}

const chatUsageSmall = `{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}`

// chatEnd is the finish chunk, the usage chunk and the terminator.
func chatEnd(finish, usage string) []string {
	return []string{
		chatChunk(`{}`, finish),
		fmt.Sprintf(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":%s}`+"\n\n", usage),
		"data: [DONE]\n\n",
	}
}

func chatError(kind, code, message string) string {
	return fmt.Sprintf(`{"error":{"message":%q,"type":%q,"param":null,"code":%q}}`, message, kind, code)
}

func jsonError(status int, body string) httpResponse {
	return httpResponse{Status: status, Headers: map[string]string{"Content-Type": "application/json"}, Body: body}
}

// openaiCases lists the recorded provider calls.
func openaiCases() []openaiCase {
	user := []history.Message{{Role: "user", Content: "hi"}}
	ok := []httpResponse{frames(chatText("ok"), chatEnd("stop", chatUsageSmall))}
	searchSchema := tools.ToolSchema{Type: "object", Properties: map[string]any{"q": map[string]any{"type": "string"}}, Required: []string{"q"}}
	search := toolDef{Name: "search", Description: "Search the web", Schema: searchSchema}
	person := &structuredDef{Name: "person", Strict: true, Schema: map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"name": map[string]any{"type": "string"}},
		"required":             []any{"name"},
		"additionalProperties": false,
	}}
	return []openaiCase{
		{
			Name: "text_stop", Model: "gpt-5.4",
			Messages: []history.Message{
				{Role: "system", Content: "You are terse.", CacheHint: true},
				{Role: "user", Content: "Say hello"},
			},
			Responses: []httpResponse{frames(chatText("Hello", " world"), chatEnd("stop", chatUsageSmall))},
		},
		{
			Name: "tool_round_trip", Model: "gpt-5.4",
			Tools: []toolDef{search, {Name: "clock", Description: "Current time", Schema: tools.ToolSchema{Type: "object", Properties: map[string]any{}}}},
			Messages: []history.Message{
				{Role: "system", Content: "Use tools."},
				{Role: "user", Content: "What is in this picture?", Parts: []history.MediaPart{
					history.NewTextPart(""),
					history.NewImagePartBytes("image/jpeg", []byte{0xff, 0xd8, 0xff}),
					history.NewImagePartBytes("", []byte{0x89, 'P', 'N', 'G'}),
					history.NewImagePartURL("image/png", "https://example.com/cat.png"),
					history.NewImagePartURL("image/png", "data:image/png;base64,iVBORw=="),
					history.NewTextPart("Be brief."),
				}},
				{Role: "assistant", Content: "Looking.", ToolCalls: []history.ToolCall{
					{ID: "t1", Name: "search", Arguments: `{"q": "cat", "n": 2}`},
					{ID: "t2", Name: "clock", Arguments: `{}`},
				}},
				{Role: "tool", ToolCallID: "t1", Content: "a cat"},
				{Role: "tool", ToolCallID: "t2", Content: "timeout", IsError: true},
				{Role: "assistant", ToolCalls: []history.ToolCall{{ID: "t4", Name: "clock", Arguments: `{}`}}},
				{Role: "tool", ToolCallID: "t4", Content: ""},
				{Role: "assistant", Content: "It is noon."},
				{Role: "user", Content: "Search both."},
			},
			Responses: []httpResponse{frames(
				chatText("Searching."),
				chatTool(0, "call_a", "search", `{"q": "ca`, `t", "n": 3}`),
				chatTool(1, "call_b", "clock", `{}`),
				chatEnd("tool_calls", `{"prompt_tokens":120,"completion_tokens":40,"total_tokens":160}`),
			)},
		},
		{
			Name: "usage_with_cache", Model: "gpt-5.4", Messages: user,
			Responses: []httpResponse{frames(chatText("ok"), chatEnd("stop",
				`{"prompt_tokens":3205,"completion_tokens":7,"total_tokens":3212,"prompt_tokens_details":{"cached_tokens":3000,"cache_write_tokens":200,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":3}}`))},
		},
		{Name: "budget_low", Model: "o4-mini", ThinkingBudget: 2048, Messages: user, Responses: ok},
		{Name: "budget_medium", Model: "o3", ThinkingBudget: 8192, Messages: user, Responses: ok},
		{Name: "budget_high", Model: "o3", ThinkingBudget: 8193, Messages: user, Responses: ok},
		{Name: "budget_on_a_chat_model", Model: "gpt-4o", ThinkingBudget: 4096, Messages: user, Responses: ok},
		{Name: "effort_none_with_tools", Model: "gpt-6-luna", Effort: "none", ThinkingBudget: 4096, Temperature: ptr(0.5), TopP: ptr(0.5), Tools: []toolDef{search}, Messages: user, Responses: ok},
		{
			Name: "structured_schema", Model: "gpt-5.4", StructuredOutput: person, Messages: user,
			Responses: []httpResponse{frames(chatText(`{"name":`, `"An"}`), chatEnd("stop", chatUsageSmall))},
		},
		{
			Name: "structured_object", Compat: true, JSONMode: "object", Model: "deepseek-chat", StructuredOutput: person,
			Messages: user, Responses: []httpResponse{frames(chatText(`{"name":"An"}`), chatEnd("stop", chatUsageSmall))},
		},
		{Name: "structured_undeclared", Compat: true, Model: "llama3", StructuredOutput: person, Messages: user},
		{
			Name: "compat_headers", Compat: true, ImageInput: true, Model: "llama3", Headers: map[string]string{"X-Title": "suada"},
			Messages: user, Responses: ok,
		},
		{
			Name: "length_text", Model: "gpt-5.4", Messages: user,
			Responses: []httpResponse{frames(chatText(`{"name":"ab`), chatEnd("length", chatUsageSmall))},
		},
		{
			Name: "length_in_tool_call", Model: "gpt-5.4", Tools: []toolDef{search}, Messages: user,
			Responses: []httpResponse{frames(
				chatText("Calling."),
				chatTool(0, "call_ok", "search", `{"q":"a"}`),
				chatTool(1, "call_cut", "search", `{"q":"some long qu`),
				chatEnd("length", chatUsageSmall),
			)},
		},
		{
			Name: "content_filter", Model: "gpt-5.4", Messages: user,
			Responses: []httpResponse{frames(chatText("I can"), chatEnd("content_filter", chatUsageSmall))},
		},
		{
			Name: "unknown_finish_reason", Compat: true, Model: "llama3", Messages: user,
			Responses: []httpResponse{frames(chatText("Part"), chatEnd("load_shed", chatUsageSmall))},
		},
		{Name: "http_401", Model: "gpt-5.4", Messages: user, Responses: []httpResponse{jsonError(401, chatError("invalid_request_error", "invalid_api_key", "Incorrect API key provided"))}},
		{Name: "http_403", Model: "gpt-5.4", Messages: user, Responses: []httpResponse{jsonError(403, chatError("invalid_request_error", "model_not_found", "no access"))}},
		{Name: "http_400", Model: "gpt-5.4", Messages: user, Responses: []httpResponse{jsonError(400, chatError("invalid_request_error", "context_length_exceeded", "too long"))}},
		{Name: "http_429_quota", Model: "gpt-5.4", Messages: user, Responses: []httpResponse{jsonError(429, chatError("insufficient_quota", "insufficient_quota", "You exceeded your current quota"))}},
		{Name: "http_500", Model: "gpt-5.4", Messages: user, Responses: []httpResponse{jsonError(500, chatError("server_error", "server_error", "internal"))}},
		{
			Name: "stream_error", Model: "gpt-5.4", Messages: user,
			Responses: []httpResponse{frames(chatText("partial"), one("data: "+chatError("server_error", "server_error", "The server had an error")+"\n\n"))},
		},
		{
			Name: "media_on_assistant", Model: "gpt-5.4",
			Messages: []history.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", Content: "see", Parts: []history.MediaPart{history.NewImagePartURL("image/png", "https://example.com/a.png")}},
				{Role: "user", Content: "ok"},
			},
		},
	}
}

// openaiProvider records every openaiCases call, each against its own fake
// endpoint.
func openaiProvider() (any, error) {
	cases := openaiCases()
	for i := range cases {
		if err := runOpenAICase(&cases[i]); err != nil {
			return nil, fmt.Errorf("%s: %w", cases[i].Name, err)
		}
	}
	return map[string]any{"cases": cases}, nil
}

func runOpenAICase(c *openaiCase) error {
	var mu sync.Mutex
	c.Requests = []requestRecord{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		n := len(c.Requests)
		rec := requestRecord{Method: r.Method, Path: r.URL.Path, Headers: map[string]string{}, Body: body}
		for _, h := range openaiHeaders {
			if v := r.Header.Get(h); v != "" {
				rec.Headers[h] = v
			}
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

	p, err := openaiFor(c, srv.URL+"/v1/")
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
	c.Call.Error = strings.ReplaceAll(c.Call.Error, srv.URL, "http://fake")
	return err
}

func openaiFor(c *openaiCase, baseURL string) (*openai.Provider, error) {
	var opts []openai.Option
	switch c.JSONMode {
	case "schema":
		opts = append(opts, openai.WithJSONMode(openai.JSONModeSchema))
	case "object":
		opts = append(opts, openai.WithJSONMode(openai.JSONModeObject))
	}
	if c.ImageInput {
		opts = append(opts, openai.WithImageInput(true))
	}
	for k, v := range c.Headers {
		opts = append(opts, openai.WithHTTPHeader(k, v))
	}
	if c.Effort != "" {
		opts = append(opts, openai.WithReasoningEffort(c.Effort))
	}
	if c.Temperature != nil {
		opts = append(opts, openai.WithTemperature(*c.Temperature))
	}
	if c.TopP != nil {
		opts = append(opts, openai.WithTopP(*c.TopP))
	}
	if c.Compat {
		return openai.NewCompat("test-key", c.Model, baseURL, opts...)
	}
	return openai.New("test-key", c.Model, append(opts, openai.WithBaseURL(baseURL))...)
}
