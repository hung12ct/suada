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
	"github.com/hung12ct/gopheragent/pkg/audio"
	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm/gemini"
	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/toolsfake"
)

// geminiCase is one call against a scripted Gemini endpoint. Kind picks the
// client: "" for the chat provider, "embed" for the embedder, "transcribe"
// for the transcriber.
type geminiCase struct {
	Name             string            `json:"name"`
	Kind             string            `json:"kind,omitempty"`
	Model            string            `json:"model"`
	Temperature      *float64          `json:"temperature,omitempty"`
	TopP             *float64          `json:"top_p,omitempty"`
	Seed             *int64            `json:"seed,omitempty"`
	StructuredOutput *structuredDef    `json:"structured_output,omitempty"`
	Tools            []toolDef         `json:"tools,omitempty"`
	Messages         []history.Message `json:"messages,omitempty"`
	Texts            []string          `json:"texts,omitempty"`
	Clip             *audio.Clip       `json:"clip,omitempty"`
	ClipOptions      *audio.Options    `json:"clip_options,omitempty"`
	Responses        []httpResponse    `json:"responses"`

	// Observed.
	Requests   []requestRecord   `json:"requests"`
	Call       *callRecord       `json:"call,omitempty"`
	Vectors    [][]float32       `json:"vectors,omitempty"`
	Transcript *audio.Transcript `json:"transcript,omitempty"`
	Error      string            `json:"error,omitempty"`
}

var geminiHeaders = []string{"X-Goog-Api-Key", "Content-Type"}

// geminiChunk is one streamed GenerateContentResponse frame.
func geminiChunk(body string) string { return "data: " + body + "\r\n\r\n" }

func geminiText(text, finish, usage string) string {
	b, _ := json.Marshal(text)
	return geminiChunk(geminiFrame(fmt.Sprintf(`{"text":%s}`, b), finish, usage))
}

// geminiFrame is a response with one candidate holding parts (a JSON list
// body without brackets, or "" for none), a finish reason and usage.
func geminiFrame(parts, finish, usage string) string {
	cand := `{"index":0`
	if parts != "" {
		cand += `,"content":{"role":"model","parts":[` + parts + `]}`
	}
	if finish != "" {
		cand += fmt.Sprintf(`,"finishReason":%q`, finish)
	}
	cand += "}"
	out := `{"candidates":[` + cand + `]`
	if usage != "" {
		out += `,"usageMetadata":` + usage
	}
	return out + `,"modelVersion":"gemini-test"}`
}

const geminiUsage = `{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}`

func geminiStream(frames ...string) httpResponse {
	return httpResponse{Status: 200, Headers: map[string]string{"Content-Type": "text/event-stream"}, Body: strings.Join(frames, "")}
}

func geminiJSON(status int, body string) httpResponse {
	return httpResponse{Status: status, Headers: map[string]string{"Content-Type": "application/json"}, Body: body}
}

func geminiError(code int, status, message string) string {
	return fmt.Sprintf(`{"error":{"code":%d,"message":%q,"status":%q}}`, code, message, status)
}

// geminiSchemaTools are tools whose schemas exercise Go's mapping onto
// Gemini's Schema type: nesting, arrays, enums in both Go forms, required
// names without a property, and properties without a type.
func geminiSchemaTools() []toolDef {
	nested := tools.ToolSchema{Type: "object", Properties: map[string]any{
		"query": map[string]any{"type": "string", "description": "What to find"},
		"limit": map[string]any{"type": "integer"},
		"ratio": map[string]any{"type": "number"},
		"exact": map[string]any{"type": "boolean"},
		"tags":  map[string]any{"type": "array", "items": map[string]any{"type": "string", "enum": []any{"a", "b"}}},
		"filter": map[string]any{"type": "object", "properties": map[string]any{
			"field": map[string]any{"type": "string", "enum": []string{"name", "date"}},
			"value": map[string]any{"type": "string"},
		}, "required": []any{"field", "missing"}},
		"anything": map[string]any{"description": "No type at all"},
		"either":   map[string]any{"anyOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "integer"}}},
	}, Required: []string{"query", "anything", "ghost"}}
	empty := tools.ToolSchema{Type: "object", Properties: map[string]any{}}
	return []toolDef{
		{Name: "find", Description: "Find records", Schema: nested},
		{Name: "noop", Description: "Takes nothing", Schema: empty},
	}
}

// geminiCases lists the recorded Gemini calls.
func geminiCases() []geminiCase {
	user := []history.Message{{Role: "user", Content: "hi"}}
	ok := []httpResponse{geminiStream(geminiText("ok", "STOP", geminiUsage))}
	searchSchema := tools.ToolSchema{Type: "object", Properties: map[string]any{"q": map[string]any{"type": "string"}}, Required: []string{"q"}}
	search := toolDef{Name: "search", Description: "Search the web", Schema: searchSchema}
	clock := toolDef{Name: "clock", Description: "Current time", Schema: tools.ToolSchema{Type: "object", Properties: map[string]any{}}}
	return []geminiCase{
		{
			Name: "text_stop", Model: "gemini-3.8-flash",
			Messages: []history.Message{
				{Role: "system", Content: "You are terse."},
				{Role: "user", Content: "Say hello"},
				{Role: "system", Content: "Answer in English."},
			},
			Responses: []httpResponse{geminiStream(
				geminiText("Hello", "", ""),
				geminiText(" world", "STOP", geminiUsage),
			)},
		},
		{
			Name: "tool_round_trip", Model: "gemini-3.8-flash",
			Tools: []toolDef{search, clock},
			Messages: []history.Message{
				{Role: "system", Content: "Use tools."},
				{Role: "user", Content: "What is in this picture?", Parts: []history.MediaPart{
					history.NewTextPart(""),
					history.NewImagePartBytes("image/jpeg", []byte{0xff, 0xd8, 0xff}),
					history.NewImagePartBytes("", []byte{0x89, 'P', 'N', 'G'}),
					history.NewImagePartURL("image/png", "https://example.com/cat.png"),
					history.NewTextPart("Be brief."),
				}},
				{Role: "assistant", Content: "Looking.", ToolCalls: []history.ToolCall{
					{ID: "t1", Name: "search", Arguments: `{"q": "cat", "n": 2}`, ProviderMeta: []byte("sig-1")},
					{ID: "t2", Name: "clock", Arguments: `{}`},
				}},
				{Role: "tool", ToolCallID: "t1", Content: `{"hits": 3}`},
				{Role: "tool", ToolCallID: "t2", Content: "timeout", IsError: true},
				{Role: "assistant", ToolCalls: []history.ToolCall{{ID: "clock", Name: "clock", Arguments: ``}}},
				{Role: "tool", ToolCallID: "clock", Content: "noon"},
				{Role: "assistant", Content: "It is noon."},
				{Role: "user", Content: "Search both."},
			},
			Responses: []httpResponse{geminiStream(
				geminiText("Searching.", "", ""),
				geminiChunk(geminiFrame(
					`{"functionCall":{"name":"search","args":{"q":"cats"}},"thoughtSignature":"c2lnLTI="},`+
						`{"functionCall":{"name":"search","args":{"q":"dogs"}}},`+
						`{"functionCall":{"id":"call-9","name":"clock","args":{}}}`,
					"STOP", `{"promptTokenCount":40,"candidatesTokenCount":12,"thoughtsTokenCount":30,"cachedContentTokenCount":8,"totalTokenCount":82}`)),
			)},
		},
		{
			Name: "schema_table", Model: "gemini-3.8-flash",
			Tools: geminiSchemaTools(), Messages: user, Responses: ok,
		},
		{
			Name: "sampling", Model: "gemini-3.8-flash",
			Temperature: ptr(0.0), TopP: ptr(0.9), Seed: ptr(int64(42)),
			Messages: user, Responses: ok,
		},
		{
			Name: "structured_output", Model: "gemini-3.8-flash",
			StructuredOutput: &structuredDef{Name: "person", Strict: true, Schema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"name": map[string]any{"type": "string"}},
				"required":   []any{"name"},
			}},
			Messages:  user,
			Responses: []httpResponse{geminiStream(geminiText(`{"name":"Ada"}`, "STOP", geminiUsage))},
		},
		{
			Name: "max_tokens", Model: "gemini-3.8-flash", Messages: user,
			Responses: []httpResponse{geminiStream(
				geminiText("partial", "", ""),
				geminiText(" answ", "MAX_TOKENS", geminiUsage),
			)},
		},
		{
			Name: "safety_without_content", Model: "gemini-3.8-flash", Messages: user,
			Responses: []httpResponse{geminiStream(geminiChunk(geminiFrame("", "SAFETY", geminiUsage)))},
		},
		{
			Name: "other_stop", Model: "gemini-3.8-flash", Messages: user,
			Responses: []httpResponse{geminiStream(geminiChunk(geminiFrame("", "MALFORMED_FUNCTION_CALL", geminiUsage)))},
		},
		{
			Name: "bad_key", Model: "gemini-3.8-flash", Messages: user,
			Responses: []httpResponse{geminiJSON(400, geminiError(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."))},
		},
		{
			Name: "forbidden", Model: "gemini-3.8-flash", Messages: user,
			Responses: []httpResponse{geminiJSON(403, geminiError(403, "PERMISSION_DENIED", "Method doesn't allow unregistered callers."))},
		},
		{
			Name: "rate_limited", Model: "gemini-3.8-flash", Messages: user,
			Responses: []httpResponse{geminiJSON(429, geminiError(429, "RESOURCE_EXHAUSTED", "Quota exceeded."))},
		},
		{
			Name: "media_on_assistant", Model: "gemini-3.8-flash",
			Messages: []history.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", Content: "see", Parts: []history.MediaPart{history.NewImagePartURL("image/png", "https://example.com/a.png")}},
				{Role: "user", Content: "ok"},
			},
		},
		{
			Name: "embed", Kind: "embed", Model: "gemini-embedding-001",
			Texts: []string{"alpha", "beta"},
			Responses: []httpResponse{geminiJSON(200,
				`{"embeddings":[{"values":[0.1,0.2]},{"values":[0.3,0.4]}]}`)},
		},
		{
			Name: "transcribe", Kind: "transcribe", Model: "gemini-3.8-flash",
			Clip:        &audio.Clip{MIME: "audio/webm;codecs=opus", Data: []byte{1, 2, 3}},
			ClipOptions: &audio.Options{Language: "vi", Prompt: "suada, Rust"},
			Responses: []httpResponse{geminiJSON(200,
				geminiFrame(`{"text":"  xin chào  "}`, "STOP", geminiUsage))},
		},
	}
}

// geminiProvider records every geminiCases call, each against its own fake
// endpoint, which the SDK reads from GOOGLE_GEMINI_BASE_URL.
func geminiProvider() (any, error) {
	cases := geminiCases()
	for i := range cases {
		if err := runGeminiCase(&cases[i]); err != nil {
			return nil, fmt.Errorf("%s: %w", cases[i].Name, err)
		}
	}
	return map[string]any{"cases": cases}, nil
}

func runGeminiCase(c *geminiCase) error {
	var mu sync.Mutex
	c.Requests = []requestRecord{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		n := len(c.Requests)
		path := r.URL.Path
		if r.URL.RawQuery != "" {
			path += "?" + r.URL.RawQuery
		}
		rec := requestRecord{Method: r.Method, Path: path, Headers: map[string]string{}, Body: body}
		for _, h := range geminiHeaders {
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
	if err := os.Setenv("GOOGLE_GEMINI_BASE_URL", srv.URL); err != nil {
		return err
	}
	defer os.Unsetenv("GOOGLE_GEMINI_BASE_URL")

	ctx := context.Background()
	var err error
	switch c.Kind {
	case "embed":
		err = runGeminiEmbed(ctx, c)
	case "transcribe":
		err = runGeminiTranscribe(ctx, c)
	default:
		err = runGeminiChat(ctx, c)
	}
	c.Error = strings.ReplaceAll(c.Error, srv.URL, "http://fake")
	if c.Call != nil {
		c.Call.Error = strings.ReplaceAll(c.Call.Error, srv.URL, "http://fake")
	}
	return err
}

func runGeminiChat(ctx context.Context, c *geminiCase) error {
	var opts []gemini.Option
	if c.Temperature != nil {
		opts = append(opts, gemini.WithTemperature(*c.Temperature))
	}
	if c.TopP != nil {
		opts = append(opts, gemini.WithTopP(*c.TopP))
	}
	if c.Seed != nil {
		opts = append(opts, gemini.WithSeed(*c.Seed))
	}
	p, err := gemini.New("test-key", c.Model, opts...)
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
	if so := c.StructuredOutput; so != nil {
		ctx = agent.WithStructuredOutput(ctx, agent.StructuredOutput{Name: so.Name, Schema: so.Schema, Strict: so.Strict})
	}
	call, err := generate(ctx, p, c.Messages, reg)
	c.Call = &call
	return err
}

func runGeminiEmbed(ctx context.Context, c *geminiCase) error {
	e, err := gemini.NewEmbedder("test-key", c.Model)
	if err != nil {
		return err
	}
	c.Vectors, err = e.Embed(ctx, c.Texts)
	if err != nil {
		c.Error = err.Error()
	}
	return nil
}

func runGeminiTranscribe(ctx context.Context, c *geminiCase) error {
	t, err := gemini.NewTranscriber("test-key", c.Model)
	if err != nil {
		return err
	}
	got, err := t.Transcribe(ctx, *c.Clip, *c.ClipOptions)
	if err != nil {
		c.Error = err.Error()
		return nil
	}
	c.Transcript = &got
	return nil
}
