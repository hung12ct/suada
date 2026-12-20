package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/mcptools"
)

const (
	mcpPrefix         = "srv_"
	mcpMaxResultBytes = 60
	mcpMaxSchemaBytes = 400
)

type mcpTool struct {
	Name                 string          `json:"name"`
	Description          string          `json:"description"`
	Parameters           json.RawMessage `json:"parameters"`
	RequiresConfirmation bool            `json:"requires_confirmation"`
	Label                string          `json:"label"`
}

// mcpCall is one Execute: what the server received and answered (a result or
// a JSON-RPC error), and what the agent got.
type mcpCall struct {
	Name      string              `json:"name"`
	Args      string              `json:"args"`
	Received  json.RawMessage     `json:"received,omitempty"`
	Result    *mcp.CallToolResult `json:"result,omitempty"`
	ErrorCode int64               `json:"error_code,omitempty"`
	ErrorText string              `json:"error_text,omitempty"`
	WantText  string              `json:"want_text,omitempty"`
	WantRich  bool                `json:"want_rich,omitempty"`
	WantError string              `json:"want_error,omitempty"`
	WantClass string              `json:"want_class,omitempty"`
}

// mcpListed is what the server lists: names to sanitize, schemas to pass
// through, complete or refuse.
func mcpListed() []*mcp.Tool {
	obj := func(extra map[string]any) map[string]any {
		extra["type"] = "object"
		return extra
	}
	return []*mcp.Tool{
		{Name: "echo", Title: "Echo it", Description: "Says it back.", InputSchema: obj(map[string]any{
			"properties": map[string]any{"text": map[string]any{"type": "string"}},
			"required":   []any{"text"}, "additionalProperties": false,
		})},
		{Name: "files.read", InputSchema: map[string]any{}, Annotations: &mcp.ToolAnnotations{Title: "Read"}},
		{Name: "files/read", InputSchema: obj(map[string]any{})},
		{Name: "lists", InputSchema: obj(map[string]any{
			"properties": map[string]any{
				"ids":  map[string]any{"type": "array"},
				"more": map[string]any{"anyOf": []any{map[string]any{"type": "array"}, map[string]any{"type": "null"}}},
			},
			"$defs": map[string]any{"row": map[string]any{"type": "array"}},
		})},
		{Name: "array_root", InputSchema: map[string]any{"type": "array"}},
		{Name: "union_root", InputSchema: obj(map[string]any{"oneOf": []any{}})},
		{Name: "wordy", Description: strings.Repeat("x", mcpMaxSchemaBytes), InputSchema: obj(map[string]any{})},
		{Name: strings.Repeat("n", 64), InputSchema: obj(map[string]any{})},
		{Name: "", InputSchema: obj(map[string]any{})},
	}
}

func mcpCalls() []mcpCall {
	text := func(s string) mcp.Content { return &mcp.TextContent{Text: s} }
	result := func(content ...mcp.Content) *mcp.CallToolResult {
		return &mcp.CallToolResult{Content: content}
	}
	failed := result(text("no such row"))
	failed.IsError = true
	structured := result()
	structured.StructuredContent = map[string]any{"sum": 3}
	return []mcpCall{
		{Name: "text", Args: `{"text":"hi"}`, Result: result(text("hi"))},
		{Name: "null arguments", Args: "null", Result: result(text("a"), text("b"))},
		{Name: "arguments that are no object", Args: "[1]"},
		{Name: "empty", Args: "{}", Result: result()},
		{Name: "media", Args: "{}", Result: result(
			&mcp.ImageContent{MIMEType: "image/png", Data: make([]byte, 1536)},
			&mcp.AudioContent{MIMEType: "audio/wav", Data: make([]byte, 5)},
		)},
		{Name: "resources", Args: "{}", Result: result(
			&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{URI: "f://a", MIMEType: "text/plain", Text: "body"}},
			&mcp.ResourceLink{URI: "f://b", Name: "b"},
		)},
		{Name: "structured only", Args: "{}", Result: structured},
		{Name: "long", Args: "{}", Result: result(text(strings.Repeat("é", mcpMaxResultBytes)))},
		{Name: "failed", Args: "{}", Result: failed},
		{Name: "invalid params", Args: "{}", ErrorCode: jsonrpc.CodeInvalidParams, ErrorText: "text is required"},
		{Name: "method not found", Args: "{}", ErrorCode: jsonrpc.CodeMethodNotFound, ErrorText: "gone"},
		{Name: "internal", Args: "{}", ErrorCode: jsonrpc.CodeInternalError, ErrorText: "boom"},
	}
}

func mcpClass(err error) string {
	switch tools.ClassifyError(err) {
	case tools.ErrUser:
		return "user"
	case tools.ErrPermanent:
		return "permanent"
	case nil:
		return "other"
	default:
		return "unexpected"
	}
}

// mcpAdapter records how the tools of an MCP server are adapted and what
// their results read as.
func mcpAdapter() (any, error) {
	ctx := context.Background()
	listed, calls := mcpListed(), mcpCalls()
	var current *mcpCall
	srv := mcp.NewServer(&mcp.Implementation{Name: "fixture", Version: "v1"}, &mcp.ServerOptions{HasTools: true})
	srv.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
		return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
			switch method {
			case "tools/list":
				return &mcp.ListToolsResult{Tools: listed}, nil
			case "tools/call":
				current.Received = req.(*mcp.CallToolRequest).Params.Arguments
				if current.ErrorCode != 0 {
					return nil, &jsonrpc.Error{Code: current.ErrorCode, Message: current.ErrorText}
				}
				return current.Result, nil
			}
			return next(ctx, method, req)
		}
	})
	clientT, serverT := mcp.NewInMemoryTransports()
	if _, err := srv.Connect(ctx, serverT, nil); err != nil {
		return nil, err
	}
	s, err := mcptools.Connect(ctx, clientT, mcptools.WithPrefix(mcpPrefix), mcptools.WithLimits(mcptools.Limits{
		MaxResultBytes: mcpMaxResultBytes, MaxSchemaBytes: mcpMaxSchemaBytes,
	}))
	if err != nil {
		return nil, err
	}
	defer s.Close()

	adapted, err := s.Tools(ctx)
	if len(adapted) == 0 {
		return nil, fmt.Errorf("no tools: %w", err)
	}
	var joined interface{ Unwrap() []error }
	if !errors.As(err, &joined) {
		return nil, fmt.Errorf("want joined skip reasons, got %w", err)
	}
	want := make([]mcpTool, 0, len(adapted))
	for _, t := range adapted {
		d := t.Descriptor()
		want = append(want, mcpTool{d.Name, d.Description, d.Parameters.Raw, d.RequiresConfirmation, d.Display.Label})
	}
	for i := range calls {
		current = &calls[i]
		res, err := adapted[0].Execute(ctx, current.Args)
		if err != nil {
			current.WantError, current.WantClass = err.Error(), mcpClass(err)
			continue
		}
		current.WantText, current.WantRich = res.Text, res.Structured != nil
	}
	return map[string]any{
		"prefix":               mcpPrefix,
		"max_result_bytes":     mcpMaxResultBytes,
		"max_definition_bytes": mcpMaxSchemaBytes,
		"listed":               listed,
		"tools":                want,
		"skipped":              len(joined.Unwrap()),
		"calls":                calls,
	}, nil
}
