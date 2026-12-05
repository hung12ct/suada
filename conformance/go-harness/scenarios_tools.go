package main

import (
	"context"
	"errors"
	"strings"

	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/toolsfake"
)

// Argument structs whose SchemaFor output the Rust schema derivation must
// match (property names, types, required set, descriptions, enums).
type searchArgs struct {
	Query string   `json:"query" description:"The search query"`
	Topic string   `json:"topic,omitempty" description:"Search category" enum:"general,news"`
	Days  int      `json:"days,omitempty" description:"Limit to the last N days"`
	Tags  []string `json:"tags,omitempty"`
	Exact *bool    `json:"exact" description:"Match the phrase exactly"`
}

type geo struct {
	Lat float64 `json:"lat"`
	Lng float64 `json:"lng"`
}

type placeArgs struct {
	Name   string `json:"name"`
	Center geo    `json:"center" description:"Map center"`
	Stops  []geo  `json:"stops,omitempty"`
	Limit  uint8  `json:"limit" required:"false"`
}

// toolsSchemaFor records SchemaFor for representative argument structs.
func toolsSchemaFor() (any, error) {
	return map[string]any{
		"search": tools.SchemaFor[searchArgs](),
		"place":  tools.SchemaFor[placeArgs](),
	}, nil
}

// letterEmbedder maps text to its 26 lowercase letter counts. Deterministic
// and trivially portable, so the Rust selector test can reproduce it.
type letterEmbedder struct{}

func (letterEmbedder) Embed(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, t := range texts {
		v := make([]float32, 26)
		for _, r := range strings.ToLower(t) {
			if r >= 'a' && r <= 'z' {
				v[r-'a']++
			}
		}
		out[i] = v
	}
	return out, nil
}

type selectorTool struct {
	Name        string           `json:"name"`
	Description string           `json:"description"`
	Schema      tools.ToolSchema `json:"schema"`
}

type selectorCase struct {
	Query  string   `json:"query"`
	TopK   int      `json:"top_k"`
	Pinned []string `json:"pinned"`
	Want   []string `json:"want"`
}

// toolsSelector records Selector results for several queries over a fixed
// tool set, embedded with letterEmbedder.
func toolsSelector() (any, error) {
	defs := []selectorTool{
		{"web_search", "Search the web for recent news", tools.SchemaFor[searchArgs]()},
		{"read_file", "Read a file from disk", tools.ToolSchema{Type: "object", Properties: map[string]any{"path": map[string]any{"type": "string"}}}},
		{"sql_query", "Run a SQL query against the warehouse", tools.ToolSchema{Type: "object", Properties: map[string]any{"sql": map[string]any{"type": "string"}, "limit": map[string]any{"type": "integer"}}}},
		{"ask_user", "Ask the user a clarifying question", tools.ToolSchema{Type: "object"}},
		{"get_weather", "Get the weather forecast for a city", tools.SchemaFor[placeArgs]()},
	}
	reg := tools.NewRegistry()
	for _, d := range defs {
		if err := reg.Register(toolsfake.NewTool(d.Name).WithDescription(d.Description).WithSchema(d.Schema)); err != nil {
			return nil, err
		}
	}
	cases := []selectorCase{
		{Query: "what is the weather in hanoi", TopK: 2},
		{Query: "search recent news about rust", TopK: 1, Pinned: []string{"ask_user"}},
		{Query: "count rows in the orders table", TopK: 3, Pinned: []string{"missing_tool"}},
		{Query: "   ", TopK: 2},
		{Query: "anything", TopK: 0},
		{Query: "anything", TopK: 5},
	}
	ctx := context.Background()
	for i := range cases {
		c := &cases[i]
		sel, err := tools.NewSelector(ctx, reg, letterEmbedder{}, c.TopK, tools.WithPinned(c.Pinned...))
		if err != nil {
			return nil, err
		}
		picked, err := sel.Select(ctx, c.Query)
		if err != nil {
			return nil, err
		}
		c.Want = make([]string, 0, len(picked))
		for _, t := range picked {
			c.Want = append(c.Want, t.Descriptor().Name)
		}
	}
	return map[string]any{"tools": defs, "cases": cases}, nil
}

type validationCase struct {
	Args  string `json:"args"`
	OK    bool   `json:"ok"`
	Error string `json:"error,omitempty"`
}

// toolsSchemaValidation records WithSchemaValidation verdicts for a table of
// argument strings against one schema.
func toolsSchemaValidation() (any, error) {
	schema := tools.ToolSchema{
		Type: "object",
		Properties: map[string]any{
			"q":     map[string]any{"type": "string"},
			"n":     map[string]any{"type": "integer"},
			"ratio": map[string]any{"type": "number"},
			"flag":  map[string]any{"type": "boolean"},
			"tags":  map[string]any{"type": "array"},
			"opts":  map[string]any{"type": "object"},
			"free":  map[string]any{"description": "untyped"},
		},
		Required: []string{"q"},
	}
	tool := tools.Chain(toolsfake.NewTool("v").WithSchema(schema).WithResult("ok"), tools.WithSchemaValidation())
	argsList := []string{
		`{"q":"x"}`,
		`{"q":"x","n":3,"ratio":0.5,"flag":true,"tags":[],"opts":{},"free":null,"extra":1}`,
		`{"q":"x","n":1.5}`,
		`{}`,
		`[1,2]`,
		`{"q":`,
		`{"q":7}`,
		`{"q":"x","flag":"yes"}`,
		`{"q":"x","tags":{}}`,
		`{"q":"x","opts":[]}`,
		`{"q":"x","n":null}`,
	}
	out := make([]validationCase, 0, len(argsList))
	for _, a := range argsList {
		_, err := tool.Execute(context.Background(), a)
		c := validationCase{Args: a, OK: err == nil}
		if err != nil {
			c.Error = err.Error()
		}
		out = append(out, c)
	}
	return map[string]any{"schema": schema, "cases": out}, nil
}

type registryStep struct {
	Register  string `json:"register"`
	Duplicate bool   `json:"duplicate,omitempty"`
	Empty     bool   `json:"empty,omitempty"`
}

// toolsRegistry records Register outcomes (first registration wins, empty
// names rejected) and the alphabetical All order.
func toolsRegistry() (any, error) {
	reg := tools.NewRegistry()
	names := []string{"zeta", "alpha", "mid", "alpha", "", "beta"}
	steps := make([]registryStep, 0, len(names))
	for _, n := range names {
		err := reg.Register(toolsfake.NewTool(n))
		steps = append(steps, registryStep{
			Register:  n,
			Duplicate: errors.Is(err, tools.ErrDuplicateTool),
			Empty:     err != nil && !errors.Is(err, tools.ErrDuplicateTool),
		})
	}
	all := make([]string, 0, reg.Len())
	for _, t := range reg.All() {
		all = append(all, t.Descriptor().Name)
	}
	return map[string]any{"steps": steps, "all": all}, nil
}
