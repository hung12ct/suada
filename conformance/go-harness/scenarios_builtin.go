package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/hung12ct/gopheragent/pkg/tools"
	"github.com/hung12ct/gopheragent/pkg/tools/builtin"
)

// serverURL stands for the test server's address in arguments.
const serverURL = "{server}"

type builtinPayload struct {
	HTTPRequest []httpRequestCase `json:"http_request"`
	WebSearch   []webSearchCase   `json:"web_search"`
}

// httpRequestCase is one http_request call: what the server got, if anything,
// and what the model is shown. Headers that differ by client are left out.
type httpRequestCase struct {
	Name     string         `json:"name"`
	Args     string         `json:"args"`
	MaxBytes int64          `json:"max_bytes,omitempty"`
	Got      []gotRequest   `json:"got"`
	Answer   map[string]any `json:"answer,omitempty"`
	Failed   bool           `json:"failed"`
}

type gotRequest struct {
	Method string `json:"method"`
	URI    string `json:"uri"`
	Kind   string `json:"content_type"`
	Key    string `json:"x_key"`
	Body   string `json:"body"`
}

// webSearchCase is one web_search call against a scripted Tavily.
type webSearchCase struct {
	Name     string         `json:"name"`
	Args     string         `json:"args"`
	Response string         `json:"response"`
	Request  map[string]any `json:"request"`
	Result   string         `json:"result"`
}

func toolsBuiltin() (any, error) {
	requests, err := httpRequestCases()
	if err != nil {
		return nil, err
	}
	searches, err := webSearchCases()
	if err != nil {
		return nil, err
	}
	return builtinPayload{HTTPRequest: requests, WebSearch: searches}, nil
}

func httpRequestCases() ([]httpRequestCase, error) {
	cases := []httpRequestCase{
		{Name: "get", Args: `{"url":"{server}/items?a=1&b=x%20y"}`},
		{Name: "head", Args: `{"url":"{server}/items","method":"HEAD"}`},
		{Name: "post", Args: `{"url":"{server}/items","method":"post","headers":{"Content-Type":"application/json","X-Key":"k"},"body":"{\"n\":1}"}`},
		{Name: "delete", Args: `{"url":"{server}/items/7","method":"DELETE"}`},
		{Name: "error status", Args: `{"url":"{server}/missing"}`},
		{Name: "redirect", Args: `{"url":"{server}/moved"}`},
		{Name: "truncated", Args: `{"url":"{server}/items"}`, MaxBytes: 5},
		{Name: "at the limit", Args: `{"url":"{server}/items"}`, MaxBytes: 11},
		{Name: "method", Args: `{"url":"{server}/items","method":"TRACE"}`},
		{Name: "scheme", Args: `{"url":"ftp://127.0.0.1/x"}`},
		{Name: "host not listed", Args: `{"url":"http://127.0.0.2/"}`},
	}
	var got []gotRequest
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		got = append(got, gotRequest{
			Method: r.Method, URI: r.RequestURI, Kind: r.Header.Get("Content-Type"),
			Key: r.Header.Get("X-Key"), Body: string(body),
		})
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Id", "7")
		switch r.URL.Path {
		case "/moved":
			w.Header().Set("Location", "/items")
			w.WriteHeader(http.StatusFound)
		case "/missing":
			w.WriteHeader(http.StatusNotFound)
			_, _ = io.WriteString(w, `{"error":1}`)
		default:
			_, _ = io.WriteString(w, `{"ok":true}`)
		}
	}))
	defer server.Close()

	for i := range cases {
		c := &cases[i]
		got = []gotRequest{}
		tool := builtin.NewHTTPRequestTool().WithAllowedHosts("127.0.0.1").WithMaxBytes(c.MaxBytes)
		result, err := tool.Execute(context.Background(), strings.ReplaceAll(c.Args, serverURL, server.URL))
		c.Got, c.Failed = got, err != nil
		if err != nil {
			continue
		}
		if err := json.Unmarshal([]byte(result.Text), &c.Answer); err != nil {
			return nil, fmt.Errorf("http_request %s: %w", c.Name, err)
		}
		// Time, and what suada gives under other names or not at all.
		delete(c.Answer, "elapsed_ms")
		delete(c.Answer, "content_type")
		if headers, ok := c.Answer["headers"].(map[string]any); ok {
			delete(headers, "Date")
			delete(headers, "Content-Length")
		}
		if url, ok := c.Answer["final_url"].(string); ok {
			c.Answer["final_url"] = strings.ReplaceAll(url, server.URL, serverURL)
		}
	}
	return cases, nil
}

// tavily answers the tool's requests, whose address cannot be changed.
type tavily struct {
	response string
	request  map[string]any
}

func (t *tavily) RoundTrip(r *http.Request) (*http.Response, error) {
	if err := json.NewDecoder(r.Body).Decode(&t.request); err != nil {
		return nil, err
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{},
		Body:       io.NopCloser(strings.NewReader(t.response)),
		Request:    r,
	}, nil
}

func webSearchCases() ([]webSearchCase, error) {
	const hits = `[{"title":"Rust","url":"https://rust-lang.org","content":"A language.","score":0.9},{"title":"Crates","url":"https://crates.io","content":"Packages.\nMany.","score":0.8}]`
	cases := []webSearchCase{
		{Name: "answer and sources", Args: `{"query":"rust"}`, Response: `{"answer":"A language.","results":` + hits + `}`},
		{Name: "news", Args: `{"query":"rust","topic":"news"}`, Response: `{"answer":null,"results":` + hits + `}`},
		{Name: "nothing", Args: `{"query":"zzz"}`, Response: `{"answer":"","results":[]}`},
	}
	real := http.DefaultTransport
	defer func() { http.DefaultTransport = real }()
	for i := range cases {
		c := &cases[i]
		fake := &tavily{response: c.Response}
		http.DefaultTransport = fake
		reg := tools.NewRegistry()
		if err := builtin.RegisterWebSearch(reg, "key"); err != nil {
			return nil, err
		}
		tool, ok := reg.Get("web_search")
		if !ok {
			return nil, fmt.Errorf("web_search is not registered")
		}
		result, err := tool.Execute(context.Background(), c.Args)
		if err != nil {
			return nil, fmt.Errorf("web_search %s: %w", c.Name, err)
		}
		// suada sends the key in a header, and a time range, not days.
		delete(fake.request, "api_key")
		delete(fake.request, "days")
		c.Request, c.Result = fake.request, result.Text
	}
	return cases, nil
}
