package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"time"

	"github.com/hung12ct/gopheragent/pkg/history"
	"github.com/hung12ct/gopheragent/pkg/llm/openai"
)

// profileRequestCase is one SummarizeBehaviors call of the OpenAI summary
// provider, against a fake endpoint that streams Reply.
type profileRequestCase struct {
	Name     string            `json:"name"`
	Messages []history.Message `json:"messages"`
	Previous string            `json:"previous"`
	Reply    []string          `json:"reply"`

	// Observed: the request's messages and token cap (none when the
	// provider did not call), and what it returned.
	Called    bool   `json:"called"`
	System    string `json:"system,omitempty"`
	User      string `json:"user,omitempty"`
	MaxTokens int    `json:"max_tokens,omitempty"`
	Result    string `json:"result"`
}

// profileTrigger is one SaveHistory of the trigger run: the history
// length saved, and the summary it started, if any.
type profileTrigger struct {
	Len      int    `json:"len"`
	Fired    bool   `json:"fired"`
	From     int    `json:"from,omitempty"`
	Previous string `json:"previous,omitempty"`
}

// historyProfile records the behavior-profile summarizer: the request
// Go's OpenAI SummaryProvider sends (transcript shape, prompt, cap, the
// trimmed reply), when SaveHistory starts a summary and with which
// messages, and how the profile joins the system prompt on read.
func historyProfile() (any, error) {
	requests := profileRequestCases()
	for i := range requests {
		if err := runProfileRequest(&requests[i]); err != nil {
			return nil, fmt.Errorf("%s: %w", requests[i].Name, err)
		}
	}
	triggers, read, err := runProfileTriggers()
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"requests":      requests,
		"first_at":      20,
		"every":         10,
		"triggers":      triggers,
		"system_prompt": profileSystemPrompt,
		"read_system":   read,
	}, nil
}

const profileSystemPrompt = "You are helpful."

func profileRequestCases() []profileRequestCase {
	return []profileRequestCase{
		{
			Name: "first",
			Messages: []history.Message{
				hSys("prompt"), hUser("Keep answers short."), hAsst("OK."),
				hCalls("c1"), hResult("c1"), hUser(strings.Repeat("x", 350)),
			},
			Reply: []string{"  Prefers ", "terse answers.  "},
		},
		{
			Name:     "merge",
			Messages: []history.Message{hUser("Use Rust."), hAsst("Sure.")},
			Previous: "Likes Go.",
			Reply:    []string{"Likes Go and Rust."},
		},
		{Name: "only_system", Messages: []history.Message{hSys("prompt")}, Previous: "Kept."},
		{Name: "no_messages", Previous: "Kept."},
	}
}

func runProfileRequest(c *profileRequestCase) error {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			MaxTokens int `json:"max_tokens"`
		}
		if err := json.Unmarshal(body, &req); err != nil || len(req.Messages) != 2 {
			w.WriteHeader(599)
			return
		}
		c.Called = true
		c.System, c.User, c.MaxTokens = req.Messages[0].Content, req.Messages[1].Content, req.MaxTokens
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range append(chatText(c.Reply...), chatEnd("stop", chatUsageSmall)...) {
			_, _ = io.WriteString(w, frame)
		}
	}))
	defer srv.Close()
	p, err := openai.NewSummaryProvider("test-key", "m", openai.WithBaseURL(srv.URL+"/v1/"))
	if err != nil {
		return err
	}
	c.Result, err = p.SummarizeBehaviors(context.Background(), c.Messages, c.Previous)
	return err
}

// profileCall is what the recording provider was asked.
type profileCall struct {
	count    int
	previous string
}

// recordingSummaries answers every call with the call's number, so each
// stored profile names the summary that wrote it.
type recordingSummaries struct {
	calls chan profileCall
	n     int
}

func (r *recordingSummaries) SummarizeBehaviors(_ context.Context, msgs []history.Message, previous string) (string, error) {
	r.n++
	r.calls <- profileCall{count: len(msgs), previous: previous}
	return fmt.Sprintf("profile %d", r.n), nil
}

func runProfileTriggers() ([]profileTrigger, string, error) {
	ctx := context.Background()
	rec := &recordingSummaries{calls: make(chan profileCall, 1)}
	m := history.NewInMemSessionManager(profileSystemPrompt)
	m.SummaryProvider = rec
	msgs := make([]history.Message, 62)
	// Go reads the profile into a stored system message only.
	msgs[0] = hSys("stored prompt")
	for i := 1; i < len(msgs); i++ {
		if i%2 == 1 {
			msgs[i] = hUser(fmt.Sprintf("m%d", i))
		} else {
			msgs[i] = hAsst(fmt.Sprintf("m%d", i))
		}
	}
	var out []profileTrigger
	for _, n := range []int{5, 19, 20, 25, 29, 30, 39, 40, 52, 61, 62} {
		if err := m.SaveHistory(ctx, "s", msgs[:n]); err != nil {
			return nil, "", err
		}
		t := profileTrigger{Len: n}
		select {
		case call := <-rec.calls:
			t.Fired, t.From, t.Previous = true, n-call.count, call.previous
			if err := waitForProfile(ctx, m, fmt.Sprintf("profile %d", rec.n)); err != nil {
				return nil, "", err
			}
		case <-time.After(50 * time.Millisecond):
		}
		out = append(out, t)
	}
	read, err := m.History(ctx, "s")
	if err != nil {
		return nil, "", err
	}
	return out, read[0].Content, nil
}

// waitForProfile waits until the summary's callback has stored want.
func waitForProfile(ctx context.Context, m *history.InMemSessionManager, want string) error {
	for range 200 {
		read, err := m.History(ctx, "s")
		if err != nil {
			return err
		}
		if strings.HasSuffix(read[0].Content, want) {
			return nil
		}
		time.Sleep(5 * time.Millisecond)
	}
	return fmt.Errorf("profile %q never stored", want)
}
