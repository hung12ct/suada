package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/hung12ct/gopheragent/pkg/history"
)

// forkKeyRE matches the random suffix Fork appends to a session key.
var forkKeyRE = regexp.MustCompile(`-fork-[0-9a-f]{8}$`)

func hUser(text string) history.Message { return history.Message{Role: "user", Content: text} }
func hAsst(text string) history.Message { return history.Message{Role: "assistant", Content: text} }
func hSys(text string) history.Message  { return history.Message{Role: "system", Content: text} }

func hCalls(ids ...string) history.Message {
	calls := make([]history.ToolCall, len(ids))
	for i, id := range ids {
		calls[i] = history.ToolCall{ID: id, Name: "lookup", Arguments: `{"n":` + fmt.Sprint(i) + `}`}
	}
	return history.Message{Role: "assistant", ToolCalls: calls}
}

func hResult(id string) history.Message {
	return history.Message{Role: "tool", ToolCallID: id, Content: "result of " + id}
}

// safeTruncateShapes are the histories the safe-boundary table cuts at
// every index.
func safeTruncateShapes() []struct {
	Name     string            `json:"name"`
	Messages []history.Message `json:"messages"`
} {
	type shape = struct {
		Name     string            `json:"name"`
		Messages []history.Message `json:"messages"`
	}
	return []shape{
		{"plain", []history.Message{hSys("p"), hUser("a"), hAsst("b"), hUser("c"), hAsst("d")}},
		{"two_calls", []history.Message{hUser("go"), hCalls("c1", "c2"), hResult("c1"), hResult("c2"), hAsst("done"), hUser("next")}},
		{"interrupted_turn", []history.Message{hUser("go"), hCalls("c1", "c2"), hResult("c1"), hUser("stop")}},
		{"orphan_result", []history.Message{hUser("go"), hResult("c9"), hAsst("ok")}},
		{"chained_rounds", []history.Message{hUser("go"), hCalls("c1"), hResult("c1"), hCalls("c2"), hResult("c2"), hAsst("done")}},
		{"text_between_call_and_result", []history.Message{hUser("go"), hCalls("c1"), hAsst("thinking"), hResult("c1")}},
		{"system_between_call_and_result", []history.Message{hUser("go"), hCalls("c1"), hSys("note"), hResult("c1")}},
		{"repeated_call_id", []history.Message{hUser("go"), hCalls("c1", "c1"), hResult("c1")}},
		{"empty", nil},
	}
}

// historyFork records SafeTruncate at every cut of each shape, and what
// InMemSessionManager.Fork copies: the snapped prefix, but neither the async
// tasks nor the title.
func historyFork() (any, error) {
	type cut struct {
		At  int `json:"at"`
		End int `json:"end"`
	}
	type table struct {
		Name     string            `json:"name"`
		Messages []history.Message `json:"messages"`
		Cuts     []cut             `json:"cuts"`
	}
	var tables []table
	for _, s := range safeTruncateShapes() {
		t := table{Name: s.Name, Messages: s.Messages}
		for at := 0; at <= len(s.Messages)+1; at++ {
			t.Cuts = append(t.Cuts, cut{At: at, End: history.SafeTruncate(s.Messages, at)})
		}
		tables = append(tables, t)
	}

	ctx := context.Background()
	sm := history.NewInMemSessionManager("You are terse.")
	source := append([]history.Message{hSys("old prompt")}, safeTruncateShapes()[1].Messages...)
	if err := sm.SaveHistory(ctx, "s", source); err != nil {
		return nil, err
	}
	tasks := map[string]history.AsyncTask{"t1": {TaskID: "t1", AgentName: "worker", Status: "running"}}
	if err := sm.SaveAsyncTasks(ctx, "s", tasks); err != nil {
		return nil, err
	}
	if err := sm.SetTitle(ctx, "s", "Trip"); err != nil {
		return nil, err
	}
	type forkCase struct {
		At         int                          `json:"at"`
		Key        string                       `json:"key"`
		History    []history.Message            `json:"history"`
		AsyncTasks map[string]history.AsyncTask `json:"async_tasks"`
		Title      string                       `json:"title"`
	}
	var forks []forkCase
	// No fork at 0: Go reads a session stored empty without the system
	// prompt, where Rust reads the prompt into every empty history.
	for _, at := range []int{1, 3, 4, 5, 7, 100} {
		key, err := sm.Fork(ctx, "s", at)
		if err != nil {
			return nil, err
		}
		got, err := sm.History(ctx, key)
		if err != nil {
			return nil, err
		}
		forkTasks, err := sm.AsyncTasks(ctx, key)
		if err != nil {
			return nil, err
		}
		metas, err := sm.Query(ctx, key, history.SessionQueryOpts{})
		if err != nil || len(metas) != 1 {
			return nil, fmt.Errorf("query fork %q: %v (%d results)", key, err, len(metas))
		}
		forks = append(forks, forkCase{
			At: at, Key: forkKeyRE.ReplaceAllString(key, "-fork-XXXXXXXX"),
			History: got, AsyncTasks: forkTasks, Title: metas[0].Title,
		})
	}
	_, missingErr := sm.Fork(ctx, "missing", 1)
	return map[string]any{
		"safe_truncate":         tables,
		"system_prompt":         "You are terse.",
		"source":                source,
		"forks":                 forks,
		"missing_source_errors": missingErr != nil,
	}, nil
}

// catalog is the part of a session manager the query scenario drives.
type catalog interface {
	History(ctx context.Context, key string) ([]history.Message, error)
	SaveHistory(ctx context.Context, key string, msgs []history.Message) error
	SaveAsyncTasks(ctx context.Context, key string, tasks map[string]history.AsyncTask) error
	Delete(ctx context.Context, key string) error
	Query(ctx context.Context, prefix string, opts history.SessionQueryOpts) ([]history.SessionMeta, error)
	SetTitle(ctx context.Context, key, title string) error
	SoftDelete(ctx context.Context, key string) error
	Restore(ctx context.Context, key string) error
	PurgeDeletedBefore(ctx context.Context, before time.Time) (int, error)
}

type metaRow struct {
	Key          string `json:"key"`
	MessageCount int    `json:"message_count"`
	Title        string `json:"title,omitempty"`
	Deleted      bool   `json:"deleted,omitempty"`
}

type queryStep struct {
	Op     string                    `json:"op"`
	Key    string                    `json:"key,omitempty"`
	Prefix string                    `json:"prefix,omitempty"`
	Opts   *history.SessionQueryOpts `json:"opts,omitempty"`
	Title  string                    `json:"title,omitempty"`
	Count  int                       `json:"count,omitempty"`
	Result []metaRow                 `json:"result,omitempty"`
	// History is what History returned for Key after the step.
	History []history.Message `json:"history,omitempty"`
}

// runCatalog drives one store through saves, titles, soft deletes,
// restores, purges and deletes, recording every query. Saves sleep between
// them so updated_at orders them on every clock.
func runCatalog(sm catalog) ([]queryStep, error) {
	ctx := context.Background()
	var steps []queryStep
	save := func(key string, n int) error {
		msgs := []history.Message{hSys("old")}
		for i := 1; i < n; i++ {
			msgs = append(msgs, hUser(fmt.Sprintf("%s #%d", key, i)))
		}
		time.Sleep(5 * time.Millisecond)
		if err := sm.SaveHistory(ctx, key, msgs); err != nil {
			return err
		}
		steps = append(steps, queryStep{Op: "save", Key: key, Count: n})
		return nil
	}
	query := func(prefix string, opts history.SessionQueryOpts) error {
		metas, err := sm.Query(ctx, prefix, opts)
		if err != nil {
			return err
		}
		rows := make([]metaRow, 0, len(metas))
		for _, m := range metas {
			rows = append(rows, metaRow{Key: m.Key, MessageCount: m.MessageCount, Title: m.Title, Deleted: m.DeletedAt != nil})
		}
		o := opts
		steps = append(steps, queryStep{Op: "query", Prefix: prefix, Opts: &o, Result: rows})
		return nil
	}
	read := func(op, key string, f func() error) error {
		if err := f(); err != nil {
			return err
		}
		got, err := sm.History(ctx, key)
		if err != nil {
			return err
		}
		steps = append(steps, queryStep{Op: op, Key: key, History: got})
		return nil
	}

	for _, s := range []struct {
		key string
		n   int
	}{{"u1:a", 2}, {"u1:b", 4}, {"u2:c", 1}, {"u1:d", 3}, {"u1_e", 2}} {
		if err := save(s.key, s.n); err != nil {
			return nil, err
		}
	}
	if err := sm.SetTitle(ctx, "u1:b", "Bee"); err != nil {
		return nil, err
	}
	steps = append(steps, queryStep{Op: "set_title", Key: "u1:b", Title: "Bee"})
	if err := sm.SetTitle(ctx, "ghost", "Named first"); err != nil {
		return nil, err
	}
	steps = append(steps, queryStep{Op: "set_title", Key: "ghost", Title: "Named first"})
	// A session soft-deleted stays readable by key: only listings hide it.
	if err := read("soft_delete", "u1:d", func() error { return sm.SoftDelete(ctx, "u1:d") }); err != nil {
		return nil, err
	}
	if err := read("soft_delete", "never-saved", func() error { return sm.SoftDelete(ctx, "never-saved") }); err != nil {
		return nil, err
	}
	for _, q := range []struct {
		prefix string
		opts   history.SessionQueryOpts
	}{
		{"", history.SessionQueryOpts{}},
		{"u1:", history.SessionQueryOpts{}},
		{"u1:", history.SessionQueryOpts{IncludeDeleted: true}},
		{"u1_", history.SessionQueryOpts{}},
		{"", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderOldest}},
		{"", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderKey, IncludeDeleted: true}},
		{"", history.SessionQueryOpts{Limit: 2}},
		{"", history.SessionQueryOpts{Limit: 1, Offset: 1}},
		{"", history.SessionQueryOpts{Offset: 10}},
	} {
		if err := query(q.prefix, q.opts); err != nil {
			return nil, err
		}
	}
	if err := sm.Restore(ctx, "u1:d"); err != nil {
		return nil, err
	}
	steps = append(steps, queryStep{Op: "restore", Key: "u1:d"})
	if err := save("ghost", 2); err != nil {
		return nil, err
	}
	if err := sm.SaveAsyncTasks(ctx, "u1:a", map[string]history.AsyncTask{
		"t1": {TaskID: "t1", AgentName: "worker", Status: "success", Result: "ok"},
	}); err != nil {
		return nil, err
	}
	steps = append(steps, queryStep{Op: "save_async_tasks", Key: "u1:a"})
	if err := query("", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderKey}); err != nil {
		return nil, err
	}
	for _, key := range []string{"u2:c", "u1_e"} {
		if err := sm.SoftDelete(ctx, key); err != nil {
			return nil, err
		}
		steps = append(steps, queryStep{Op: "soft_delete", Key: key})
	}
	time.Sleep(5 * time.Millisecond)
	purged, err := sm.PurgeDeletedBefore(ctx, time.Now().Add(time.Second))
	if err != nil {
		return nil, err
	}
	steps = append(steps, queryStep{Op: "purge_deleted_before_now", Count: purged})
	if err := query("", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderKey, IncludeDeleted: true}); err != nil {
		return nil, err
	}
	if err := read("delete", "u1:a", func() error { return sm.Delete(ctx, "u1:a") }); err != nil {
		return nil, err
	}
	if err := query("", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderKey, IncludeDeleted: true}); err != nil {
		return nil, err
	}
	return steps, nil
}

// historyCatalog runs the same steps against the in-memory and file
// managers, and keeps every file the file manager wrote, timestamps
// replaced by fixed ones in the same order, so the Rust store can be
// checked reading Go's files and writing the same ones.
func historyCatalog() (any, error) {
	const prompt = "You are terse."
	inmem, err := runCatalog(history.NewInMemSessionManager(prompt))
	if err != nil {
		return nil, fmt.Errorf("inmem: %w", err)
	}
	dir, err := os.MkdirTemp("", "go-harness-history-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	fsm, err := history.NewFileSessionManager(dir, prompt)
	if err != nil {
		return nil, err
	}
	file, err := runCatalog(fsm)
	if err != nil {
		return nil, fmt.Errorf("file: %w", err)
	}
	files, err := readSessionFiles(dir)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"system_prompt": prompt,
		"inmem":         inmem,
		"file":          file,
		"files":         files,
	}, nil
}

// readSessionFiles returns every session file in dir by name, with each
// timestamp replaced by 2026-01-01T00:00:<rank>Z, rank being its place
// among all the timestamps in the directory, so order survives.
func readSessionFiles(dir string) (map[string]map[string]any, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	files := map[string]map[string]any{}
	var stamps []string
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".json") {
			return nil, fmt.Errorf("unexpected file %s", e.Name())
		}
		data, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, err
		}
		var v map[string]any
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		for _, field := range []string{"updated_at", "deleted_at"} {
			if s, ok := v[field].(string); ok {
				stamps = append(stamps, s)
			}
		}
		files[e.Name()] = v
	}
	parsed := make(map[string]time.Time, len(stamps))
	for _, s := range stamps {
		t, err := time.Parse(time.RFC3339Nano, s)
		if err != nil {
			return nil, err
		}
		parsed[s] = t
	}
	sort.Slice(stamps, func(i, j int) bool { return parsed[stamps[i]].Before(parsed[stamps[j]]) })
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	fixed := make(map[string]string, len(stamps))
	for i, s := range stamps {
		fixed[s] = base.Add(time.Duration(i) * time.Second).Format(time.RFC3339Nano)
	}
	for _, v := range files {
		for _, field := range []string{"updated_at", "deleted_at"} {
			if s, ok := v[field].(string); ok {
				v[field] = fixed[s]
			}
		}
	}
	return files, nil
}

// historyFileFormats records what a fresh file manager reads from a file
// another one wrote, with every message field. Two departures are left out
// (Rust tests them): Go never writes async tasks to the file (persist
// snapshots the messages only), and reads a legacy bare-Session file as
// empty (decoding it as the wrapper does not fail, so the fallback never
// runs).
func historyFileFormats() (any, error) {
	dir, err := os.MkdirTemp("", "go-harness-history-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	session, err := historyRoundtrip()
	if err != nil {
		return nil, err
	}
	full := session.(history.Session)
	ctx := context.Background()
	writer, err := history.NewFileSessionManager(dir, "Ignored at write.")
	if err != nil {
		return nil, err
	}
	if err := writer.SaveHistory(ctx, "full", full.Messages); err != nil {
		return nil, err
	}
	// A fresh manager reads from disk, not from the writer's cache.
	reader, err := history.NewFileSessionManager(dir, "You are terse.")
	if err != nil {
		return nil, err
	}
	reads := map[string]any{}
	for _, key := range []string{"full", "absent"} {
		got, err := reader.History(ctx, key)
		if err != nil {
			return nil, err
		}
		reads[key] = got
	}
	files, err := readSessionFiles(dir)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"system_prompt": "You are terse.",
		"files":         files,
		"reads":         reads,
	}, nil
}

// historyPromptVersion records the stamp PromptVersion puts on the system
// prompt a read returns. A compaction record at the head is left out: Go
// v0.48.0 overwrites its summary with the prompt (fixed in v0.50.0), where
// Rust keeps it and reads the prompt in front.
func historyPromptVersion() (any, error) {
	ctx := context.Background()
	sm := history.NewInMemSessionManager("You are terse.").WithPromptVersion("v3")
	stored := map[string][]history.Message{
		"system_head": {hSys("old"), hUser("hi")},
		"user_head":   {hUser("hi")},
	}
	reads := map[string]any{}
	for key, msgs := range stored {
		if err := sm.SaveHistory(ctx, key, msgs); err != nil {
			return nil, err
		}
	}
	for _, key := range []string{"system_head", "user_head", "unseen"} {
		got, err := sm.History(ctx, key)
		if err != nil {
			return nil, err
		}
		reads[key] = map[string]any{"stored": stored[key], "read": got}
	}
	return map[string]any{"system_prompt": "You are terse.", "version": "v3", "reads": reads}, nil
}
