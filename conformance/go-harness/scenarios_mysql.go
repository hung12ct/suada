package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"

	_ "github.com/go-sql-driver/mysql"
	"github.com/hung12ct/gopheragent/pkg/history"
)

// mysqlDSNEnv names the variable holding the database the MySQL scenario
// writes to, as a go-sql-driver DSN with parseTime=true, for example
// root@tcp(127.0.0.1:3306)/suada_test?parseTime=true&loc=UTC. The scenario
// creates and drops its own tables there.
const mysqlDSNEnv = "SUADA_MYSQL_DSN"

// Tables the MySQL scenario owns, dropped before and after it runs.
const (
	goSessionsTable     = "suada_go_sessions"
	goRowsSessionsTable = "suada_go_rows_sessions"
	goMessagesTable     = "suada_go_messages"
)

// mysqlStep is one operation of the script both libraries run against
// their MySQL stores. Fork writes to a random key in Go; To is that key with
// its random part replaced, the key Rust forks to.
type mysqlStep struct {
	Op       string                       `json:"op"`
	Key      string                       `json:"key"`
	Messages []history.Message            `json:"messages,omitempty"`
	Tasks    map[string]history.AsyncTask `json:"tasks,omitempty"`
	Text     string                       `json:"text,omitempty"`
	Covered  int                          `json:"covered,omitempty"`
	Title    string                       `json:"title,omitempty"`
	At       int                          `json:"at,omitempty"`
	To       string                       `json:"to,omitempty"`
}

// mysqlScript saves, truncates and regrows histories, stores tasks, a
// behavior summary and a title, soft-deletes, deletes and forks. Go keeps
// a behavior summary in memory until the next save, so the profile step is
// followed by a save.
func mysqlScript() ([]mysqlStep, error) {
	roundtrip, err := historyRoundtrip()
	if err != nil {
		return nil, err
	}
	full := roundtrip.(history.Session).Messages
	tasks := map[string]history.AsyncTask{
		"t1": {TaskID: "t1", AgentName: "worker", Status: "success", Result: "ok"},
	}
	return []mysqlStep{
		{Op: "save", Key: "full", Messages: full},
		{Op: "save", Key: "s1", Messages: []history.Message{hSys("old"), hUser("a"), hAsst("b")}},
		{Op: "save_async_tasks", Key: "s1", Tasks: tasks},
		{Op: "profile", Key: "s1", Text: "Prefers short answers.", Covered: 3},
		{Op: "save", Key: "s1", Messages: []history.Message{hSys("old"), hUser("a"), hAsst("b"), hUser("c"), hAsst("d")}},
		{Op: "set_title", Key: "s1", Title: "Trip"},
		{Op: "save", Key: "s2", Messages: []history.Message{hUser("x"), hAsst("y"), hUser("z")}},
		{Op: "save", Key: "s2", Messages: []history.Message{hUser("x")}},
		{Op: "save", Key: "s2", Messages: []history.Message{hUser("x"), hAsst("y2")}},
		{Op: "soft_delete", Key: "s2"},
		{Op: "save", Key: "gone", Messages: []history.Message{hUser("bye")}},
		{Op: "delete", Key: "gone"},
		{Op: "fork", Key: "s1", At: 3, To: "s1-fork-XXXXXXXX"},
	}, nil
}

// historyMySQL runs the script against Go's MySQL session manager, once
// with messages in the JSON column and once with the append-only message
// store, and records the tables' DDL, the rows each run left, and what a
// fresh manager reads back from them. Rust builds Go's tables from the DDL,
// loads Go's rows and reads them, and writes the same rows from the script.
func historyMySQL() (any, error) {
	dsn := os.Getenv(mysqlDSNEnv)
	if dsn == "" {
		return nil, fmt.Errorf("%w: set %s to record it", errSkip, mysqlDSNEnv)
	}
	db, err := sql.Open("mysql", dsn)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	drop := func() error {
		for _, t := range []string{goSessionsTable, goRowsSessionsTable, goMessagesTable} {
			if _, err := db.Exec("DROP TABLE IF EXISTS " + t); err != nil {
				return err
			}
		}
		return nil
	}
	if err := drop(); err != nil {
		return nil, err
	}
	defer drop()

	script, err := mysqlScript()
	if err != nil {
		return nil, err
	}
	jsonRun, err := runMySQL(db, goSessionsTable, "", script)
	if err != nil {
		return nil, fmt.Errorf("json column: %w", err)
	}
	rowsRun, err := runMySQL(db, goRowsSessionsTable, goMessagesTable, script)
	if err != nil {
		return nil, fmt.Errorf("append-only: %w", err)
	}
	sessionsDDL, err := showCreate(db, goSessionsTable, "{sessions}")
	if err != nil {
		return nil, err
	}
	messagesDDL, err := showCreate(db, goMessagesTable, "{messages}")
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"system_prompt":  "You are terse.",
		"prompt_version": "v3",
		"schema":         map[string]string{"sessions": sessionsDDL, "messages": messagesDDL},
		"script":         script,
		"json_column":    jsonRun,
		"append_only":    rowsRun,
	}, nil
}

// runMySQL runs script on a fresh manager over sessionsTable (and
// messagesTable, when given, through the append-only store), then dumps
// the rows and reads every key back through another fresh manager.
func runMySQL(db *sql.DB, sessionsTable, messagesTable string, script []mysqlStep) (any, error) {
	ctx := context.Background()
	open := func() (*history.MySQLSessionManager, error) {
		opts := []history.MySQLOption{
			history.WithMySQLTableName(sessionsTable),
			history.WithMySQLPromptVersion("v3"),
		}
		if messagesTable != "" {
			store, err := history.NewMySQLAppendOnlyMessageStore(db, messagesTable)
			if err != nil {
				return nil, err
			}
			opts = append(opts, history.WithMySQLMessageStore(store))
		}
		return history.NewMySQLSessionManagerWithOptions(db, "You are terse.", opts...)
	}
	sm, err := open()
	if err != nil {
		return nil, err
	}
	forkKeys := map[string]string{}
	for i, s := range script {
		if err := runMySQLStep(ctx, sm, s, forkKeys); err != nil {
			return nil, fmt.Errorf("step %d (%s %s): %w", i, s.Op, s.Key, err)
		}
	}
	dump, err := dumpMySQL(db, sessionsTable, messagesTable, forkKeys)
	if err != nil {
		return nil, err
	}

	reader, err := open()
	if err != nil {
		return nil, err
	}
	reads := map[string]any{}
	keys := []string{"full", "s1", "s2", "gone", "absent"}
	for real := range forkKeys {
		keys = append(keys, real)
	}
	for _, key := range keys {
		got, err := reader.History(ctx, key)
		if err != nil {
			return nil, err
		}
		tasks, err := reader.AsyncTasks(ctx, key)
		if err != nil {
			return nil, err
		}
		name := key
		if fixed, ok := forkKeys[key]; ok {
			name = fixed
		}
		reads[name] = map[string]any{"history": got, "async_tasks": tasks}
	}
	queries := map[string]any{}
	for name, q := range map[string]struct {
		prefix string
		opts   history.SessionQueryOpts
	}{
		"all_by_key":    {"", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderKey, IncludeDeleted: true}},
		"s_live_by_key": {"s", history.SessionQueryOpts{OrderBy: history.SessionMetaOrderKey}},
	} {
		metas, err := reader.Query(ctx, q.prefix, q.opts)
		if err != nil {
			return nil, err
		}
		rows := make([]metaRow, 0, len(metas))
		for _, m := range metas {
			key := m.Key
			if fixed, ok := forkKeys[key]; ok {
				key = fixed
			}
			rows = append(rows, metaRow{Key: key, MessageCount: m.MessageCount, Title: m.Title, Deleted: m.DeletedAt != nil})
		}
		queries[name] = rows
	}
	return map[string]any{"rows": dump, "reads": reads, "queries": queries}, nil
}

func runMySQLStep(ctx context.Context, sm *history.MySQLSessionManager, s mysqlStep, forkKeys map[string]string) error {
	switch s.Op {
	case "save":
		return sm.SaveHistory(ctx, s.Key, s.Messages)
	case "save_async_tasks":
		return sm.SaveAsyncTasks(ctx, s.Key, s.Tasks)
	case "profile":
		return sm.UpdateBehaviorSummary(s.Key, s.Text)
	case "set_title":
		return sm.SetTitle(ctx, s.Key, s.Title)
	case "soft_delete":
		return sm.SoftDelete(ctx, s.Key)
	case "delete":
		return sm.Delete(ctx, s.Key)
	case "fork":
		key, err := sm.Fork(ctx, s.Key, s.At)
		if err != nil {
			return err
		}
		if got := forkKeyRE.ReplaceAllString(key, "-fork-XXXXXXXX"); got != s.To {
			return fmt.Errorf("fork key %q does not match %q", key, s.To)
		}
		forkKeys[key] = s.To
		return nil
	}
	return fmt.Errorf("unknown op %q", s.Op)
}

// dumpMySQL returns every row of the tables, ordered, with the JSON
// columns decoded and fork keys replaced. Times are left out: they are
// the clock's, and Go's are whole seconds; deleted_at is kept as a flag.
func dumpMySQL(db *sql.DB, sessionsTable, messagesTable string, forkKeys map[string]string) (any, error) {
	fixKey := func(k string) string {
		if fixed, ok := forkKeys[k]; ok {
			return fixed
		}
		return k
	}
	decode := func(s sql.NullString) (any, error) {
		if !s.Valid {
			return nil, nil
		}
		var v any
		err := json.Unmarshal([]byte(s.String), &v)
		return v, err
	}
	rows, err := db.Query(fmt.Sprintf(`SELECT session_key, CAST(messages AS CHAR), behavior,
		CAST(async_tasks AS CHAR), title, deleted_at IS NOT NULL
		FROM %s ORDER BY CAST(session_key AS BINARY)`, sessionsTable))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var sessions []map[string]any
	for rows.Next() {
		var key string
		var messages, behavior, tasks, title sql.NullString
		var deleted bool
		if err := rows.Scan(&key, &messages, &behavior, &tasks, &title, &deleted); err != nil {
			return nil, err
		}
		msgs, err := decode(messages)
		if err != nil {
			return nil, err
		}
		ts, err := decode(tasks)
		if err != nil {
			return nil, err
		}
		sessions = append(sessions, map[string]any{
			"session_key": fixKey(key), "messages": msgs, "behavior": nullable(behavior),
			"async_tasks": ts, "title": nullable(title), "deleted": deleted,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	out := map[string]any{"sessions": sessions}
	if messagesTable == "" {
		return out, nil
	}
	mrows, err := db.Query(fmt.Sprintf(`SELECT session_key, idx, CAST(payload AS CHAR)
		FROM %s ORDER BY CAST(session_key AS BINARY), idx`, messagesTable))
	if err != nil {
		return nil, err
	}
	defer mrows.Close()
	var messages []map[string]any
	for mrows.Next() {
		var key string
		var idx int
		var payload sql.NullString
		if err := mrows.Scan(&key, &idx, &payload); err != nil {
			return nil, err
		}
		p, err := decode(payload)
		if err != nil {
			return nil, err
		}
		messages = append(messages, map[string]any{"session_key": fixKey(key), "idx": idx, "payload": p})
	}
	out["messages"] = messages
	return out, mrows.Err()
}

func nullable(s sql.NullString) any {
	if !s.Valid {
		return nil
	}
	return s.String
}

// showCreate returns the DDL MySQL reports for table, its name replaced by
// placeholder.
func showCreate(db *sql.DB, table, placeholder string) (string, error) {
	var name, ddl string
	if err := db.QueryRow("SHOW CREATE TABLE "+table).Scan(&name, &ddl); err != nil {
		return "", err
	}
	if !strings.Contains(ddl, "`"+table+"`") {
		return "", errors.New("DDL does not name " + table)
	}
	return strings.ReplaceAll(ddl, "`"+table+"`", placeholder), nil
}
