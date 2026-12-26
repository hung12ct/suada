package main

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strconv"
	"time"

	"github.com/hung12ct/gopheragent/pkg/auditlog"
)

// auditRecord is a signed record as its integrity check sees it.
type auditRecord struct {
	Stream    string `json:"stream"`
	Sequence  uint64 `json:"sequence"`
	EventID   string `json:"event_id"`
	EventName string `json:"event_name"`
	Body      string `json:"body"`
	Signature string `json:"signature"`
}

type auditFixture struct {
	// Lines are JSONLWriter's, one per kind of event.
	Lines []json.RawMessage `json:"lines"`
	Key   string            `json:"key"`
	// Hashes maps values to their fingerprints under Key.
	Hashes map[string]string `json:"hashes"`
	// Records verify clean under Key.
	Records []auditRecord `json:"records"`
}

// auditEvents records Phase 10: the body of every kind of audit event,
// argument fingerprints, and records whose signatures Go's Verify accepts.
func auditEvents() (any, error) {
	common := auditlog.Common{
		Time:           time.Date(2026, 3, 4, 5, 6, 7, 890_000_000, time.UTC),
		TenantID:       "acme",
		ActorID:        "alice",
		ImpersonatorID: "support",
		SourceIPs:      []string{"10.0.0.1"},
		AppID:          "bot",
		SessionID:      "s-1",
		Context:        map[string]string{"ticket": "OPS-7"},
	}
	changes := []auditlog.Change{{Name: "status", OldValue: "open", NewValue: "paid"}, {Name: "note"}}
	events := []auditlog.Event{
		auditlog.ToolInvocation{
			Common: common, Tool: "refund", CallID: "c1", Outcome: auditlog.OutcomeFailure,
			Error: "no funds", Duration: 1500 * time.Microsecond,
			ArgsHMAC: "hmac-sha256:00", Args: `{"n":1}`, Result: "partial",
		},
		auditlog.ToolInvocation{Common: auditlog.Common{Time: common.Time, TenantID: "acme"}, Tool: "refund", Outcome: auditlog.OutcomeStarted},
		auditlog.ApprovalDecision{Common: common, Tool: "refund", CallID: "c1", Decision: auditlog.DecisionTimedOut},
		auditlog.PolicyDecision{Common: common, Tool: "refund", Decision: auditlog.DecisionConfirm, Policy: "finance"},
		auditlog.SecurityViolation{Common: common, Category: "hook_rejected", Detail: "injection"},
		auditlog.DataAccess{Common: common, ObjectType: "invoice", ObjectID: "inv-1", Fields: []string{"total"}, Channel: "api"},
		auditlog.DataModification{Common: common, ObjectType: "invoice", ObjectID: "inv-1", Operation: "update", Changes: changes, Outcome: auditlog.OutcomeSuccess},
		auditlog.ConfigurationChange{Common: common, ObjectType: "flag", ObjectID: "beta", Changes: changes, Outcome: auditlog.OutcomeFailure},
		auditlog.Custom{Common: common, Name: "invoice.sent", Payload: map[string]any{"to": "bob", "n": 2}},
	}
	var buf bytes.Buffer
	if err := auditlog.NewJSONLWriter(&buf).Send(context.Background(), events...); err != nil {
		return nil, err
	}
	out := auditFixture{Key: "0123456789abcdef", Hashes: map[string]string{}}
	for line := range bytes.Lines(buf.Bytes()) {
		out.Lines = append(out.Lines, json.RawMessage(bytes.TrimSpace(line)))
	}
	key := []byte(out.Key)
	for _, value := range []string{"", `{"q":"đá"}`} {
		out.Hashes[value] = auditlog.Hash(key, value)
	}
	check := make([]auditlog.Record, 0, 2)
	for i, body := range []string{`{"kind":"Custom","n":1}`, `{"kind":"Custom","t":"đá"}`} {
		r := auditRecord{
			Stream: "stream-1", Sequence: uint64(i + 1), EventID: "event-" + strconv.Itoa(i),
			EventName: "gopheragent.audit.Custom.v1", Body: body,
		}
		r.Signature = signRecord(key, r)
		out.Records = append(out.Records, r)
		check = append(check, auditlog.Record(r))
	}
	if !auditlog.Verify(key, check).OK() {
		return nil, errors.New("Verify refuses the recorded signatures")
	}
	return out, nil
}

// signRecord repeats auditlog's unexported signature; Verify confirms it.
func signRecord(key []byte, r auditRecord) string {
	m := hmac.New(sha256.New, key)
	for _, part := range []string{r.Stream, strconv.FormatUint(r.Sequence, 10), r.EventID, r.EventName, r.Body} {
		m.Write([]byte(part))
		m.Write([]byte{0})
	}
	return "hmac-sha256:" + hex.EncodeToString(m.Sum(nil))
}
