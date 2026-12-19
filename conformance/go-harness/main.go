// Command go-harness records conformance fixtures from the Go reference
// implementation (github.com/hung12ct/gopheragent). The Rust crates replay
// them in conformance/runner.
//
// Usage (from this directory):
//
//	go run . -out ../fixtures
//
// Output is deterministic: rerunning against the same pinned version must
// leave the fixture tree unchanged (CI checks this with git diff).
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime/debug"
)

const refModule = "github.com/hung12ct/gopheragent"

// errSkip, wrapped in a scenario's error, skips the scenario and leaves its
// fixture as it is: one that needs a service this machine lacks.
var errSkip = errors.New("skipped")

// fixture is the envelope the Rust runner decodes.
type fixture struct {
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Reference string `json:"reference"`
	Payload   any    `json:"payload"`
}

// scenario produces one fixture's payload. Dir is the subdirectory of the
// fixture root it is written to.
type scenario struct {
	Dir  string
	Name string
	Kind string
	Run  func() (any, error)
}

func main() {
	out := flag.String("out", "../fixtures", "fixture root directory")
	flag.Parse()
	if err := run(*out); err != nil {
		fmt.Fprintln(os.Stderr, "go-harness:", err)
		os.Exit(1)
	}
}

func run(root string) error {
	ref, err := referenceVersion()
	if err != nil {
		return err
	}
	for _, s := range scenarios() {
		payload, err := s.Run()
		if errors.Is(err, errSkip) {
			fmt.Fprintf(os.Stderr, "go-harness: scenario %s: %v\n", s.Name, err)
			continue
		}
		if err != nil {
			return fmt.Errorf("scenario %s: %w", s.Name, err)
		}
		f := fixture{Name: s.Name, Kind: s.Kind, Reference: ref, Payload: payload}
		if err := write(filepath.Join(root, s.Dir, s.Name+".json"), f); err != nil {
			return err
		}
	}
	return nil
}

// referenceVersion reads the pinned gopheragent version from build info so
// fixtures always name the version that actually produced them.
func referenceVersion() (string, error) {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "", fmt.Errorf("no build info")
	}
	for _, dep := range info.Deps {
		if dep.Path == refModule {
			if dep.Replace != nil {
				return "", fmt.Errorf("%s is replaced; fixtures must come from a pinned release", refModule)
			}
			return "gopheragent@" + dep.Version, nil
		}
	}
	return "", fmt.Errorf("%s not in build info", refModule)
}

func write(path string, f fixture) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err := enc.Encode(f); err != nil {
		return fmt.Errorf("encode %s: %w", path, err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("mkdir %s: %w", path, err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}
