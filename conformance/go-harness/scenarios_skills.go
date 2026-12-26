package main

import (
	"context"
	"io/fs"
	"testing/fstest"

	"github.com/hung12ct/gopheragent/pkg/skills"
)

// skillsRecord is a tree of files and what loading it gives.
type skillsRecord struct {
	Files   map[string]string `json:"files"`
	Skills  []skillRecord     `json:"skills"`
	Skipped []skippedRecord   `json:"skipped"`
	Catalog string            `json:"catalog"`
}

type skillRecord struct {
	Name          string            `json:"name"`
	Description   string            `json:"description"`
	Body          string            `json:"body"`
	Location      string            `json:"location"`
	Files         []string          `json:"files"`
	License       string            `json:"license"`
	Compatibility string            `json:"compatibility"`
	Metadata      map[string]string `json:"metadata"`
	AllowedTools  []string          `json:"allowed_tools"`
	Lenient       bool              `json:"lenient"`
}

type skippedRecord struct {
	Location string `json:"location"`
	Reason   string `json:"reason"`
}

// skillsLoad records Phase 11's skill format: frontmatter with every field,
// one YAML cannot parse, rejected ones, resource files and the catalog.
func skillsLoad() (any, error) {
	rec := skillsRecord{Files: map[string]string{
		"pdf/SKILL.md": "---\nname: pdf\ndescription: Fill in <PDF> forms & \"more\".\nlicense: MIT\n" +
			"compatibility: Needs pdftk\nmetadata:\n  author: an\n  version: \"1.0\"\nallowed-tools: read write\n---\n\n# PDF\n\nRead refs/forms.md.\n",
		"pdf/refs/forms.md":            "Mind the case.",
		"pdf/scripts/fill.py":          "print()",
		"team/sql/SKILL.md":            "---\r\nname: sql\r\ndescription: Write SQL.\r\n---\r\nUse CTEs.\r\n",
		"colon/SKILL.md":               "---\nname: colon\ndescription: Use when: the user asks\n---\nBody.",
		"folded/SKILL.md":              "---\nname: folded\ndescription: >\n  One line\n  and another.\n---\nBody.",
		"no-fence/SKILL.md":            "# Nothing",
		"no-close/SKILL.md":            "---\nname: no-close\ndescription: d\n",
		"no-description/SKILL.md":      "---\nname: no-description\n---\n",
		"wrong-name/SKILL.md":          "---\nname: other\ndescription: d\n---\n",
		"bad_name/SKILL.md":            "---\nname: bad_name\ndescription: d\n---\n",
		"unknown-field/SKILL.md":       "---\nname: unknown-field\ndescription: d\nauthor: me\n---\n",
		"zeta/pdf/SKILL.md":            "---\nname: pdf\ndescription: Second.\n---\n",
		"node_modules/hidden/SKILL.md": "---\nname: hidden\ndescription: d\n---\n",
	}}
	fsys := fstest.MapFS{}
	for name, content := range rec.Files {
		fsys[name] = &fstest.MapFile{Data: []byte(content), Mode: fs.ModePerm}
	}
	set, err := skills.FromFS(context.Background(), fsys, skills.TrustedSource())
	if err != nil {
		return nil, err
	}
	for _, name := range set.Names() {
		s, _ := set.Get(name)
		rec.Skills = append(rec.Skills, skillRecord{
			Name: s.Name, Description: s.Description, Body: s.Body, Location: s.Location, Files: s.Files,
			License: s.License, Compatibility: s.Compatibility, Metadata: s.Metadata,
			AllowedTools: s.AllowedTools, Lenient: s.Lenient,
		})
	}
	for _, s := range set.Skipped() {
		rec.Skipped = append(rec.Skipped, skippedRecord{Location: s.Location, Reason: s.Reason.String()})
	}
	rec.Catalog = set.Catalog()
	return rec, nil
}
