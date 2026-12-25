"""Frontmatter and link validation: what build_index.py must reject, and what it must not mangle."""
import contextlib
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import build_index

TODAY = date(2026, 10, 15)
VALID = {"title": "title: Example", "category": "category: models", "tags": "tags: [one, two]",
         "use_cases": "use_cases:\n  - pick a model", "status": "status: draft   # a comment",
         "last_verified": "last_verified: 2026-10-15", "sources": "sources:\n  - https://example.com/docs#part"}


def topic(body="# Example\n", **changes):
    return "---\n" + "\n".join(v for v in {**VALID, **changes}.values() if v) + "\n---\n" + body


class ValidateTests(unittest.TestCase):
    def errors(self, text, rel="models/example.md"):
        return build_index.validate(text, rel, TODAY)

    def test_valid(self):
        self.assertEqual(self.errors(topic()), [])
        self.assertEqual(self.errors(topic(extra="id: old-name")), [])
        self.assertEqual(self.errors(topic().replace("\n", "\r\n")), [])

    def test_rejected(self):
        for changes, message in (
                ({"extra": "status: stable"}, "duplicate key 'status'"),
                ({"extra": "sources:\n  - https://example.com"}, "duplicate key 'sources'"),
                ({"extra": "statsu: stable"}, "unknown key 'statsu'"),
                ({"title": ""}, "missing or empty 'title'"),
                ({"sources": "sources:"}, "missing or empty 'sources'"),
                ({"tags": "tags: []"}, "missing or empty 'tags'"),
                ({"tags": "tags: one"}, "'tags' must be a list"),
                ({"tags": "tags: [one, two"}, "unclosed list in 'tags'"),
                ({"title": "title:\n  - Example"}, "'title' must be a single value"),
                ({"status": "status: done"}, "status 'done' is not one of"),
                ({"category": "category: concepts"}, "category 'concepts' is not the folder 'models'"),
                ({"last_verified": "last_verified: 2026-10-17"}, "is in the future"),
                ({"last_verified": "last_verified: 2026-02-30"}, "is not a YYYY-MM-DD date"),
                ({"last_verified": "last_verified: 20261015"}, "is not a YYYY-MM-DD date"),
                ({"last_verified": "last_verified: yesterday"}, "is not a YYYY-MM-DD date"),
                ({"extra": "    deep: 1"}, "cannot read line")):
            with self.subTest(message):
                self.assertTrue(any(message in e for e in self.errors(topic(**changes))), self.errors(topic(**changes)))
        self.assertEqual(self.errors("# no frontmatter\n"), ["no frontmatter block"])

    def test_values_keep_fragments_and_quotes(self):
        meta = build_index.frontmatter(topic(
            title='title: "C# and F#: a # inside"  # comment', tags='tags: ["a, b", c#, \'d\']  # comment',
            sources='sources:\n  - "https://example.com/a#one"  # why\n  - https://example.com/b#two\n'
                    "  - 'https://example.com/c#three'"))
        self.assertEqual(meta["title"], "C# and F#: a # inside")
        self.assertEqual(meta["tags"], ["a, b", "c#", "d"])
        self.assertEqual(meta["sources"], [f"https://example.com/{x}" for x in ("a#one", "b#two", "c#three")])
        self.assertEqual(meta["status"], "draft")


class BuildTests(unittest.TestCase):
    def build_all(self, files):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_index, "ROOT", Path(tmp)):
            for rel, text in files.items():
                (Path(tmp) / rel).parent.mkdir(exist_ok=True)
                (Path(tmp) / rel).write_text(text, encoding="utf-8")
            return build_index.build(today=TODAY)

    def build(self, files):
        _, bad, broken, *_ = self.build_all(files)
        return bad, broken

    def test_ambiguous_names(self):
        for other in ("concepts/example.md", "concepts/Example.md"):
            bad, _ = self.build({"models/example.md": topic(), other: topic(category="category: concepts")})
            self.assertTrue(any("both answer to [[example]]" in e for e in bad), bad)
        bad, _ = self.build({"models/example.md": topic(), "models/new.md": topic(extra="id: example")})
        self.assertTrue(any("both answer to [[example]]" in e for e in bad), bad)

    def test_link_fragments(self):
        target = topic("# Example\n\n## Setup & code\nx\n\n```sh\n# not a heading\n```\n")
        source = topic("# New\n[[example#setup--code]] [[example]] `[[example#in-code]]`\n")
        self.assertEqual(self.build({"models/example.md": target, "models/new.md": source}), ([], []))
        source = topic("# New\n[[example#not-a-heading]] [[gone#x]]\n")
        _, broken = self.build({"models/example.md": target, "models/new.md": source})
        self.assertEqual(sorted(broken), ["models/new.md -> [[example#not-a-heading]]", "models/new.md -> [[gone]]"])

    def test_pipe_in_frontmatter_is_escaped_in_the_index(self):
        row = self.build_all({"models/a.md": topic(title="title: A | B")})[0][0]
        self.assertIn("[A \\| B](models/a.md)", row)

    def test_expiring_facts_in_topics_and_entry_points(self):
        soon, later = "<!-- valid-until: 2026-10-20 -->", "<!-- valid-until: 2027-10-20 -->"
        expiring = self.build_all({"models/a.md": topic(body=f"# A\n{later}\n"),
                                   "glossary.md": f"# Glossary\n- x {soon}\n- y {later}\n"})[-1]
        self.assertEqual(expiring, ["glossary.md:2 (2026-10-20)"])

    def test_main_fails_on_invalid_topic(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_index, "ROOT", Path(tmp)):
            (Path(tmp) / "models").mkdir()
            (Path(tmp) / "models" / "example.md").write_text(topic(extra="status: stable"), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                build_index.main([])
            self.assertIn("models/example.md: duplicate key 'status'", str(error.exception.code))


if __name__ == "__main__":
    unittest.main()
