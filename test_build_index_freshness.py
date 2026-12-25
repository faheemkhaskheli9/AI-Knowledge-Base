"""Regression checks for index verification dates and configurable freshness."""
import contextlib
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import build_index


class FreshnessTests(unittest.TestCase):
    def test_age_boundary_and_custom_threshold(self):
        meta = {"last_verified": "2026-07-17"}
        today = date(2026, 10, 15)
        self.assertFalse(build_index.stale(meta, "models/test.md", today))
        self.assertTrue(build_index.stale(meta, "models/test.md", today, stale_days=89))
        self.assertFalse(build_index.stale(meta, "models/test.md", today, stale_days=91))
        self.assertFalse(build_index.stale(meta, "models/test.md", today, stale_days=10**12))

    def test_scope_and_invalid_dates(self):
        today = date(2026, 10, 15)
        for meta in ({}, {"last_verified": "invalid"}):
            self.assertTrue(build_index.stale(meta, "setup/test.md", today))
            self.assertFalse(build_index.stale(meta, "concepts/test.md", today))
            self.assertTrue(build_index.stale(meta, "llm-apps/test.md", today, "gpt-5.1"))

    def test_index_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_index, "ROOT", Path(tmp)):
            folder = Path(tmp) / "models"
            folder.mkdir()
            (folder / "example.md").write_text('''---
title: Example
category: models
last_verified: 2000-01-01
status: draft
tags: [example]
use_cases:
  - test freshness
sources:
  - https://example.com
---
# Example
''', encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                build_index.main(["--stale", "30"])
            index = (Path(tmp) / "INDEX.md").read_text(encoding="utf-8")
            self.assertIn("| Status | Verified |", index)
            self.assertIn("| draft | 2000-01-01 |", index)
            self.assertIn("not verified in 30 days", output.getvalue())
            self.assertIn("models/example.md (2000-01-01)", output.getvalue())
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                build_index.main(["--strict", "--stale", "30"])

    def test_llms_txt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_index, "ROOT", Path(tmp)):
            for folder, title, use in (("models", "Example", "pick a model"), ("scenarios", "Chooser", "start here")):
                (Path(tmp) / folder).mkdir()
                (Path(tmp) / folder / f"{title.lower()}.md").write_text(
                    f"---\ntitle: {title}\ncategory: {folder}\ntags: [example]\nstatus: draft\n"
                    f"last_verified: 2026-10-15\nuse_cases:\n  - {use}\n  - second use\n"
                    f"sources:\n  - https://example.com\n---\n# {title}\n",
                    encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                build_index.main([])
            lines = (Path(tmp) / "llms.txt").read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines[0].startswith("# "))
        self.assertTrue(lines[2].startswith("> "))
        # Same category order as INDEX.md (scenarios first), one link line per topic with its first use case.
        self.assertLess(lines.index("## scenarios"), lines.index("## models"))
        self.assertIn("- [Chooser](scenarios/chooser.md): start here (status: draft; verified: 2026-10-15)", lines)
        self.assertIn("- [Example](models/example.md): pick a model (status: draft; verified: 2026-10-15)", lines)

    def test_entry_point_links_checked_but_not_indexed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_index, "ROOT", Path(tmp)):
            (Path(tmp) / "concepts").mkdir()
            (Path(tmp) / "concepts" / "tokens.md").write_text(
                "---\ntitle: Tokens\ncategory: concepts\ntags: [tokens]\nstatus: draft\nlast_verified: 2026-10-15\n"
                "use_cases:\n  - count tokens\nsources:\n  - https://example.com\n---\n# Tokens\n",
                encoding="utf-8")
            glossary, paths = Path(tmp) / "glossary.md", Path(tmp) / "learning-paths.md"
            glossary.write_text("# Glossary\n\n- **Token** - a unit of text. [[tokens]]\n", encoding="utf-8")
            paths.write_text("# Learning paths\n\n1. [[tokens]] - start here.\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                build_index.main([])
            index = (Path(tmp) / "INDEX.md").read_text(encoding="utf-8")
            llms = (Path(tmp) / "llms.txt").read_text(encoding="utf-8")
            self.assertIn("1 topics", index)
            self.assertNotIn("](glossary.md)", index)
            self.assertNotIn("](learning-paths.md)", index)
            self.assertIn("- [Glossary](glossary.md):", llms)
            self.assertIn("- [Learning paths](learning-paths.md):", llms)
            # Entry-point links do not rescue an orphan topic.
            self.assertIn("concepts/tokens.md", output.getvalue())
            for broken_file in (glossary, paths):
                text = broken_file.read_text(encoding="utf-8")
                broken_file.write_text(text + "- [[no-such-topic]]\n", encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                    build_index.main([])
                self.assertIn(f"{broken_file.name} -> [[no-such-topic]]", str(error.exception.code))
                broken_file.write_text(text, encoding="utf-8")

    def test_invalid_cli_thresholds(self):
        for value in ("-1", "abc", "1.5"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                build_index.main(["--stale", value])
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(build_index.nonnegative_days("0"), 0)


if __name__ == "__main__":
    unittest.main()
