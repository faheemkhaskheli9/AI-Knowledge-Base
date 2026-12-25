"""Self-test for kb.py: search quality, abstention, provenance, expiry and export.

Run:  python -m unittest test_kb   (stdlib only, also in CI)
search_eval.json holds questions in a user's words with the topics that answer them; an empty
list means out of scope, so search must return no strong match. The ranking was tuned on these
questions by their author: they catch regressions and are not an independent quality measure.
"""
import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import build_index
import kb

ROOT = build_index.ROOT
MIN_RECALL_AT_5, MIN_MRR = 0.9, 0.7
TOPIC = """---
title: {title}
category: models
tags: [example]
use_cases:
  - {use}
status: {status}
last_verified: 2026-10-01
sources:
  - https://example.com/a#part
{extra}---
# {title}

## Summary
{body}

## Pricing
The zebra tier costs less.{marker}
"""


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = kb.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = kb.records()

    def test_search_quality(self):
        cases = json.loads((ROOT / "search_eval.json").read_text(encoding="utf-8"))
        topics = {r["topic"] for r in self.recs}
        reciprocal = []
        for case in cases:
            self.assertLessEqual(set(case["expect"]), topics, case["q"])
            hits = kb.search(case["q"], self.recs)
            if case["expect"]:
                got = [r["topic"] for _, _, r in hits]
                reciprocal.append(next((1 / i for i, t in enumerate(got, 1) if t in case["expect"]), 0))
            else:
                self.assertTrue(all(c < kb.STRONG_COVERAGE for _, c, _ in hits), case["q"])
        recall = sum(r > 0 for r in reciprocal) / len(reciprocal)
        mrr = sum(reciprocal) / len(reciprocal)
        print(f"kb: {len(cases)} questions, recall@5 {recall:.2f}, MRR {mrr:.2f}")
        self.assertGreaterEqual(recall, MIN_RECALL_AT_5)
        self.assertGreaterEqual(mrr, MIN_MRR)

    def test_records(self):
        self.assertEqual(kb.records(), self.recs)
        self.assertEqual(len({r["id"] for r in self.recs}), len(self.recs))
        self.assertTrue(all(r["text"] and r["sources"] for r in self.recs))
        self.assertTrue(all(r["stale"] for r in kb.records(date.today() + timedelta(days=3650))))

    def test_cli(self):
        code, out, _ = run("search", "retrieval", "augmented", "generation", "-n", "2", "--json")
        rows = [json.loads(line) for line in out.splitlines()]
        self.assertEqual((code, len(rows)), (0, 2))
        self.assertIn(rows[0]["match"], ("strong", "weak"))
        self.assertEqual(run("search", "xyzzy plugh")[0], 1)
        self.assertEqual(run("search", "how do I")[0], 1)  # only stop words
        code, out, _ = run("read", "llm-apps/rag-basics.md", "gotchas")
        self.assertEqual((code, out.count("\n## ")), (0, 1))
        self.assertEqual(run("read", "no-such-topic")[0], 1)
        self.assertEqual(run("read", "rag-basics", "no-such-section")[0], 1)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "models").mkdir()
        patcher = patch.object(build_index, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, name="alpha", status="stable", marker="", extra="", body="Plain facts about alpha."):
        (self.root / "models" / f"{name}.md").write_text(TOPIC.format(
            title=name.title(), use=f"use {name}", status=status, marker=marker, extra=extra, body=body), encoding="utf-8")

    def test_expiry_boundary(self):
        self.write(marker=" <!-- valid-until: 2026-11-10 -->")
        for today, expired in ((date(2026, 11, 10), False), (date(2026, 11, 11), True)):
            summary, pricing = kb.records(today)
            self.assertFalse(summary["expired"])
            self.assertEqual((pricing["expires"], pricing["expired"]), ("2026-11-10", expired))
            self.assertEqual((kb.trusted(summary), kb.trusted(pricing)), (True, not expired))
        self.write(marker=" <!-- valid-until: 2026-13-40 -->")
        self.assertTrue(kb.records(date(2026, 11, 1))[1]["expired"])

    def test_stale_boundary(self):
        self.write()
        self.assertTrue(kb.trusted(kb.records(date(2026, 12, 30))[0]))
        self.assertFalse(kb.trusted(kb.records(date(2026, 12, 31))[0]))

    def test_review_signals_are_separate(self):
        code = "```python\nprint(1)\n```"
        for status, body, code_check, evidence in (
                ("stable", code, "ran", "not-recorded"), ("draft", code, "not-run", "not-recorded"),
                ("needs-review", code, "needs-review", "not-recorded"),
                ("stable", "Prose.", "no-code", "second-reader"), ("draft", "Prose.", "no-code", "not-recorded")):
            self.write(status=status, body=body)
            rec = kb.records(date(2026, 10, 2))[0]
            self.assertEqual((rec["code_check"], rec["evidence_review"]), (code_check, evidence))
            self.assertEqual(kb.trusted(rec), status == "stable")

    def test_rename_keeps_ids(self):
        self.write("alpha")
        before = [r["id"] for r in kb.records()]
        (self.root / "models" / "alpha.md").unlink()
        self.write("beta", extra="id: alpha\n")
        self.assertEqual([r["id"] for r in kb.records()], before)
        for name in ("alpha", "beta"):
            self.assertEqual(run("read", name, "summary")[0], 0)

    def test_export_is_deterministic_and_carries_provenance(self):
        self.write("beta", status="draft")
        self.write("alpha")
        first, second = run("export")[1], run("export")[1]
        self.assertEqual(first, second)
        rows = [json.loads(line) for line in first.splitlines()]
        self.assertEqual([r["id"] for r in rows], ["alpha#summary", "alpha#pricing", "beta#summary", "beta#pricing"])
        self.assertEqual(rows[0]["sources"], ["https://example.com/a#part"])
        self.assertEqual(rows[0]["schema_version"], kb.SCHEMA_VERSION)
        self.assertIsNone(rows[0]["license"])
        self.assertIn("commit", rows[0])
        self.write("alpha", body="Changed.")
        changed = [json.loads(line) for line in run("export")[1].splitlines()]
        self.assertNotEqual(changed[0]["text_sha256"], rows[0]["text_sha256"])
        self.assertEqual(changed[1]["text_sha256"], rows[1]["text_sha256"])

    def test_trusted_export_drops_drafts(self):
        self.write("alpha")
        self.write("beta", status="draft")
        real = kb.records
        with patch.object(kb, "records", lambda: real(date(2026, 10, 2))):
            rows = [json.loads(line) for line in run("export", "--trusted")[1].splitlines()]
        self.assertEqual({r["topic"] for r in rows}, {"alpha"})


if __name__ == "__main__":
    unittest.main()
