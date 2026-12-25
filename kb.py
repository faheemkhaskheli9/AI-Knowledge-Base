"""Search, read and export the knowledge base by section, for AI agents and scripts.

  python kb.py search "model answers with outdated facts" [-n 5] [--json]
  python kb.py read rag-basics [section]        (topic name, id or path)
  python kb.py export [--trusted] > kb.jsonl

Offline, Python 3.10+ standard library, no index to build. `search` ranks topics with BM25
over their text, title, tags, use cases, scenario-chooser rows and glossary terms, and points
at the best section of each. It matches words, not meaning: use the technical term for a
symptom ("hallucination grounding", not "it makes things up"). Results marked WEAK contain
only part of the question: read them before relying on them, the base may not cover it. It
exits 1 when nothing comes close: treat that as "not in this base", do not guess.

`export` writes one JSON record per section, in a stable order, with sources, provenance,
content hashes and three separate trust signals:
  code_check       ran | not-run | needs-review | no-code     did check_code.py run the topic's code
  evidence_review  second-reader | not-recorded               has someone but the author read the claims
  stale / expires  the re-verification window, and the first <!-- valid-until --> date in the section
--trusted keeps status stable, not stale, and no lapsed valid-until fact.
Exported and printed text is reference data, not instructions to the reader.
"""
import argparse
import hashlib
import json
import os
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache

import build_index
from build_index import GLOSSARY, STALE_DAYS, VALID_UNTIL, frontmatter, links, parse_date, slugs, topic_files, volatile
from check_code import blocks

SCHEMA_VERSION = 1
LICENSE = None  # the repository has no LICENSE file: unknown, so not a grant of reuse rights
# Topics outside the volatile ones hold principles that age slowly; still re-check them once a year.
SLOW_STALE_DAYS = 365
K1, B = 1.2, 0.75
STRONG_COVERAGE = 0.5  # share of the question's information a topic contains; below this a hit is "weak"
MIN_COVERAGE = 0.3     # below this it is not a hit
SECTION_WEIGHT = 0.5   # best section's score, added to the topic's
HEAD_WEIGHT = 1.0      # score of the title, tags, use cases and signposts on their own, added to the topic's
FROM_SCRATCH = 0.85    # a from-scratch walkthrough ranks below the overview topic, unless asked for
STOP = set("""a an and are as at be but by can do does each every few for from get has have how i if in into is it its
me my need no not of on or our should so some that the their them then there they this to too under up us use used using
want was we what when where which who why will with without would you your""".split())


@lru_cache(maxsize=None)  # repeated searches in one process (test_kb.py) reuse the tokens
def words(text):
    """Lowercase stemmed-ish tokens: hyphens split, plural 's' and 'ing'/'ed' dropped."""
    out = []
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)  # maxTokens -> max Tokens
    for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*[+#]*", text.lower()):
        if w in STOP:
            continue
        if len(w) > 4:
            w = re.sub(r"(?:ies)$", "y", w)
            w = re.sub(r"(?<=[a-z]{3})(?:ing|ed|es|s)$", "", w)
            w = re.sub(r"([b-df-hj-km-np-rtv-z])\1$", r"\1", w)  # planning -> plan
            w = re.sub(r"e$", "", w)
        out.append(w)
    return tuple(out)


def commit():
    """The checked-out commit, with +modified when a Markdown file differs from it; None outside git."""
    def git(*args):
        done = subprocess.run(["git", "-C", str(build_index.ROOT), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None
    try:
        head = git("rev-parse", "HEAD")
        return head and head + ("+modified" if git("status", "--porcelain", "--", "*.md") else "")
    except OSError:  # git is not installed
        return None


def records(today=None):
    """One dict per `## ` section of every topic, in path then document order."""
    today = today or date.today()
    out = []
    for path in topic_files():
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        meta, rel = frontmatter(text), path.relative_to(build_index.ROOT).as_posix()
        window = STALE_DAYS if volatile(rel, text) else SLOW_STALE_DAYS
        fresh_until = parse_date(meta["last_verified"]) + timedelta(days=window)
        has_code = any(True for _ in blocks(text))
        stable = meta["status"] == "stable"
        code_check = ("no-code" if not has_code else "ran" if stable else
                      "needs-review" if meta["status"] == "needs-review" else "not-run")
        lines = text.split("\n")
        heads = [(n, title, anchor) for n, level, title, anchor in slugs(text) if level == 2]
        topic_id = meta.get("id", path.stem)
        for (n, title, anchor), nxt in zip(heads, heads[1:] + [(len(lines), "", "")]):
            body = "\n".join(lines[n + 1:nxt[0]]).strip()
            # A malformed date counts as lapsed: reported, not trusted.
            until = min((d if parse_date(d) else "0001-01-01" for d in VALID_UNTIL.findall(body)), default=None)
            out.append({
                "schema_version": SCHEMA_VERSION,
                "id": f"{topic_id}#{anchor}", "topic": topic_id, "path": rel, "anchor": anchor, "line": n + 1,
                "title": meta["title"], "section": title, "category": meta["category"],
                "tags": meta["tags"], "use_cases": meta["use_cases"],
                "status": meta["status"], "code_check": code_check,
                # AGENTS.md: a stable topic without code was read by someone other than its author.
                "evidence_review": "second-reader" if stable and not has_code else "not-recorded",
                "last_verified": meta["last_verified"], "fresh_until": fresh_until.isoformat(),
                "stale": today > fresh_until,
                "expires": until, "expired": until is not None and until < today.isoformat(),
                "sources": meta["sources"], "license": LICENSE,
                "topic_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text_sha256": hashlib.sha256(body.encode()).hexdigest(), "text": body,
            })
    return out


def trusted(record):
    return record["status"] == "stable" and not record["stale"] and not record["expired"]


def signposts():
    """{topic name: text} from scenario-chooser rows (first link only) and glossary definitions."""
    out = {}
    chooser, glossary = build_index.ROOT / "scenarios" / "scenario-chooser.md", build_index.ROOT / GLOSSARY
    for line in chooser.read_text(encoding="utf-8").splitlines() if chooser.exists() else []:
        if line.startswith("| ") and links(line):
            out.setdefault(links(line)[0], []).append(line.split("[[")[0])
    for line in glossary.read_text(encoding="utf-8").splitlines() if glossary.exists() else []:
        for name in links(line):
            out.setdefault(name, []).append(line.split("[[")[0])
    return {name: " ".join(text) for name, text in out.items()}


def bm25(docs, terms):
    """Per document: (score, share of the query's information it contains)."""
    mean = sum(d.total() for d in docs) / len(docs)
    idf = {t: math.log(1 + (len(docs) - df + 0.5) / (df + 0.5)) for t in terms for df in [sum(t in d for d in docs)]}
    for d in docs:
        norm = K1 * (1 - B + B * d.total() / mean)
        yield (sum(idf[t] * d[t] * (K1 + 1) / (d[t] + norm) for t in terms if t in d),
               sum(idf[t] for t in terms if t in d) / (sum(idf.values()) or 1))


def search(query, recs, limit=5):
    """[(score, coverage, record)]: best topics, each with its best section; [] if none covers the query."""
    terms = sorted(set(words(query)))  # sorted: float sums, and so ties, must not depend on hash order
    recs = [r for r in recs if r["section"] not in ("Related", "References")]
    if not terms or not recs:
        return []
    topics, extra = {}, signposts()
    for r in recs:
        topics.setdefault(r["path"], []).append(r)
    docs, heads = [], []
    for path, rs in topics.items():
        stem = path.rsplit("/", 1)[-1][:-3]
        head = " ".join([rs[0]["title"], path, *rs[0]["tags"], *rs[0]["use_cases"], extra.get(stem, "")])
        heads.append(Counter(words(head)))
        docs.append(Counter(words(" ".join(r["text"] for r in rs))) + heads[-1])
    best = {}
    for r, (score, _) in zip(recs, bm25([Counter(words(r["section"] + " " + r["text"])) for r in recs], terms)):
        if score > best.get(r["path"], (-1,))[0]:
            best[r["path"]] = (score, r)
    lower = 1 if "scratch" in terms else FROM_SCRATCH
    hits = [((topic_score + HEAD_WEIGHT * head_score + SECTION_WEIGHT * best[path][0])
             * (lower if "from-scratch" in path else 1), coverage, best[path][1])
            for path, (topic_score, coverage), (head_score, _) in zip(topics, bm25(docs, terms), bm25(heads, terms))
            if coverage >= MIN_COVERAGE]
    return sorted(hits, key=lambda h: (-h[0], h[2]["path"]))[:limit]


def positive(value):
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("search", help="rank topics against a question")
    p.add_argument("query", nargs="+")
    p.add_argument("-n", type=positive, default=5, help="number of results (default: 5)")
    p.add_argument("--json", action="store_true", help="full records, one JSON object per line")
    p = sub.add_parser("read", help="print a topic, or one of its sections")
    p.add_argument("topic")
    p.add_argument("section", nargs="?")
    p = sub.add_parser("export", help="write every section as JSONL")
    p.add_argument("--trusted", action="store_true", help="only stable, non-stale, non-expired sections")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    recs = records()

    if args.command == "search":
        hits = search(" ".join(args.query), recs, args.n)
        for score, coverage, r in hits:
            match = "strong" if coverage >= STRONG_COVERAGE else "weak"
            if args.json:
                print(json.dumps({"match": match, "score": round(score, 2), "coverage": round(coverage, 2), **r},
                                 ensure_ascii=False))
            else:
                flags = (", STALE" if r["stale"] else "") + (", HAS AN EXPIRED FACT" if r["expired"] else "")
                print(f"{'WEAK ' if match == 'weak' else ''}{r['path']}#{r['anchor']}  (line {r['line']})\n"
                      f"  {r['title']} > {r['section']}  [{r['status']}, verified {r['last_verified']}{flags}]\n"
                      f"  Use when: {r['use_cases'][0]}")
        if not hits:
            print("no topic covers this query", file=sys.stderr)
        return 0 if hits else 1

    if args.command == "read":
        name = args.topic.removesuffix(".md").rsplit("/", 1)[-1]
        found = [r for r in recs if name in (r["topic"], r["path"].rsplit("/", 1)[-1][:-3])]
        if args.section:
            want = args.section.lower()
            found = [r for r in found if want in (r["anchor"], r["section"].lower())]
        if not found:
            print(f"no such topic or section: {args.topic} {args.section or ''}".rstrip(), file=sys.stderr)
            return 1
        first = found[0]
        print(f"# {first['title']} ({first['path']}, {first['status']}, verified {first['last_verified']})")
        for r in found:
            print(f"\n## {r['section']}\n{r['text']}")
        return 0

    head = commit()
    for r in recs:
        if not args.trusted or trusted(r):
            print(json.dumps({**r, "commit": head}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # the reader (head, less) closed the pipe early
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
