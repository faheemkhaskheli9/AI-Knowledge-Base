"""Regenerate INDEX.md and llms.txt from the frontmatter of every topic file.

Run after adding or editing a topic:  python build_index.py
CI runs  python build_index.py --strict  so orphan/unreached warnings fail too.
glossary.md and learning-paths.md are not topics, but a broken [[link]] in them fails the build.
Fails on frontmatter that validate() rejects: duplicate or unknown keys, a missing or wrongly typed field,
a category that is not the folder, an unknown status, a malformed or future last_verified, empty sources or
use_cases; and on two topics that one [[link]] or id could mean, or a [[topic#section]] with no such heading.
Use --stale DAYS to change the 90-day freshness warning threshold.
Stdlib only; parses the simple frontmatter shape used in _template.md.
"""
import argparse
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
# Categories whose facts (model IDs, prices, versions) go out of date.
VOLATILE = ("models", "setup", "deployment")
# A hard-coded API model ID (claude-sonnet-5-5, gpt-5.1, gemini-3.8-flash) rots anywhere.
MODEL_ID = re.compile(r"\b(?:claude|gpt|gemini|grok|mistral|o[1-9])-[a-z0-9.-]*\d")
STALE_DAYS = 90
STATUSES = ("draft", "stable", "needs-review")
REQUIRED = {"title": str, "category": str, "status": str, "last_verified": str,
            "tags": list, "use_cases": list, "sources": list}
FIELDS = {**REQUIRED, "id": str}  # id: the old file name of a renamed topic, keeps exported ids stable
# A fact with an end date (an introductory price) carries <!-- valid-until: YYYY-MM-DD -->.
VALID_UNTIL = re.compile(r"<!--\s*valid-until:\s*(\d{4}-\d{2}-\d{2})\s*-->")
EXPIRY_DAYS = 14
# INDEX.md section order: the entry point first, then the categories in AGENTS.md order.
ORDER = ("scenarios", "concepts", "models", "llm-apps", "ml", "cv", "speech", "setup", "deployment")
# Entry points for agents: not topics (not in INDEX.md/llms.txt rows), but their [[links]] are checked.
GLOSSARY, LEARNING_PATHS = "glossary.md", "learning-paths.md"
ENTRY_POINTS = (GLOSSARY, LEARNING_PATHS)
# docs/app-guide.md documents the web apps, CHATGPT-KB-ROUTER.md routes across sibling KBs and references/
# holds research backlogs; none is a topic (also skipped by check_code, check_links and the Django site).
SKIP = {"README.md", "AGENTS.md", "CLAUDE.md", "INDEX.md", "ROADMAP.md", "_template.md", "app-guide.md",
        "CHATGPT-KB-ROUTER.md", "third-party-repository-review-2026-10.md", *ENTRY_POINTS}


def links(text):
    """[[wiki-links]] in prose; code is stripped so `[[1, 2]]` lists don't count."""
    prose = re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.S))
    return [l.strip() for l in re.findall(r"\[\[([^\]|#]+)", prose)]


def slugs(text):
    """[(line index, level, title, GitHub anchor)] for every heading outside code blocks."""
    seen, out, fence = Counter(), [], None
    for n, line in enumerate(text.replace("\r\n", "\n").split("\n")):
        mark = re.match(r" {0,3}(```+|~~~+)", line)
        if mark and fence is None:
            fence = mark.group(1)
        elif mark and mark.group(1).startswith(fence) and line.strip() == mark.group(1):
            fence = None
        head = fence is None and re.match(r"(#{1,6})[ \t]+(.+?)[ \t#]*$", line)
        if head:
            title = head.group(2)
            slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
            out.append((n, len(head.group(1)), title, f"{slug}-{seen[slug]}" if seen[slug] else slug))
            seen[slug] += 1
    return out


def anchor_links(text):
    """[(topic, anchor)] of every [[topic#anchor]] in prose."""
    prose = re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.S))
    return [(t.strip(), a.strip()) for t, a in re.findall(r"\[\[([^\]|#]+)#([^\]|]+)", prose)]


def topic_files():
    """Every topic file, sorted by path."""
    return [p for p in sorted(ROOT.rglob("*.md"))
            if p.name not in SKIP and not p.relative_to(ROOT).as_posix().startswith(".")]


def parse_date(text):
    """A strict YYYY-MM-DD date, or None."""
    try:
        return date.fromisoformat(text) if re.fullmatch(r"\d{4}-\d\d-\d\d", text) else None
    except (TypeError, ValueError):
        return None


def scalar(text):
    """A YAML scalar: quotes removed, a trailing ` # comment` dropped. A # inside quotes or a URL is kept."""
    text = text.strip()
    quoted = re.match(r"""(["'])(.*?)\1\s*(?:#.*)?$""", text)
    return quoted[2] if quoted else re.split(r"(?:^|\s)#", text, maxsplit=1)[0].strip()


def parse(text):
    """(meta, syntax errors) of a file's frontmatter; (None, [error]) if it has none."""
    m = re.match(r"---\n(.*?)\n---[ \t]*(?:\n|$)", text.replace("\r\n", "\n"), re.S)
    if not m:
        return None, ["no frontmatter block"]
    meta, errors, key = {}, [], None
    for line in m.group(1).split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        head = re.match(r"([A-Za-z_][\w-]*):(?:\s+(.*))?$", line)
        if head:
            key, val = head[1], (head[2] or "").strip()
            if key in meta:
                errors.append(f"duplicate key {key!r}")
            if val.startswith("["):
                body = re.match(r"\[(.*)\]\s*(?:#.*)?$", val)
                if not body:
                    errors.append(f"unclosed list in {key!r}")
                meta[key] = [v for v in map(scalar, re.findall(r"""(?:"[^"]*"|'[^']*'|[^,])+""", body[1] if body else "")) if v]
            else:
                val = scalar(val)
                meta[key] = val if val else []  # a bare `key:` opens a list
        elif line.startswith("  - ") and isinstance(meta.get(key), list):
            meta[key].append(scalar(line[4:]))
        else:
            errors.append(f"cannot read line {line.strip()!r}")
    return meta, errors


def frontmatter(text):
    """The frontmatter as a dict of strings and lists, or None. Empty fields are left out."""
    meta = parse(text)[0]
    return meta and {k: v for k, v in meta.items() if v}


def validate(text, rel, today):
    """Everything wrong with a topic's frontmatter, as messages; [] when it is valid."""
    meta, errors = parse(text)
    if meta is None:
        return errors
    errors += [f"unknown key {k!r}" for k in meta if k not in FIELDS]
    for key, kind in FIELDS.items():
        if not meta.get(key):
            if key in REQUIRED or key in meta:
                errors.append(f"missing or empty {key!r}")
        elif not isinstance(meta[key], kind):
            errors.append(f"{key!r} must be a {'list' if kind is list else 'single value'}")
        elif kind is list and "" in meta[key]:
            errors.append(f"empty item in {key!r}")
    folder = rel.split("/")[0]
    if isinstance(meta.get("category"), str) and meta["category"] != folder:
        errors.append(f"category {meta['category']!r} is not the folder {folder!r}")
    if isinstance(meta.get("status"), str) and meta["status"] not in STATUSES:
        errors.append(f"status {meta['status']!r} is not one of {', '.join(STATUSES)}")
    if isinstance(meta.get("last_verified"), str):
        verified = parse_date(meta["last_verified"])
        if verified is None:
            errors.append(f"last_verified {meta['last_verified']!r} is not a YYYY-MM-DD date")
        elif verified > today + timedelta(days=1):  # one day of slack: the author's time zone may be ahead of CI's
            errors.append(f"last_verified {meta['last_verified']} is in the future")
    return errors


def name_clashes(topics):
    """Errors for [(rel, stem, id)] where a [[link]], id or case-insensitive file name could mean two files."""
    owners = {}
    for rel, stem, topic_id in topics:
        for name in {stem.lower(), topic_id.lower()}:
            owners.setdefault(name, []).append(rel)
    return [f"{' and '.join(rels)}: both answer to [[{name}]]" for name, rels in sorted(owners.items()) if len(rels) > 1]


def volatile(rel, text):
    """True for a topic in a volatile folder, or one that names a model ID."""
    return rel.split("/")[0] in VOLATILE or bool(MODEL_ID.search(text))


def stale(meta, rel, today, text="", stale_days=STALE_DAYS):
    """True for a volatile topic (volatile folder, or names a model ID) whose last_verified is missing, malformed or too old."""
    if not volatile(rel, text):
        return False
    try:
        return (today - date.fromisoformat(meta.get("last_verified", ""))).days > stale_days
    except ValueError:
        return True


def cell(text):
    """Text for a Markdown table cell: an unescaped | would start a new column."""
    return text.replace("|", "\\|")


def expiring_facts(name, text, today):
    """valid-until markers in text that lapse within EXPIRY_DAYS or already have, as 'file:line (date)'."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        for until in VALID_UNTIL.findall(line):
            try:
                lapses = date.fromisoformat(until) <= today + timedelta(days=EXPIRY_DAYS)
            except ValueError:
                lapses = True  # a malformed date is reported, not trusted
            if lapses:
                found.append(f"{name}:{n} ({until})")
    return found


def build(today=None, stale_days=STALE_DAYS):
    today = today or date.today()
    rows, bad, out_links, old, groups, expiring, llms = [], [], {}, [], {}, [], {}
    names, headings, deep_links = [], {}, []
    for path in topic_files():
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        out_links[path.stem] = (rel, links(text))
        headings[path.stem] = {anchor for _, _, _, anchor in slugs(text)}
        deep_links += [(rel, topic, anchor) for topic, anchor in anchor_links(text)]
        bad += [f"{rel}: {error}" for error in validate(text, rel, today)]
        meta = frontmatter(text) or {}
        topic_id = meta.get("id", path.stem)
        names.append((rel, path.stem, topic_id if isinstance(topic_id, str) else path.stem))
        if not isinstance(meta.get("title"), str):
            continue
        if stale(meta, rel, today, text, stale_days):
            old.append(f"{rel} ({meta.get('last_verified', 'no date')})")
        expiring += expiring_facts(rel, text, today)
        uses = meta.get("use_cases", [])
        row = (
            f"| [{cell(meta['title'])}]({rel}) | {cell(', '.join(meta.get('tags', [])))} "
            f"| {cell('; '.join(uses[:3]))} | {meta.get('status', '?')} | {meta.get('last_verified', '?')} |"
        )
        rows.append(row)
        cat = meta.get("category", rel.split("/")[0])
        groups.setdefault(cat, []).append(row)
        about = uses[0] if uses else (", ".join(meta.get("tags", [])) or meta["title"])
        llms.setdefault(cat, []).append(
            f"- [{meta['title']}]({rel}): {about} "
            f"(status: {meta.get('status', '?')}; verified: {meta.get('last_verified', '?')})")
    cats = [c for c in ORDER if c in groups] + sorted(set(groups) - set(ORDER))
    out = [
        "# Index",
        "",
        "Generated by `python build_index.py` - do not edit by hand.",
        f"{len(rows)} topics. Match your task against Tags / Use when, then read the full file.",
        "",
        " | ".join(f"[{c} ({len(groups[c])})](#{c})" for c in cats),
    ]
    for c in cats:
        out += ["", f"## {c}", "", f"{len(groups[c])} topics.", "",
                "| Topic | Tags | Use when | Status | Verified |", "|---|---|---|---|---|", *groups[c]]
    out.append("")
    (ROOT / "INDEX.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    (ROOT / "llms.txt").write_text(llms_txt(cats, llms), encoding="utf-8", newline="\n")
    broken = [f"{rel} -> [[{l}]]" for rel, ls in out_links.values() for l in ls if l not in out_links]
    broken += [f"{rel} -> [[{topic}#{anchor}]]" for rel, topic, anchor in deep_links
               if topic in headings and anchor not in headings[topic]]
    broken += entry_point_broken(out_links)
    for name in ENTRY_POINTS:
        if (ROOT / name).exists():
            expiring += expiring_facts(name, (ROOT / name).read_text(encoding="utf-8"), today)
    bad += name_clashes(names)
    linked = {l for stem, (_, ls) in out_links.items() for l in ls if l != stem}
    orphans = sorted(rel for stem, (rel, _) in out_links.items() if stem not in linked)
    # Overview = any non-scenario topic that is not a from-scratch walkthrough.
    from_scenarios = {l for rel, ls in out_links.values() if rel.startswith("scenarios/") for l in ls}
    unreached = sorted(rel for stem, (rel, _) in out_links.items()
                       if "/" in rel and not rel.startswith("scenarios/")
                       and "from-scratch" not in stem and stem not in from_scenarios)
    return rows, bad, broken, orphans, old, unreached, expiring


def entry_point_broken(topics):
    """Broken [[links]] in glossary.md and learning-paths.md; they do not count as inbound links for orphans."""
    broken = []
    for name in ENTRY_POINTS:
        path = ROOT / name
        if path.exists():
            broken += [f"{name} -> [[{l}]]" for l in links(path.read_text(encoding="utf-8")) if l not in topics]
    return broken


def llms_txt(cats, entries):
    """llms.txt (llmstxt.org): H1, blockquote summary, then one link list per category."""
    out = [
        "# AI Knowledge Base",
        "",
        "> Reference on AI technologies: models, concepts, setup and code, deployment, and the"
        " scenarios each fits. One Markdown topic per file; each line is a topic and when to use it."
        " Start with scenarios/scenario-chooser.md for \"which approach for X?\".",
        "",
        "Generated by `python build_index.py` from the same frontmatter as INDEX.md - do not edit by hand."
        " AGENTS.md says how to consult and extend the base.",
        "Read the full topic before using its guidance; check last_verified and the official sources for"
        " volatile facts. stable means the code ran, not that the facts are current.",
        "",
        "## Start here",
        "",
        "- [Topic index](INDEX.md): all topics with tags, use cases, status and verification dates.",
        "- [Agent instructions](AGENTS.md): how to consult and extend this knowledge base.",
        "- Command line (Python 3.10+, no install, offline): `python kb.py search \"<question>\"` ranks topics,"
        " `python kb.py read <topic> [section]` prints one, `python kb.py export [--trusted]` writes JSONL records.",
        "- [Repository overview](README.md): layout and the local browsing tools.",
    ]
    for c in cats:
        out += ["", f"## {c}", "", *entries[c]]
    optional = [f"- [{label}]({name}): {about}" for name, label, about in (
        (GLOSSARY, "Glossary", "core terms, each linked to the topic that explains it"),
        (LEARNING_PATHS, "Learning paths", "ordered reading lists by role (beginner, LLM, ML, CV, speech, agents, MLOps)"),
    ) if (ROOT / name).exists()]
    if optional:
        out += ["", "## Optional", "", *optional]
    return "\n".join(out) + "\n"


def nonnegative_days(value):
    try:
        days = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    if days < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return days


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strict", action="store_true",
                        help="fail on orphan or unreached topics")
    parser.add_argument("--stale", type=nonnegative_days, default=STALE_DAYS,
                        metavar="DAYS", help="warn on volatile topics older than DAYS (default: 90)")
    args = parser.parse_args(argv)
    rows, bad, broken, orphans, old, unreached, expiring = build(stale_days=args.stale)
    print(f"indexed {len(rows)} topics")
    if orphans:
        print(f"warning: {len(orphans)} topic(s) no other topic links to: {orphans}")
    if unreached:
        print(f"warning: {len(unreached)} overview topic(s) no scenarios/ file links to: {unreached}")
    if old:
        print(f"warning: {len(old)} topic(s) in {'/'.join(VOLATILE)} or naming a model ID not verified in {args.stale} days, re-check their sources: {old}")
    if expiring:
        print(f"warning: {len(expiring)} valid-until fact(s) lapse within {EXPIRY_DAYS} days or already have: {expiring}")
    if bad or broken:
        raise SystemExit("\n".join(["missing/invalid frontmatter:", *(f"  {e}" for e in bad),
                                    "broken [[links]]:", *(f"  {e}" for e in broken)]))
    # --strict (CI): orphan and unreached warnings fail too; stale ones never do.
    if args.strict and (orphans or unreached):
        raise SystemExit("--strict: fix the orphan/unreached topics above")


if __name__ == "__main__":
    main()
