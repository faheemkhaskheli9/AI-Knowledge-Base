"""Run the python code blocks in each topic, so "minimal and runnable" is tested.

    python check_code.py                 # run everything runnable here, exit 1 on a failure
    python check_code.py concepts/x.md   # only these files
    python check_code.py --promote       # also set status: passing -> stable, failing stable -> needs-review

The blocks of one file are joined in order and run as one script in an empty
temp dir (120 s limit). A file is skipped, not failed, when it needs a package
that is not installed, network access, credentials or a model/dataset download.
A slow benchmark can raise its limit with `<!-- check-timeout: 900 -->` anywhere in the file.
Mark a deliberate fragment with `<!-- skip-check: reason -->` on the line above
its fence. stdlib only; the topic code needs numpy, scikit-learn, etc. installed.
"""
import argparse
import ast
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

from build_index import ROOT, SKIP, frontmatter

TIMEOUT = 120
NEEDS_NETWORK = re.compile(
    r"API_KEY|os\.environ|getenv|from_pretrained|load_dataset|fetch_\w+\(|hf_hub|"
    r"requests\.|httpx|urlopen|input\(|\.pull\(|snapshot_download|\.from_env\("
)
NETWORK_MODULES = {"openai", "anthropic", "requests", "httpx", "mcp", "huggingface_hub", "datasets",
                   "transformers", "sentence_transformers", "trl", "peft", "diffusers", "langchain",
                   "llama_index", "chromadb", "faiss", "ollama", "vllm", "whisper", "openai_whisper",
                   "gradio", "streamlit", "fastapi", "uvicorn", "cv2", "ultralytics", "timm", "google"}
LIMIT = re.compile(r"<!--\s*check-timeout:\s*(\d+)\s*-->")
FENCE = re.compile(r"(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})(?P<info>.*)")
SKIP_CHECK = re.compile(r"[ \t]*<!--\s*skip-check:[^>]*-->[ \t]*")


def imported(code):
    """Top-level module names imported anywhere in code; None if it does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            mods.add(n.module.split(".")[0])
    return mods


def missing_modules(code):
    """Imported modules that are not installed. A top-level name can be a namespace package shared by
    several distributions (google.genai, google.colab), so the part below one is looked up as well."""
    missing = set()
    for name in imported(code) - {"__future__"}:
        spec = importlib.util.find_spec(name)
        if spec is None:
            missing.add(name)
        elif spec.origin is None and spec.submodule_search_locations is not None:
            for n in ast.walk(ast.parse(code)):
                if isinstance(n, ast.Import):
                    names = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                    names = [f"{n.module}.{a.name}" for a in n.names]
                else:
                    continue
                parts = [".".join(x.split(".")[:2]) for x in names if x.startswith(name + ".")]
                missing.update(p for p in parts if importlib.util.find_spec(p) is None)
    return sorted(missing)


def blocks(text):
    """Extract complete Python fences and remove their Markdown indentation."""
    snippets = []
    body = []
    fence = ""
    indent = 0
    include = False
    skip_next = False
    for line in StringIO(text, newline=None):
        content = line.rstrip("\n")
        marker = FENCE.fullmatch(content)
        if fence:
            if marker and marker["fence"].startswith(fence) and not marker["info"].strip(" \t"):
                if include:
                    snippets.append("".join(body))
                    body.clear()
                fence = ""
            elif include:
                spaces = len(line) - len(line.lstrip(" "))
                body.append(line[min(indent, spaces):])
        elif marker and (marker["fence"][0] != "`" or "`" not in marker["info"]):
            padding, fence, language = marker.groups()
            indent = len(padding)
            include = not skip_next and language.strip(" \t") in {"python", "py"}
            skip_next = False
        elif content.strip():
            skip_next = SKIP_CHECK.fullmatch(content) is not None
    return snippets


def check(path):
    rel = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8")
    code = "\n".join(blocks(text))
    limit = int(LIMIT.search(text).group(1)) if LIMIT.search(text) else TIMEOUT
    if not code.strip():
        return rel, "none", ""
    mods = imported(code)
    if mods is None:
        return rel, "fail", "does not parse (SyntaxError)"
    if mods & NETWORK_MODULES or NEEDS_NETWORK.search(code):
        return rel, "skip", "needs network, credentials or a download"
    missing = missing_modules(code)
    if missing:
        return rel, "skip", "not installed: " + ", ".join(missing)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "topic.py"
        script.write_text(code, encoding="utf-8")
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0", "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        try:
            r = subprocess.run([sys.executable, str(script)], cwd=tmp, env=env, capture_output=True,
                               text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            return rel, "fail", f"timed out after {limit} s"
    if r.returncode:
        lines = [l for l in r.stderr.strip().splitlines() if l.strip()]
        return rel, "fail", lines[-1][:200] if lines else f"exit {r.returncode}"
    return rel, "pass", ""


def set_status(path, status):
    text = path.read_text(encoding="utf-8")
    new = re.sub(r"^(status:[ \t]*)[A-Za-z-]+", lambda m: m.group(1) + status, text, count=1, flags=re.M)
    if new != text:
        path.write_text(new, encoding="utf-8", newline="\n")
    return new != text


def locate(name):
    """A file argument, relative to the current folder or to the repo root; None if it is not a file in the repo."""
    for base in (Path.cwd(), ROOT):
        path = (base / name).resolve()
        if path.is_file() and path.is_relative_to(ROOT):
            return path
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.jobs < 1:
        ap.error("--jobs must be at least 1")
    if a.files:
        paths = [locate(f) for f in a.files]
        missing = [f for f, p in zip(a.files, paths) if p is None]
        if missing:
            ap.error(f"no such file in this repo: {', '.join(missing)}")
    else:
        paths = [p for p in sorted(ROOT.rglob("*.md")) if p.name not in SKIP and not p.relative_to(ROOT).as_posix().startswith(".")]
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(check, paths))
    count = {k: 0 for k in ("pass", "fail", "skip", "none")}
    changed = 0
    for (rel, state, why), path in zip(results, paths):
        count[state] += 1
        if state == "fail":
            print(f"[x] {rel}: {why}")
        if a.promote:
            meta = frontmatter(path.read_text(encoding="utf-8")) or {}
            cur = meta.get("status")
            if state == "pass" and cur == "draft" and meta.get("sources"):
                changed += set_status(path, "stable")
            elif state == "fail" and cur == "stable":
                changed += set_status(path, "needs-review")
    skips = {}
    for rel, state, why in results:
        if state == "skip":
            skips[why.split(":")[0]] = skips.get(why.split(":")[0], 0) + 1
    print(f"passed {count['pass']}, failed {count['fail']}, skipped {count['skip']} {skips or ''}, no code {count['none']}")
    if a.promote:
        print(f"status changed in {changed} file(s); run python build_index.py")
    return 1 if count["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
