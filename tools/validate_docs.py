#!/usr/bin/env python
"""Validate IOAI Guide / Solutions markdown documents.

Checks (per STYLE_GUIDE.md section 5):
  a. every ```python fenced block executes (fresh subprocess, MPLBACKEND=Agg,
     cwd = doc folder, 60 s timeout); ```python-noexec blocks are only
     syntax-checked with ast.parse;
  b. `$$` count is even and inline `$` count per line is even (code blocks
     ignored);
  c. every relative markdown link target resolves to an existing file
     (http(s) and #anchors ignored);
  d. mermaid blocks lint (mermaid-cli via npx if available, else a simple
     syntax lint);
  e. required template headings are present for Guide and Solutions docs.

Usage:
    python tools/validate_docs.py [--python <interpreter>] <path> [<path> ...]

Each path may be a .md file or a directory (searched recursively).
Exit code is non-zero if any check fails.

The interpreter used to run ```python blocks is chosen in this order:
``--python`` flag, ``VALIDATE_DOCS_PYTHON`` env var, ``.venv/Scripts/python.exe``
or ``.venv/bin/python`` if present, else ``sys.executable`` (what CI uses).
"""

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_python():
    """Interpreter for code blocks: env var, then project .venv, then ourselves."""
    env = os.environ.get("VALIDATE_DOCS_PYTHON")
    if env:
        return env
    for cand in (os.path.join(ROOT, ".venv", "Scripts", "python.exe"),
                 os.path.join(ROOT, ".venv", "bin", "python")):
        if os.path.exists(cand):
            return cand
    return sys.executable


VENV_PY = default_python()

TIMEOUT = 60

FENCE_RE = re.compile(r"^(\s*)```(\S*)\s*$")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")

GUIDE_HEADINGS = [
    "## What you will be able to do",
    "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8.",
    "## 9.", "## 10. Exercises",
    "## References",
]
SOLUTION_HEADINGS = [
    "## 1. The problem, restated",
    "## 2. Thinking process",
    "## 3. The solution (no code)",
    "## 4. Optimizing the solution",
    "## 5. Solution code",
    "## 6. What to take away",
]

MERMAID_TYPES = (
    "flowchart", "graph", "sequenceDiagram", "classDiagram", "stateDiagram",
    "stateDiagram-v2", "erDiagram", "journey", "gantt", "pie", "quadrantChart",
    "requirementDiagram", "gitGraph", "mindmap", "timeline", "xychart-beta",
    "C4Context", "sankey-beta", "block-beta",
)

# ---------------------------------------------------------------- mermaid

_mmdc_cache = {}


def mmdc_available():
    """Check once whether npx mermaid-cli works; cache the answer."""
    if "ok" in _mmdc_cache:
        return _mmdc_cache["ok"]
    _mmdc_cache["ok"] = False
    npx = shutil.which("npx")
    if npx:
        try:
            with tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "t.mmd")
                out = os.path.join(td, "t.svg")
                with open(src, "w") as f:
                    f.write("flowchart LR\n  A-->B\n")
                r = subprocess.run(
                    [npx, "-y", "@mermaid-js/mermaid-cli", "-i", src, "-o", out],
                    capture_output=True, timeout=120, shell=True)
                _mmdc_cache["ok"] = r.returncode == 0 and os.path.exists(out)
        except Exception:
            _mmdc_cache["ok"] = False
    return _mmdc_cache["ok"]


def lint_mermaid(code):
    """Return None if ok, else an error string."""
    lines = [l.strip() for l in code.strip().splitlines() if l.strip()]
    if not lines:
        return "empty mermaid block"
    first = lines[0]
    if not any(first.startswith(t) for t in MERMAID_TYPES):
        return f"first line is not a known diagram type: {first!r}"
    pairs = {"[": "]", "(": ")", "{": "}"}
    stack = []
    in_str = False
    for ch in code:
        if ch == '"':
            in_str = not in_str
        if in_str:
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return f"unbalanced bracket near {ch!r}"
    if stack:
        return "unbalanced brackets: unclosed " + ", ".join(stack)
    return None


# ---------------------------------------------------------------- checks

def split_blocks(text):
    """Return (outside_lines, blocks) where blocks is a list of
    (lang, code, start_line)."""
    blocks = []
    outside = []
    in_block = False
    lang = ""
    indent = ""
    buf = []
    start = 0
    for i, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if m and not in_block:
            in_block = True
            indent = m.group(1)  # fences indented under a list item
            lang = m.group(2)
            buf = []
            start = i
        elif m and in_block:
            in_block = False
            blocks.append((lang, "\n".join(buf), start))
        elif in_block:
            # strip the list-item indentation so the code runs as written
            if indent and line.startswith(indent):
                line = line[len(indent):]
            buf.append(line)
        else:
            outside.append((i, line))
    return outside, blocks


def check_math(outside, errors, path):
    dd = 0
    for ln, line in outside:
        line = re.sub(r"`[^`]*`", "", line)  # ignore inline code spans
        n = line.count("$$")
        rest = line.replace("$$", "")
        if rest.count("$") % 2 == 1:
            errors.append(f"{path}:{ln}: odd number of '$' delimiters on line")
        dd += n
    if dd % 2 == 1:
        errors.append(f"{path}: odd total '$$' delimiter count")


def check_links(outside, errors, path):
    base = os.path.dirname(path)
    for ln, line in outside:
        for m in LINK_RE.finditer(line):
            target = m.group(1).strip("<>")
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            fs = target.split("#", 1)[0]
            if not fs:
                continue
            fs = unquote(fs)
            if not os.path.exists(os.path.normpath(os.path.join(base, fs))):
                errors.append(f"{path}:{ln}: broken link target {target!r}")


def run_python_block(code, cwd):
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env.setdefault("PYTHONHASHSEED", "0")
    return subprocess.run(
        [VENV_PY, "-c", code], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=TIMEOUT)


def check_blocks(blocks, errors, path):
    cwd = os.path.dirname(path) or "."
    use_mmdc = mmdc_available()
    for idx, (lang, code, start) in enumerate(blocks):
        tag = f"{path} block {idx} ({lang or 'plain'}, line {start})"
        if lang == "python":
            try:
                r = run_python_block(code, cwd)
                if r.returncode != 0:
                    errors.append(f"{tag} FAILED:\n{r.stderr.strip()}")
            except subprocess.TimeoutExpired:
                errors.append(f"{tag} timed out after {TIMEOUT}s")
        elif lang == "python-noexec":
            try:
                ast.parse(code)
            except SyntaxError as e:
                errors.append(f"{tag} syntax error: {e}")
        elif lang == "mermaid":
            if use_mmdc:
                with tempfile.TemporaryDirectory() as td:
                    src = os.path.join(td, "d.mmd")
                    out = os.path.join(td, "d.svg")
                    with open(src, "w") as f:
                        f.write(code)
                    npx = shutil.which("npx")
                    try:
                        r = subprocess.run(
                            [npx, "-y", "@mermaid-js/mermaid-cli",
                             "-i", src, "-o", out],
                            capture_output=True, text=True, timeout=120,
                            shell=True)
                        if r.returncode != 0:
                            errors.append(f"{tag} mmdc failed:\n{r.stderr.strip()}")
                    except subprocess.TimeoutExpired:
                        errors.append(f"{tag} mmdc timed out")
            else:
                msg = lint_mermaid(code)
                if msg:
                    errors.append(f"{tag} mermaid lint: {msg}")


def check_headings(text, errors, path):
    rel = os.path.relpath(path, ROOT)
    parts = rel.split(os.sep)
    if parts[0] == "Guide" and len(parts) > 2:
        required = GUIDE_HEADINGS
    elif parts[0] == "Solutions" and len(parts) > 2:
        required = SOLUTION_HEADINGS
    else:
        return
    for h in required:
        if not any(l.startswith(h) for l in text.splitlines()):
            errors.append(f"{path}: missing required heading {h!r}")


def validate_file(path):
    errors = []
    with open(path, encoding="utf-8") as f:
        text = f.read()
    outside, blocks = split_blocks(text)
    check_math(outside, errors, path)
    check_links(outside, errors, path)
    check_blocks(blocks, errors, path)
    check_headings(text, errors, path)
    return errors


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for dp, dn, fn in os.walk(p):
                if ".venv" in dp.split(os.sep):
                    continue
                for f in fn:
                    if f.endswith(".md"):
                        files.append(os.path.join(dp, f))
        elif p.endswith(".md"):
            files.append(p)
        else:
            print(f"warning: skipping {p} (not a .md file or directory)")
    return sorted(files)


def parse_args(argv):
    """Return (paths, python). Supports --python X / --python=X anywhere."""
    global VENV_PY
    paths = []
    it = iter(argv)
    for a in it:
        if a == "--python":
            VENV_PY = next(it, None) or sys.exit("--python needs a value")
        elif a.startswith("--python="):
            VENV_PY = a.split("=", 1)[1]
        else:
            paths.append(a)
    return paths


def main(argv):
    paths = parse_args(argv)
    print(f"code blocks run with: {VENV_PY}")
    paths = paths or [os.path.join(ROOT, "Guide"), os.path.join(ROOT, "Solutions")]
    files = collect(paths)
    if not files:
        print("no markdown files found")
        return 1
    total_err = 0
    rows = []
    for f in files:
        errs = validate_file(f)
        total_err += len(errs)
        rows.append((os.path.relpath(f, ROOT), len(errs)))
        for e in errs:
            print("FAIL", e)
            print("-" * 60)
    print("\n=== summary ===")
    print(f"{'file':<80} errors")
    for name, n in rows:
        print(f"{name:<80} {n}")
    print(f"\n{len(files)} file(s), {total_err} error(s)")
    return 1 if total_err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
