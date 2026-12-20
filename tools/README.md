# tools

## Practice bank

Edit `Practice/problems.csv` as described in [the source notes](../Practice/sources.md).
`python tools/problem_bank.py` regenerates the marked section of the root README only.
`python tools/problem_bank.py --check` validates rows and fails if the tables need regeneration.
`practice_site.py` uses the same ordering for the website and its local progress IDs.
`python tools/build_site.py` regenerates the site after changes to the CSV or lessons.

## validate_docs.py

Validates markdown documents against `STYLE_GUIDE.md` section 5.

```
python tools/validate_docs.py <path> [<path> ...]
```

Each `<path>` may be a single `.md` file or a directory (searched recursively).
With no arguments it validates `Guide/` and `Solutions/`. Exit code is non-zero
if any check fails; a summary table is printed at the end.

Checks, per document:

1. **Code execution.** Every ```` ```python ```` fenced block is written to a
   fresh subprocess and executed top-to-bottom using the project virtualenv
   (`.venv`), with `MPLBACKEND=Agg`, the document's own folder as the working
   directory, and a 60-second timeout. A failure reports the file, the block
   index, and the stderr traceback. ```` ```python-noexec ```` blocks are only
   syntax-checked with `ast.parse` — use them sparingly for code that needs a
   dataset, GPU, or internet.
2. **Math delimiters.** `$$` must appear an even number of times overall and
   inline `$` an even number of times on every non-code line.
3. **Links.** Every relative markdown link target `(path)` must resolve to an
   existing file. `http(s)://` URLs and `#anchor` fragments are ignored.
4. **Mermaid.** If `npx` and `@mermaid-js/mermaid-cli` are reachable the
   diagram is rendered headlessly; otherwise a lightweight lint checks that the
   first line is a known diagram type and brackets/quotes are balanced.
5. **Template headings.** Files under `Guide/<chapter>/<topic>/` must contain
   the section-2 template headings (`## What you will be able to do`, `## 1.` …
   `## 10. Exercises`, `## References`); files under `Solutions/<year>/<round>/`
   must contain the section-3 headings. Top-level READMEs are exempt.

### Requirements

- Python 3.10+ on PATH to run the validator itself (it uses only the stdlib).
- A project venv at `.venv` with `numpy`, `pandas`, `matplotlib`, `seaborn`,
  `scikit-learn`, `torch`, `torchvision` installed — code blocks run inside it.
  Create it with:

  ```
  uv venv --python 3.12 .venv
  uv pip install --python .venv/Scripts/python.exe numpy pandas matplotlib seaborn scikit-learn
  uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```

- Optional: `npx` (Node.js) for full Mermaid rendering checks. Without it the
  validator falls back to a syntax lint automatically.

### Choosing the interpreter for code blocks

```
python tools/validate_docs.py --python /path/to/python <path> ...
VALIDATE_DOCS_PYTHON=/path/to/python python tools/validate_docs.py <path> ...
```

Precedence: `--python`, then `VALIDATE_DOCS_PYTHON`, then `.venv/Scripts/python.exe` /
`.venv/bin/python` if present, else the interpreter running the validator (what CI does).

## build_site.py

Generates `site_src/` (the MkDocs `docs_dir`, git-ignored) from `Guide/` and `Solutions/`
and rewrites the `nav:` block of `mkdocs.yml`. See the module docstring and the
"Website" section of the root README.

```
python tools/build_site.py
mkdocs build --strict
```
