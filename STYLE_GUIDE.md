# IOAI Guide — Style Guide & Document Templates

This file defines how every document in `Guide/` (topic lessons) and `Solutions/` (IOAI problem
write-ups) must be written. The audience is a **high-school beginner** preparing for the
International Olympiad in AI (IOAI). Assume they know algebra, basic functions, and a little Python.
Assume they do **not** know calculus, linear algebra, or probability unless the lesson teaches it.

Everything must render on GitHub without extra tooling: Markdown, GitHub-flavoured LaTeX
(`$...$`, `$$...$$`), Mermaid code blocks, tables, and ASCII art only. **No image files.**

---

## 1. Non-negotiable rules

1. **Accuracy over flourish.** Every formula, claim, and number must be correct. If a statement is a
   simplification, say so ("roughly", "for now, think of it as...") and give the precise version
   later or in a footnote.
2. **Every number in a numerical walkthrough must be computed, not guessed.** Run the arithmetic in
   Python (numpy) and paste the results. Show intermediate steps, rounded to 3–4 significant
   figures, and state the rounding.
3. **Every code block marked ```` ```python ```` must run as-is** (top to bottom, in a fresh
   interpreter, CPU only, in < 60 s, no internet) using only: Python stdlib, `numpy`, `pandas`,
   `matplotlib`, `seaborn`, `scikit-learn`, `torch`, `torchvision`. Code that needs a download, a GPU, or a
   long training run must be marked ```` ```python-noexec ```` (still must be correct) — use this
   sparingly. Plotting code must not block (`plt.show()` is fine; the validator runs with the
   `Agg` backend).
4. **Define before use.** Every symbol ($w$, $\eta$, $\nabla$) and every term (epoch, logit,
   tensor) is defined in plain English the first time it appears in that document. Do not rely on
   another document having defined it, but do link to it.
5. **One idea per paragraph. Short sentences.** Prefer "the model predicts a number" to "the model
   produces a continuous-valued output". Use the technical word right after the plain one:
   "a list of numbers (a *vector*)".
6. **Show, then tell.** Concrete example → intuition → general formula → why it works. Never open a
   section with a bare definition.
7. **No emojis. No hype.** No "magic", "the secret sauce", "amazing". Occasional light humour is
   fine; excitement markers are not.
8. **Consistent notation** across the whole guide (see §4).
9. **Link generously**: to other guide lessons (relative links), to the IOAI syllabus, to the exact
   IOAI task where the concept appears (`Solutions/...`).
10. **No comments that narrate the obvious** in code. Comment *why*, not *what*.

---

## 2. Topic lesson template (`Guide/`)

File naming: one main lesson per topic folder, named `<number> <Title>.md`, e.g.
`Guide/2. Machine Learning Generics/2.4. Principal Component Analysis, Dimensionality Reduction/2.4 PCA & Dimensionality Reduction.md`.
Long topics may be split into `2.3a ...md`, `2.3b ...md`, each following the template.

Target length: 250–600 lines. Longer is fine if every section earns its place.

```markdown
# <Number> <Title>

**Chapter:** <chapter name> · **Prerequisites:** [1.1 Linear Algebra](../..), [1.2.1 Derivatives](../..)
**Where this shows up in IOAI:** one or two sentences naming actual tasks (link to Solutions/ when available).

## What you will be able to do
- 3–6 bullet points, each a concrete skill ("compute the gradient of MSE by hand for one data point").

## 1. The problem this solves
A short story or concrete scenario (2–3 paragraphs). Why does anyone need this idea?
End with the question the lesson answers.

## 2. Intuition
Plain-English explanation with an analogy. Include a Mermaid diagram or ASCII sketch.
No formulas yet, or at most one.

## 3. The idea, precisely
Definitions and formulas, each immediately followed by "In words: ...".
Rule: every formula bullet must be followed by an "In words:" line or a one-line numeric
mini-example — a beginner reads formulas three times slower than we do. Apply it inside
§3 definition blocks especially; don't pad tables that already carry an intuition column.
Every symbol defined in a small table:

| Symbol | Meaning | Example value |
|--------|---------|---------------|

## 4. Numerical walkthrough (by hand)
A tiny example (2–4 data points, 2–3 dimensions) worked step by step with actual numbers.
Show each intermediate result. Mark rounding. End with a one-line "sanity check" that confirms the
result a second way (e.g. plug back in, compare to numpy).

## 5. Visual demo
Mermaid diagram(s) and/or ASCII plots that show the mechanism (a data-flow graph, a shape
change table, a before/after grid). For plots, include a short runnable matplotlib block the
reader can execute and describe in words what they will see.

## 6. Worked example in code
A complete, runnable Python example (numpy/sklearn/torch) that does the same thing as §4 on the
same tiny data first (so the reader can match the numbers), then on a slightly bigger example.
Print statements must show the key numbers. Then a 3–6 line "Reading the output" paragraph.

## 7. Common mistakes and misconceptions
Bulleted list. Each bullet: the mistake → why it is wrong → the fix.

## 8. How this appears in IOAI tasks
2–5 bullets connecting the concept to competition practice (what to reach for, what to tune, what
the typical pitfall is under time pressure).

## 9. Summary / cheat sheet
A table or short bullet list of the formulas and facts to remember.

## 10. Exercises
3–5 exercises, mixed: one by-hand computation, one conceptual, one coding.
Answers in a collapsed block:
<details><summary>Answers</summary> ... </details>

## References
Links to 2–4 high-quality free resources (official docs, well-known lecture notes, the original
paper where relevant).
```

Sections 4, 5, 6 are the heart of each lesson and are **required**, even for "tooling" topics like
Devices or Dataloader (for those, the "numerical walkthrough" becomes a "trace the shapes/steps by
hand" walkthrough).

### Mermaid usage
- Use `flowchart LR`/`TD` for data flow and pipelines; `sequenceDiagram` for training loops;
  `xychart-beta` for simple line/bar plots; `mindmap` for topic overviews.
- Keep node labels short; put details in the prose.
- Test each diagram: no `&` inside labels unless quoted, no `#` in labels, quote labels that contain
  parentheses.

### ASCII plots
Use a fixed-width block with axes and 2–4 labelled series or a small grid. Keep under 25 lines.

---

## 3. Solution write-up template (`Solutions/`)

File naming: `Solutions/IOAI-<year>/<Round>/<NN> <Task name>.md`, e.g.
`Solutions/IOAI-2024/On-Site/01 Lost in Hyperspace (ML).md`.

```markdown
# IOAI <year> · <Round> · <Task name>

| | |
|---|---|
| **Official statement** | <link to the exact notebook / page on GitHub or ioai-official.org> |
| **Local copy** | `<relative path in this repo>` |
| **Topic tags** | e.g. tabular ML, feature engineering, gradient boosting |
| **Guide lessons needed** | links to Guide/ lessons |
| **Difficulty (1–5)** | n · one-line justification |

## 1. The problem, restated
Restate the task in your own words in plain English: what data you get (shapes, types, sizes),
what you must output (format, file), how it is scored (metric, formula, thresholds/leaderboard
rule), and constraints (time, compute, allowed libraries, allowed pretrained models, hints).
Then a subsection **"Interpretations and traps"**: ambiguities in the statement, what the
metric rewards/punishes, what the baseline achieves, and what an unsophisticated reading would
get wrong.

## 2. Thinking process
Chronological reasoning as a contestant would do it: look at the data → form hypotheses → quick
experiments → what worked and what did not → the decision. Write it as a narrative with
sub-headings. Include small tables of the exploratory numbers (class balance, feature ranges,
baseline scores). Be honest about dead ends.

## 3. The solution (no code)
Step-by-step description of the final approach that a reader could implement from the prose
alone. Include a Mermaid pipeline diagram. State expected score and why it beats the baseline.

## 4. Optimizing the solution
What to do with more time/compute: ensembling, tuning, better features/pretrained models,
validation strategy, pitfalls (leakage, overfitting the leaderboard). Ordered by
expected-gain-per-minute under contest conditions.

## 5. Solution code
Complete, self-contained code (a single script or clearly separated cells). Must match §3
exactly. Paths relative to the repo. Mark blocks that need the dataset/GPU as ```` ```python-noexec ````.
Include the exact output-file-writing code the grader expects.

## 6. What to take away
3–5 bullets: transferable lessons for similar tasks.
```

Solutions must be **your own** reasoning and code, informed by (and citing) the official reference
solution where one exists. When the official solution and yours differ, say how and why.

---

## 4. Notation (use everywhere)

| Concept | Notation |
|---|---|
| scalars | lowercase italic: $x, y, \eta, \lambda$ |
| vectors | bold lowercase: $\mathbf{x}, \mathbf{w}$; components $x_i$ |
| matrices | bold uppercase: $\mathbf{X}, \mathbf{W}$; entries $X_{ij}$ |
| dataset size / features / classes | $n$ / $d$ / $K$ |
| $i$-th example | $\mathbf{x}^{(i)}, y^{(i)}$ |
| prediction | $\hat{y}$ |
| parameters | $\boldsymbol{\theta}$ (or $\mathbf{w}, b$ when concrete) |
| loss for one example / average loss | $\ell$ / $\mathcal{L}$ |
| learning rate | $\eta$ |
| gradient | $\nabla_{\mathbf{w}} \mathcal{L}$ |
| sigmoid / softmax | $\sigma(z)$ / $\operatorname{softmax}(\mathbf{z})$ |
| transpose | $\mathbf{X}^\top$ |
| shapes in code comments | `# (batch, channels, height, width)` |

Indexing starts at 1 in math, at 0 in code; say so when it matters.

---

## 5. Validation before a document is "done"

Run `tools/validate_docs.py <path>` (see `tools/README.md`). It checks:
- every ```` ```python ```` block executes without error (Agg backend, 60 s timeout);
- `$`/`$$` delimiters are balanced;
- every relative link resolves to an existing file;
- Mermaid blocks parse (if `mmdc` is available; otherwise a syntax lint);
- required template headings are present.

A document is not finished until the validator passes and a human has read it end-to-end
imagining they are 16 and have never seen the topic.
