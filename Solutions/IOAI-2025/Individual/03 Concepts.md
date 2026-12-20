# IOAI 2025 · Individual Contest · Concepts (clue generation for an AI guesser)

| | |
|---|---|
| **Official statement** | [Individual-Contest/Concepts/Concepts.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Concepts/Concepts.ipynb) |
| **Official solution** | [Individual-Contest/Concepts/Concepts_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Concepts/Concepts_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/Individual-Contest/Concepts/` (`README.md`, `judge_api.py`, `llm_proxy_tutorial.ipynb`, `metrics.py`) |
| **Topic tags** | LLM inference, structured output, LoRA fine-tuning, distillation, retrieval-style scoring |
| **Guide lessons needed** | [5.1.1 Self-Attention](../../../Guide/5.%20Transformers/5.1.1.%20Self-Attention/5.1.1%20Self-Attention.md), [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md), [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md) |
| **Difficulty (1–5)** | 5 · You are scored through a *black-box LLM judge*, and the output format constraints are enforced mechanically. |

## 1. The problem, restated

The inverse of the at-home Chameleon game: here **you are the clue-giver**.
A secret keyword must be communicated to a separate AI guesser using only
ordered sequences of visual markers (icon IDs). The guesser — a large
language model behind an API you cannot see inside — reads your markers plus
the candidate word list and outputs 10 guesses.

**Data.**

- Marker vocabulary: integers **0–117**, each with a text description (the
  same `hint_descriptions` dataset as Chameleon).
- Validation set `ioai2025-onsite-concepts-validation`: 50 games.
- Test set `ioai2025-onsite-concepts-test`: 100 games.
- Each game: a `label` (the secret) and `options` (candidate words).

**Submission.** `out/clues_a.jsonl` (50 lines) and `out/clues_b.jsonl`
(100 lines). Each line is one JSON list of lists of integers — your clue for
that game. Hard validation rules (`metrics.py`):

- ≤ 4 sequences per clue;
- ≤ 8 markers per sequence;
- every marker an `int` in `[0, 117]`.

Any violation fails that game.

**Scoring.** The judge API returns 10 guesses; with hit $h$ and NDCG computed
at the gold's 1-based rank $r$ ($1/\log_2(r+1)$ if $r\le10$):

$$\text{score}_{i} = 0.9 \cdot \text{hits@10}_i + 0.1 \cdot \text{ndcg@10}_i,
\qquad \text{Score} = \frac{1}{n}\sum_i \text{score}_i$$

**Constraints (from `README.md` and the statement).**

- USD 10 of LLM-proxy credits and a total cap of **12,500 judge-API calls**,
  ~1,000 calls/minute; the judge is for *training/local validation only* —
  it is unreachable from the inference machines.
- Upload limit **1 GB**; inference machines can only load an allow-listed set
  of Hugging Face models.
- The judge is a black box: you see guesses, never its internals.

### Interpretations and traps

- **You are optimising a stochastic LLM's retrieval, not a distance.**
  Markers are translated into the judge's own text pipeline; the same clue
  can score differently run to run. Evaluate each candidate prompt/format
  over many games before trusting a difference.
- **First marker = core concept** (per the game's rules): order carries
  meaning, so a good clue leads with the defining marker and uses later
  sequences/markers for disambiguation.
- **Fewer, better markers beat the maximum.** Four sequences of eight is a
  *cap*, not a target; verbose clues dilute the primary signal and waste
  call budget.
- **Score is not accuracy.** Because 0.9 of the score is hits@10, a clue
  that gets the answer anywhere in the top-10 is almost as good as rank 1.
  Optimise for recall-at-10, then rank.
- **Budget bookkeeping is part of the task.** 150 games × a few candidate
  clue styles burns calls fast; cache every response.

## 2. Thinking process

**Step 1 — play the game by hand.** Take a label like "fire station", look
up the 118 marker descriptions, and ask: which 3–4 markers say "place" +
"firefighting"? This tells you the unit of communication is the *marker
description*, not the icon image.

**Step 2 — prompt an LLM to write clues.** The natural baseline: give an LLM
(proxy credits allow this) the label, the options, and the marker
descriptions; ask for a JSON list-of-lists. The solution notebook does this
with a system prompt *"You are an AI giving hints to another AI in a concept
guessing game..."* and parses the reply with a Pydantic schema.

**Step 3 — hypotheses.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Hand-written rules | map words → marker IDs by keyword | Only ~118 markers but free-text labels are unbounded | Reject — too brittle |
| LLM-written clues at inference | one call per test game | Judge API is unreachable from the inference machine | Reject for the final path |
| LLM generates *training data* | clues for labelled games become SFT pairs | Proxy calls are allowed during training | Adopt |
| Small LM + LoRA | distil the clue-writing behaviour into a 0.6 B model | Fits the 1 GB upload + allow-listed models | Adopt |

**Step 4 — the reference pipeline.** `Concepts_Solution.ipynb`:

1. Asynchronously calls the LLM proxy (`MODEL`, structured `response_format`,
   Pydantic-parsed) to produce clues for training games →
   `out/ft_data.pickle`.
2. Loads `unsloth/Qwen3-0.6B` via `FastLanguageModel`, attaches a LoRA adapter
   (`lora_alpha=32`, dropout 0), and trains with TRL `SFTTrainer` on
   prompt → clue completions.
3. Merges the adapter (`save_pretrained_merged`, `merged_16bit`), runs the
   local model to generate clues for all 150 games, writes
   `clues_a.jsonl` / `clues_b.jsonl`.

**Step 5 — decision.** Teacher (big LLM via proxy) writes clues → student
(0.6 B + LoRA) imitates → student runs on the inference machine with no API
access. The judge API is used only to *score* candidate approaches locally.

## 3. The solution (no code)

```mermaid
flowchart LR
    A["labelled games"] --> P["LLM proxy writes clues (Pydantic-validated)"]
    P --> D["ft_data.pickle: prompt -> clue pairs"]
    D --> S["Qwen3-0.6B + LoRA SFT"]
    S --> M["merged 16-bit model (<1GB)"]
    M --> G["generate clues for 50 val + 100 test games"]
    G --> V["validate format: <=4 seqs, <=8 ints 0-117"]
    V --> O["clues_a.jsonl / clues_b.jsonl"]
```

Key details that make it work:

- **Structured generation for the teacher**: the prompt returns parsed JSON,
  so malformed clues are rejected before they enter the training set.
- **LoRA, not full fine-tuning**: a 0.6 B model + tiny adapter is fast to
  train and the merged weights stay well under 1 GB.
- **The student sees the same prompt template** the teacher answered, so the
  learned behaviour transfers at inference without any API.

**Expected score.** The README does not publish a reference score for this
task; treat any claim of a specific number as unverified — what is verifiable
is the pipeline and the format checks in `metrics.py`.

## 4. Optimizing the solution

1. **Iterate on the teacher prompt first.** It's the cheapest lever: try
   "first marker = core concept" instructions, example clues (few-shot), and
   asking for multiple candidate clues then picking by local judge score.
2. **Spend judge calls on model selection, not per-game luck.** With 12,500
   calls total, evaluating a clue style over all 150 games (~1 call each
   plus retries) is affordable; per-style A/B tests are the right use.
3. **Bigger student within the allow-list** (e.g. 1–4 B) if the upload and
   inference budget permit.
4. **Dedup + sanity-filter training pairs**: drop teacher outputs that
   violate the 4×8 / 0–117 rules or repeat the same marker.
5. **Rank-aware decoding**: generate several student clues per game and keep
   the one the teacher's distribution prefers.

Pitfalls: leaving judge-API calls in the inference path (runs on a machine
with no judge access → scores 0); integer-overflow-style mistakes like
`float` markers; assuming judge outputs are deterministic.

## 5. Solution code

```python-noexec
import json, pickle

# --- validated clue format (from metrics.py rules) ---
def valid_clue(clue):
    return (isinstance(clue, list) and len(clue) <= 4
            and all(isinstance(s, list) and len(s) <= 8 for s in clue)
            and all(isinstance(m, int) and 0 <= m <= 117
                    for s in clue for m in s))

# --- generate clues with the merged student model ---
def make_clue(model, tokenizer, label, options, marker_descs):
    prompt = build_prompt(label, options, marker_descs)  # same template as teacher
    out = model.generate(**tokenizer(prompt, return_tensors="pt").to(model.device),
                         max_new_tokens=64)
    clue = parse_json_list(tokenizer.decode(out[0], skip_special_tokens=True))
    return clue if valid_clue(clue) else [[0]]           # always emit *something* legal

# --- write the two required files ---
def write_jsonl(path, clues):
    with open(path, "w") as f:
        for c in clues:
            assert valid_clue(c)
            f.write(json.dumps(c) + "\n")

# write_jsonl("out/clues_a.jsonl", clues_a)  # exactly 50 lines
# write_jsonl("out/clues_b.jsonl", clues_b)  # exactly 100 lines
```

The teacher-data generation, LoRA config, and `SFTTrainer` setup are in
`Concepts_Solution.ipynb` cells for corpus generation and training.

## 6. What to take away

- **Distillation solves "smart at training, dumb at submission".** When the
  powerful tool (the LLM API) is banned at inference, train a small model to
  imitate it on cached outputs.
- **Black-box judges call for statistical evaluation.** Never compare two
  clue styles on 5 games; use the whole validation set and expect noise.
- **Format validators are the first thing to read.** The ≤4×≤8×[0,117] rules
  are mechanical — generate with them as constraints and re-check before
  writing files.
- **Budgeted resources change strategy.** With capped API calls and upload
  size, the winning question is "what is the best use of each call", not
  "how big a model can I run".
