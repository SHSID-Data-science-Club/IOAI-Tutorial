# IOAI 2025 · GAITE Contest · Combinatorial Word Segmentation (German compound splitting)

| | |
|---|---|
| **Official statement** | [GAITE-Contest/Word_Segmentation](https://github.com/IOAI-official/IOAI-2025/tree/main/GAITE-Contest/Word_Segmentation) (`... Task Description.md`, `... Baseline.ipynb`, `... Ref Result.ipynb`) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/GAITE-Contest/Word_Segmentation/` (`train.json`, `val.json`, `test.json`, `Scoring/metrics.py`, `Scoring/valans.json`, `Scoring/testans.json`) |
| **Topic tags** | sequence labelling, character-level NLP, BiLSTM, embeddings, boundary detection, segment-level F1 |
| **Guide lessons needed** | [5.1.3 LayerNorm, Word Embedding & Positional Encoding](../../../Guide/5.%20Transformers/5.1.3.%20Layer%20Normalization%2C%20Word%20Embedding%2C%20Positional%20Encoding/5.1.3%20LayerNorm%2C%20Word%20Embedding%20%26%20Positional%20Encoding.md) (what an embedding table is), [3.4 Modules](../../../Guide/3.%20PyTorch/3.4.%20Modules/3.4%20Modules.md), [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md), [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md) (precision, recall, F1). [4.10 Recurrent Neural Networks](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.10.%20Recurring%20Neural%20Networks/4.10%20Recurrent%20Neural%20Networks.md) · [Try a dynamic programming alternative](../../../Practice/baselines.md#words). |
| **Difficulty (1–5)** | 2 · A textbook per-character tagging problem with a generous 94 k-word training set; the only real dangers are the all-or-nothing metric and the 20-minute train-and-predict budget. |

## 1. The problem, restated

German glues words together: *Fußball* = *Fuß* + *Ball*,
*Autobahnanschlussstelle* = *Autobahn* + *Anschluss* + *Stelle*. You must
write a program that, given a compound, marks where each part ends.

**Data.** Three JSON files, each a dictionary `word → list of 0/1`, one
entry per character of the word. A `1` at position $i$ (0-based) means
"the part ends with character $i$"; `0` otherwise. The last character is
always a `1` in the training labels (the word ends there).

| File | Entries | Labels |
|---|---|---|
| `train.json` | **94,306** | full 0/1 lists |
| `val.json` | **11,788** | empty lists `[]` — you fill them (leaderboard A) |
| `test.json` | **11,789** | empty lists `[]` — you fill them (leaderboard B, final) |

Example from the statement: `"Sprachbereich": [0,0,0,0,0,1,0,0,0,0,0,0,1]`
— 13 characters, ones at index 5 (end of *Sprach*) and index 12 (end of
*bereich*).

**Submission.** A notebook `submission.ipynb` that **trains and predicts
inside the 20-minute grading run** — for this task you may *not* attach
datasets or `.pth` files; the grader supplies `val.json` / `test.json`
through the `DATA_PATH` environment variable. The notebook must write
`submissionval.json` and `submissiontest.json` (same format as
`train.json`, one list per word, same length as the word) and zip them into
`submission.zip`.

**Scoring** (`Scoring/metrics.py`). For each gold word, both label lists are
converted to *segments* — half-open character ranges `(start, end)` cut at
every `1` (a trailing remainder is appended if the last label is not `1`) —
and compared as sets:

$$\text{tp}_w = |G_w \cap P_w|,\quad
\text{prec}_w = \frac{\text{tp}_w}{|P_w|},\quad
\text{rec}_w = \frac{\text{tp}_w}{|G_w|},\quad
F_1^{(w)} = \frac{2\,\text{prec}_w\,\text{rec}_w}{\text{prec}_w + \text{rec}_w},\qquad
\text{Score} = \frac{1}{N}\sum_{w} F_1^{(w)}$$

with $F_1^{(w)} = 0$ if the word is missing from your file or the predicted
list has the wrong length. In words: *a segment only counts if both its
start and its end are exactly right*, and the score is the plain average of
the per-word F1 over all $N$ gold words. `score.json` records
`public_a` (val) and `private_b` (test).

**Constraints.** 20-minute wall clock for the whole notebook (training
included), no internet, no attached files, at most 50 scored submissions,
the better leaderboard-B score of two chosen submissions counts.

**Committee reference points.** The Task Description lists the committee's
best as **0.95** and the baseline as **0** on leaderboard B. The Baseline
notebook's first cell says "The reference answer … is rated **0.90**", while
a comment inside its code cell says 0.95 — the two official documents
disagree, so read "about 0.90–0.95" as the target band.

### Interpretations and traps

- **The metric is almost all-or-nothing.** Most compounds have two parts.
  For a two-part word the gold set is $\{(0,k),(k,n)\}$; predicting the
  boundary one character off yields $\{(0,k{\pm}1),(k{\pm}1,n)\}$ — zero
  overlap, $F_1 = 0$. Predicting *no* boundary gives $\{(0,n)\}$ — also 0.
  Only three-plus-part words offer partial credit (one of two boundaries
  right: prec $= 1/2$, rec $= 1/3$, $F_1 = 0.4$).
- **Why the baseline scores exactly 0.** The baseline `MyModel` is a
  per-character MLP with **no context**: each letter is classified on its
  own, so "s" gets the same probability everywhere. With a threshold of
  0.6 it never fires; every word becomes one segment; every $F_1$ is 0. Its
  training loss flatlines at 0.368 for 7 epochs — the tell-tale sign of a
  model predicting the class prior.
- **Length must match.** Any post-processing that drops or adds a label
  (e.g. stripping whitespace, tokenising) scores 0 for that word. Predict one
  number per character, full stop.
- **Unknown characters.** `val.json` / `test.json` may contain characters
  absent from training (rare capitals, hyphens, accents). Map them to a
  dedicated index rather than to the padding index used by the baseline.
- **Training is part of the 20 minutes.** Budget roughly 10–12 minutes of
  training, a minute for prediction, and leave slack for a slow grading
  machine. Print the elapsed time after every epoch and stop on a timer,
  not on an epoch count.
- **The hint is honest.** "Embedding plus … LSTM" is the intended solution;
  the reference is a two-layer BiLSTM on one-hot characters trained for 32
  epochs. There is no hidden twist beyond the metric.

## 2. Thinking process

### Look at the data

Opening `train.json`: keys are capitalised nouns (*Unternehmensgewinn*,
*Brandruine*, *Tanningehalt*, *Warenkorb*, *Kaufhaus* …), values are 0/1
lists whose length equals the word length and whose last entry is 1. Word
lengths run from ~7 to ~30 characters; the character vocabulary is small
(upper/lower-case Latin letters, the umlauts *ä ö ü*, *ß*, and a few rare
symbols — the exact count is whatever `sorted(set("".join(words)))` returns
when you run it, on the order of 60 symbols).

| Question | How to check | Why it matters |
|---|---|---|
| fraction of positions labelled 1 | `sum(map(sum, labels)) / sum(map(len, labels))` | ≈ 2 ones per ~15 chars → about 13 % positives; a constant-0 model gets 87 % per-character accuracy and 0 score — never look at accuracy |
| parts per word | `sum(labels)` histogram | mostly 2, some 3–4 → the per-word F1 is mostly binary |
| are val words' parts seen in training? | build the set of training parts, check val words can be tiled | tells you whether a lexicon/DP fallback could help (§4) |

### Hypotheses

1. *Boundaries are decided by local letter context.* Linking letters
   ("Fugen-s": *Ausstieg**s**möglichkeit*), consonant clusters that never
   occur inside a German morpheme (*…ch|b…* in *Sprach|bereich*), and a
   following capital-like onset are all visible in a window of ±4 letters.
   A model that sees both left and right context should do well.
2. *Whole-word memory helps for rare boundaries.* A **bidirectional LSTM**
   (two recurrent networks, one reading left→right, one right→left, whose
   hidden states are concatenated per character) sees the entire word at
   every position — it is the standard tool for this.

### Experiments (planned as a contestant would)

| Attempt | Design | Expected outcome | Decision |
|---|---|---|---|
| Baseline MLP | per-character, no context | 0 (confirmed by its own loss curve) | reject |
| Window CNN | embedding + 1-D convolutions, kernel 5–7 | good, fast; misses long-range cues | keep as fallback |
| BiLSTM (reference) | one-hot → 2×128 BiLSTM → sigmoid, 32 epochs, threshold 0.6 | committee: 0.90–0.95 | adopt |
| Embedding + packed BiLSTM (ours) | learned 64-d char embeddings, packed sequences, BCE-with-logits, holdout-tuned threshold, timer-bounded epochs | same or slightly better, more robust to padding and time limits | **final** |

The one design point worth arguing about is **padding**. The reference
feeds zero-padded batches straight into `nn.LSTM`; the backward-direction
LSTM therefore starts reading at the padding, and its state when it
reaches the real last letter depends on how much padding the batch
happened to have. `pack_padded_sequence` removes that dependence for a
one-line cost.

A second point is **decoding**. The metric ignores whether the last label
is 1 (a trailing remainder segment is appended anyway), so forcing the
last position to 1 is harmless and keeps the output tidy. The threshold,
however, matters: 0.6 favours precision; on a holdout you can check
whether 0.5 or 0.4 raises the *segment* F1 (it often does, because a
missed boundary destroys two segments while a spurious one destroys one).

## 3. The solution (no code)

1. **Vocabulary.** Collect all characters in the training words; index
   them from 2 upward, reserving 0 for padding and 1 for *unknown*.
2. **Holdout.** Set aside 5 % of training words (about 4,700) to compute
   the *official* metric locally; train on the remaining 95 %.
3. **Model.** `Embedding(V+2, 64, padding_idx=0)` → 2-layer bidirectional
   `LSTM(64 → 192)` with dropout 0.2 between layers → `Linear(384, 1)`,
   producing one logit per character. An LSTM is a network that reads a
   sequence one step at a time and carries a hidden vector (a memory)
   forward; gates learn what to keep and what to forget. Bidirectional
   means two such readers, one from each end, whose outputs are joined.
4. **Loss.** Binary cross-entropy with logits on real characters only
   (padding masked out). No class weighting — the threshold handles the
   precision/recall balance later.
5. **Training.** AdamW, learning rate $2\times10^{-3}$ with cosine decay,
   batch 256, gradient clipping at 1.0, up to 20 epochs **or** until a
   wall-clock budget of ~11 minutes is used, whichever comes first. After
   each epoch compute the holdout segment-F1 at threshold 0.5 and keep the
   best weights.
6. **Threshold sweep** on the holdout over $\{0.3, 0.35, \dots, 0.7\}$
   using the exact metric; keep the best.
7. **Predict** `val.json` and `test.json` character by character, force
   the last label to 1, guarantee `len(labels) == len(word)`, write both
   JSON files and zip them.

```mermaid
flowchart LR
    W["word: Sprachbereich"] --> E["char ids -> Embedding 64"]
    E --> L["2-layer BiLSTM, 192 per direction"]
    L --> H["per-char vectors 384"]
    H --> F["Linear 384 -> 1 logit per char"]
    F --> S["sigmoid > t (t tuned on holdout)"]
    S --> O["0 0 0 0 0 1 0 0 0 0 0 0 1"]
```

**Expected score and why it beats the baseline.** The baseline has no
context and scores 0. A BiLSTM sees the whole word; the committee's own
version reached 0.90–0.95 on leaderboard B. Ours differs only in details
that remove failure modes (padding leakage, arbitrary threshold, fixed
epoch count against a hard timer), so we expect the same band, likely the
upper half. We could not run it in this environment (no GPU, no execution
of the official notebooks), so treat that as an expectation, not a
measurement.

## 4. Optimizing the solution

Ordered by expected gain per minute under contest conditions:

1. **Tune the threshold on the real metric** (already in §3). Cheapest
   possible change; often worth a few points because the metric punishes
   a missed boundary twice.
2. **Lexicon-constrained decoding.** Build the set of all parts that appear
   in training segmentations (tens of thousands of strings). At test time,
   run a dynamic-programming search (Viterbi over cut positions) that
   maximises the sum of log-probabilities of the model's boundary decisions
   *subject to* every produced part being in the lexicon (fall back to the
   unconstrained output when no tiling exists). This repairs one-off
   boundaries, which is exactly what the metric punishes hardest.
3. **A small CNN in front of the LSTM.** Two 1-D convolutions (kernel 3 and
   5) over the embeddings give each character an explicit local window
   before the recurrent layers — faster convergence in the first epochs,
   which matters under a timer.
4. **Case as a feature.** German nouns inside compounds are lower-cased;
   lower-casing the input and adding a separate "was upper" bit removes a
   near-duplicate of every letter from the vocabulary.
5. **Ensembling by seed.** If time remains after one model (~5–6 min on a
   GPU), train a second with a different seed and average the sigmoids.
6. **Checkpoint discipline.** Save `state_dict` after every epoch and load
   the best before predicting; a late-epoch spike should not decide the
   submission.

Pitfalls: do not attach `.pth` files for this task (the rules forbid it —
training must happen in the run); keep `ensure_ascii=False` when dumping
so umlauts survive as keys; never sort or deduplicate the words — the
grader looks them up by key, so order does not matter, but a dropped word
is a 0.

## 5. Solution code

The first block runs anywhere: it re-implements the official metric line
by line and checks it on four hand-verifiable cases, then traces the shapes
of the model on a random batch (no training, so it finishes in seconds).

```python
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# ---------------------------------------------------- official metric (Scoring/metrics.py)
def get_segments(word, labels):
    segments, start = [], 0
    for i, label in enumerate(labels):
        if label == 1:
            segments.append((start, i + 1))
            start = i + 1
    if start < len(word):
        segments.append((start, len(word)))
    return segments

def word_f1(word, gold, pred):
    if pred is None or len(pred) != len(gold):
        return 0.0
    g, p = set(get_segments(word, gold)), set(get_segments(word, pred))
    tp = len(g & p)
    prec = tp / len(p) if p else 0
    rec = tp / len(g) if g else 0
    return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0

def score(gold_dict, pred_dict):
    return sum(word_f1(w, g, pred_dict.get(w)) for w, g in gold_dict.items()) / len(gold_dict)

gold = {"Fußball": [0, 0, 0, 1, 0, 0, 1],
        "Autobahnanschlussstelle": [0]*7 + [1] + [0]*7 + [1] + [0]*6 + [1]}
cases = {
    "perfect":            {"Fußball": [0, 0, 0, 1, 0, 0, 1]},
    "boundary off by one": {"Fußball": [0, 0, 1, 0, 0, 0, 1]},
    "no boundary":        {"Fußball": [0, 0, 0, 0, 0, 0, 1]},
    "1 of 2 boundaries":  {"Autobahnanschlussstelle": [0]*7 + [1] + [0]*14 + [1]},
}
for name, pred in cases.items():
    w = next(iter(pred))
    print(f"{name:22s} F1 = {word_f1(w, gold[w], pred[w]):.3f}")
print("segments of Autobahnanschlussstelle:", get_segments("Autobahnanschlussstelle", gold["Autobahnanschlussstelle"]))

# ---------------------------------------------------- model shape trace
class CharSegmenter(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=192, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, bidirectional=True,
                            batch_first=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, ids, lengths):
        x = self.emb(ids)                                             # (batch, max_len, emb)
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=ids.shape[1])
        return self.out(h).squeeze(-1)                                # (batch, max_len) logits

torch.manual_seed(0)
model = CharSegmenter(vocab_size=30)
ids = torch.randint(2, 30, (4, 12))          # 4 fake words, padded to 12 chars
lengths = torch.tensor([12, 9, 7, 11])
for i, L in enumerate(lengths):
    ids[i, L:] = 0                           # padding index
logits = model(ids, lengths)
print("logits shape:", tuple(logits.shape))
print("parameters:", sum(p.numel() for p in model.parameters()))
print("padded positions ignored by the loss:", int((ids == 0).sum()))
```

Reading the output: the perfect prediction scores 1.000; the off-by-one and
"no boundary" predictions both score 0.000 even though 6 of 7 labels are
right — the segment metric is unforgiving. The three-part word with one of
two boundaries correct scores 0.400 ($2 \cdot \tfrac12 \cdot \tfrac13 / (\tfrac12 + \tfrac13)$).
The gold segments print as `[(0, 8), (8, 16), (16, 23)]` (*Autobahn*,
*anschluss*, *stelle*). The model returns one logit per padded position,
shape `(4, 12)`, and 9 padding slots ($0+3+5+1$) are excluded from the loss
by the mask.

The full training-and-prediction notebook needs `train.json` (16 MB, in the
repo) and, on the grading machine, the `DATA_PATH` folder; it is meant to
be run on a GPU, so it is marked non-executable.

```python-noexec
import json, os, time, zipfile, random
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Repo-relative path for local runs; the Bohrium image mounts the same file at /bohr/train-ajis/v2/train.json
TRAIN_JSON = "IOAI-2025-main/IOAI-2025-main/GAITE-Contest/Word_Segmentation/train.json"
if not os.path.exists(TRAIN_JSON):
    TRAIN_JSON = "/bohr/train-ajis/v2/train.json"
DATA_PATH = os.environ.get("DATA_PATH", "IOAI-2025-main/IOAI-2025-main/GAITE-Contest/Word_Segmentation") + "/"
TRAIN_BUDGET_S = 11 * 60                    # hard cap on training wall-clock (20 min total allowed)
MAX_EPOCHS, BATCH, LR = 20, 256, 2e-3

with open(TRAIN_JSON, encoding="utf-8") as f:
    data = list(json.load(f).items())        # [(word, [0/1,...]), ...]  94,306 entries

# ---------------------------------------------------- vocabulary: 0 = pad, 1 = unknown
chars = sorted(set("".join(w for w, _ in data)))
char2idx = {c: i + 2 for i, c in enumerate(chars)}
UNK = 1
VOCAB = len(chars) + 2

def encode(word):
    return [char2idx.get(c, UNK) for c in word]

# ---------------------------------------------------- 95/5 split: holdout is scored with the official metric
random.shuffle(data)
n_hold = len(data) // 20
hold, train = data[:n_hold], data[n_hold:]

class CompoundDataset(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        w, y = self.items[i]
        return torch.tensor(encode(w)), torch.tensor(y, dtype=torch.float32)

def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    X = torch.zeros(len(xs), int(lengths.max()), dtype=torch.long)
    Y = torch.zeros(len(xs), int(lengths.max()))
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = x
        Y[i, :len(y)] = y
    return X, Y, lengths

train_loader = DataLoader(CompoundDataset(train), batch_size=BATCH, shuffle=True,
                          collate_fn=collate, num_workers=2)

# ---------------------------------------------------- official metric (copied from Scoring/metrics.py)
def get_segments(word, labels):
    segments, start = [], 0
    for i, label in enumerate(labels):
        if label == 1:
            segments.append((start, i + 1))
            start = i + 1
    if start < len(word):
        segments.append((start, len(word)))
    return segments

def metric(gold_items, pred_dict):
    total = 0.0
    for w, g in gold_items:
        p = pred_dict.get(w)
        if p is None or len(p) != len(g):
            continue
        gs, ps = set(get_segments(w, g)), set(get_segments(w, p))
        tp = len(gs & ps)
        prec = tp / len(ps) if ps else 0
        rec = tp / len(gs) if gs else 0
        total += 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
    return total / len(gold_items)

# ---------------------------------------------------- model
class CharSegmenter(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=192, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, bidirectional=True,
                            batch_first=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, ids, lengths):
        x = self.emb(ids)                                             # (batch, max_len, emb)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=ids.shape[1])
        return self.out(h).squeeze(-1)                                # (batch, max_len) logits

model = CharSegmenter(VOCAB).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS * len(train_loader))
loss_fn = nn.BCEWithLogitsLoss(reduction="none")

@torch.no_grad()
def predict_probs(words, batch_size=512):
    """Return {word: np.array of boundary probabilities, one per character}."""
    model.eval()
    out = {}
    for s in range(0, len(words), batch_size):
        chunk = words[s:s + batch_size]
        xs = [torch.tensor(encode(w)) for w in chunk]
        lengths = torch.tensor([len(x) for x in xs])
        X = torch.zeros(len(xs), int(lengths.max()), dtype=torch.long)
        for i, x in enumerate(xs):
            X[i, :len(x)] = x
        probs = torch.sigmoid(model(X.to(DEVICE), lengths)).cpu().numpy()
        for i, w in enumerate(chunk):
            out[w] = probs[i, :len(w)]
    return out

def decode(prob_dict, threshold):
    preds = {}
    for w, p in prob_dict.items():
        labels = (p > threshold).astype(int)
        labels[-1] = 1                       # the word always ends at its last character
        preds[w] = labels.tolist()
    return preds

# ---------------------------------------------------- training with a wall-clock budget
hold_words = [w for w, _ in hold]
best_f1, best_state, t0 = -1.0, None, time.time()
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running = 0.0
    for X, Y, lengths in train_loader:
        X, Y = X.to(DEVICE), Y.to(DEVICE)
        mask = (torch.arange(X.shape[1])[None, :] < lengths[:, None]).to(DEVICE)
        logits = model(X, lengths)
        loss = (loss_fn(logits, Y) * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
    f1 = metric(hold, decode(predict_probs(hold_words), 0.5))
    elapsed = time.time() - t0
    print(f"epoch {epoch:2d}  loss {running / len(train_loader):.4f}  holdout F1@0.5 {f1:.4f}  {elapsed:5.0f}s")
    if f1 > best_f1:
        best_f1, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if elapsed > TRAIN_BUDGET_S:
        print("time budget reached, stopping")
        break

model.load_state_dict(best_state)

# ---------------------------------------------------- threshold sweep on the holdout with the official metric
hold_probs = predict_probs(hold_words)
thresholds = np.arange(0.30, 0.71, 0.05)
sweep = {t: metric(hold, decode(hold_probs, t)) for t in thresholds}
best_t = max(sweep, key=sweep.get)
print("threshold sweep:", {round(t, 2): round(v, 4) for t, v in sweep.items()})
print(f"chosen threshold {best_t:.2f}  holdout F1 {sweep[best_t]:.4f}")

# ---------------------------------------------------- predict val/test and write the exact submission files
def predict_and_save(input_file, output_file):
    with open(input_file, encoding="utf-8") as f:
        words = list(json.load(f).keys())
    preds = decode(predict_probs(words), best_t)
    for w in words:                          # every key present, every list the right length
        assert len(preds[w]) == len(w), w
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=4)
    print(f"Predictions saved to {output_file} ({len(preds)} words)")

predict_and_save(DATA_PATH + "val.json", "./submissionval.json")
predict_and_save(DATA_PATH + "test.json", "./submissiontest.json")
with zipfile.ZipFile("submission.zip", "w") as zipf:
    zipf.write("submissionval.json")
    zipf.write("submissiontest.json")
print("submission.zip written")
```

How this differs from the official reference (`... Ref Result.ipynb`) and
why: the reference one-hot-encodes characters (a ~60-wide sparse vector)
and feeds zero-padded batches to a 2-layer 128-unit BiLSTM for a fixed 32
epochs, then thresholds at 0.6 with no validation. We (i) use a learned
64-d embedding table — same information, denser, and the standard idiom;
(ii) pack sequences so the backward LSTM never reads padding; (iii) hold out
5 % of the training words and score them with the *official* metric each
epoch, keeping the best weights; (iv) choose the threshold on that holdout
instead of fixing 0.6; (v) stop on a wall-clock budget so the 20-minute
grading limit cannot kill a submission that would otherwise score. None of
these changes the model class the hint recommends.

## 6. What to take away

- **Read the metric's unit of credit.** Segment-level F1 is not
  character accuracy: one boundary one letter off is worth exactly nothing.
  Always re-implement the scorer and validate on *it*.
- **Context is everything in sequence labelling.** A per-token classifier
  with no neighbours (the baseline) can only learn the prior; any model
  that sees both sides — BiLSTM, CNN window, transformer — fixes it.
- **Pack padded sequences for bidirectional RNNs.** Otherwise the backward
  pass starts on padding and the prediction at the real last character
  depends on batch composition.
- **Train against the clock, not the epoch count.** When training is part
  of the graded run, an early-stopping timer plus best-checkpoint reload
  is cheap insurance.
- **Thresholds are hyper-parameters.** When the metric is asymmetric
  (a miss costs two segments, a false alarm one), the best cut is rarely
  0.5 — sweep it on a holdout.
