# IOAI 2024 · On-Site · Help BOBAI (NLP)

| | |
|---|---|
| **Official statement** | [Help_BOBAI.ipynb](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Help_BOBAI/Help_BOBAI.ipynb) (task folder with `Solution/`: [tree](https://github.com/IOAI-official/IOAI-2024/tree/main/On-Site-Round/Help_BOBAI)) |
| **Local copy** | `IOAI-2024-main/On-Site-Round/Help_BOBAI/Help_BOBAI.ipynb` · official solution + val/test sets: `Solution/Help_BOBAI_Solution.ipynb` |
| **Topic tags** | NLP, sentence embeddings, frozen model, nearest-neighbour routing, class extension, macro-F1 |
| **Guide lessons needed** | [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md), [2.1 Linear & Logistic Regression](../../../Guide/2.%20Machine%20Learning%20Generics/2.1.%20Linear%20Regression%20&%20Logistic%20Regression/2.1%20Linear%20&%20Logistic%20Regression.md), [2.6 KNN & K-Means](../../../Guide/2.%20Machine%20Learning%20Generics/2.6.%20K-Nearest%20Neighbors%2C%20Clustering%20K-Means/2.6%20KNN%20%26%20K-Means.md), [5.1.3 LayerNorm, Word Embedding & Positional Encoding](../../../Guide/5.%20Transformers/5.1.3.%20Layer%20Normalization%2C%20Word%20Embedding%2C%20Positional%20Encoding/5.1.3%20LayerNorm%2C%20Word%20Embedding%20%26%20Positional%20Encoding.md) · [6.2 Word Embedding Methods](../../../Guide/6.%20Natural%20Language%20Processing%20%26%20Graph%20Neural%20Networks/6.2.%20Word%20Embedding%20Methods/6.2%20Word%20Embedding%20Methods.md) |
| **Difficulty (1–5)** | 3 · conceptually simple once you notice "distances between encodings" is a license for k-NN |

## 1. The problem, restated

Sequel to the at-home NLP task. There, you trained a text classifier for five classes of an unknown language; the client deployed it. Overnight the client needs **seven** classes, but redeploying a retrained model is impossible. You must build a 7-way classifier *around* the frozen 5-way one.

Because the text itself may not be released, all data arrives **pre-encoded**: each sample is the 768-dimensional pooled output of mBERT — exactly the vector the deployed classifier consumes.

```text
training_set/base_classifier.pth                 torch.nn.Linear(768 -> 5), frozen
training_set/train-dev_dataset_with_labels.pt    tensor (2473, 1, 769)
        inputs  = dataset[:, :, :-1]   # (2473, 1, 768) encodings
        labels  = dataset[:, :, -1]    # (2473, 1), classes 0..6
Solution/validation_set/eval_dataset.pt          ~200 unlabeled encodings (leaderboard)
Solution/test_set/test_dataset.pt                700 unlabeled encodings (final)
Solution/test_set/test_labels.txt                id,label,Public  (revealed post-contest)
```

The starter code defines `SevenWayClassifier`: a wrapper whose `__call__` takes **one** `(1, 768)` sample and returns an int. Its naive strategy — with probability $2/7$ output a random new label (5 or 6), else ask the base classifier — scores **macro-F1 ≈ 0.535** on the train-dev set.

**Rules:**

- You may *use* the 5-way classifier but may not change its parameters, nor add **any new learned parameters** — no retraining, no new layers, no fine-tuning.
- You **are** allowed to compute *averages and distances between the data encodings*.
- Full pipeline reproducible in under 1 hour on an L4 GPU; inference on 500 samples in under 2 minutes.

**Scoring:** `f1_score(labels, predictions, average='macro')` — the unweighted mean of the per-class F1,

$$F1_c = \frac{2\,P_c R_c}{P_c + R_c}, \qquad
\text{score} = \frac{1}{7}\sum_{c=0}^{6} F1_c.$$

**Deliverables:** the notebook (must run top-to-bottom), `submission.csv` on the eval set (columns `ID,class`), and `<team>_predictions.txt` on the test set — one predicted class per line.

### Interpretations and traps

- **"Averages and distances" is the whole loophole.** k-NN, nearest-centroid classifiers, cosine-similarity thresholds — all are distance/average computations with zero learned parameters. Any gradient-trained component would be illegal.
- **Macro-F1 makes the new classes mandatory.** Classes 5 and 6 are presumably a minority of train-dev; skipping them caps you near $5/7 \approx 0.71$ even with perfect old-class accuracy, and the naive baseline (0.535) shows random guessing is much worse.
- **The base classifier knows nothing about 5/6.** Its softmax over the old classes stays confident-looking on new-class inputs — old-class probabilities are *not* a reliable "is this new?" signal on their own.
- **Per-sample Python loop inference.** `inference()` calls `clf(sample)` one sample at a time; a distance table must therefore be precomputed once in `__init__`, not rebuilt per call (2473 × 768 distance rows are cheap; re-training per call is not).
- **Labels are stored as floats** (`3.`, `2.`, `6.` …) inside the tensor — cast to `long`/`int` before sklearn metrics.
- **Eval set is only ~200 samples** ("30% of the test data" per the code comment): leaderboard noise is real — prefer methods that win by a wide local margin.
- **Keep the call signature.** The graders' harness calls `clf(input_vector)` with a `(1, 768)` tensor and writes one line per prediction. Returning a tensor or `None` breaks the txt file.

## 2. Thinking process

### Look at the data

`dataset.shape` is `(2473, 1, 769)`: 2473 encodings with the label glued on as coordinate 769. `torch.unique(labels, return_counts=True)` shows seven classes 0–6 — the old train+dev (classes 0–4) concatenated with the new labeled data (classes 5, 6). The naive baseline reaches macro-F1 0.535.

### Form hypotheses

1. *mBERT encodings of the same class should cluster.* If they do, a sample's nearest neighbours — or its distance to each class mean — reveal membership without any learning.
2. *Routing beats replacement.* The frozen `Linear(768→5)` is already good at classes 0–4; we only need to *detect* "this is new" and, if so, choose 5 vs 6.

### Quick experiments (the official reference's path)

- Split train-dev 80/20 locally (`train_test_split`, seed 42) to get honest numbers.
- Build 3-way *meta-labels*: `0` = any old class (label $<5$), `1` = class 5, `2` = class 6.
- Fit `KNeighborsClassifier(n_neighbors=3, weights='distance')` on all training encodings vs meta-labels — pure distance work, no learned parameters, explicitly allowed.
- Router rule: meta-prediction $0$ → defer to the frozen classifier; $1$ or $2$ → emit class $4 + \text{meta}$ (5 or 6).

### Dead ends

- Zeroing or perturbing the base classifier's weights — illegal (changes parameters).
- A learned "is-new" head — illegal (new learned parameters).
- Plain threshold on the base softmax max: plausible, but a trained-elsewhere classifier tends to be overconfident on unseen classes; distance-in-embedding-space is the intended, more reliable signal.
- Training k-NN only on the new-class samples cannot work for routing (the router must also recognize *old* samples) — the reference pools all 2473 encodings into the 3-way k-NN.

### The decision

Adopt the reference design: 3-way distance-weighted k-NN router + frozen 5-way base classifier underneath.

## 3. The solution (no code)

1. Load `train-dev_dataset_with_labels.pt`; split `inputs`/`labels`; squeeze the singleton axis → `(2473, 768)`.
2. Compute meta-labels $\tilde{y} = 0\cdot[\![y<5]\!] + 1\cdot[\![y=5]\!] + 2\cdot[\![y=6]\!]$.
3. Fit `KNeighborsClassifier(3, weights='distance')` on `(inputs, \tilde{y})` once, at construction.
4. `__call__(x)`: `m = knn.predict(x)`; if $m > 0$ return $m + 4$; else return `argmax softmax(base_clf(x))`.
5. Evaluate on a held-out 20% split for a local macro-F1 estimate; run on `eval_dataset.pt` → `submission.csv`; on `test_dataset.pt` → predictions txt.

```mermaid
flowchart TD
    A["input encoding x (1,768)"] --> B["k-NN router, k=3, distance-weighted"]
    B -- "meta = 1 or 2" --> C["predict class 5 or 6"]
    B -- "meta = 0" --> D["frozen Linear(768->5) + softmax argmax"]
    D --> E["class 0-4"]
    C --> F["int prediction"]
    E --> F
    F --> G["submission.csv (ID,class) / *_predictions.txt"]
```

**Expected score.** The naive baseline is 0.535. If the new-class region is cleanly separable in embedding space (typical for mBERT pooled features of a synthetic/controlled language), the router recovers most of classes 5–6 while the frozen classifier keeps classes 0–4 at their original quality — local holdout scores of roughly 0.85–0.95 are realistic; the exact reference number was not recorded in the notebook.

*Differences from the official solution:* the reference trains its router on a random 80% split and evaluates on the remaining 20% — sensible for measurement, but for the final submitted model you should refit the k-NN on **all** 2473 samples (more neighbours per unit volume). The reference also routes via meta-labels rather than predicting 5-vs-6 directly; a 7-way k-NN gated by "base classifier only when meta=0" is equivalent but slightly less clean — keep the 3-way router.

## 4. Optimizing the solution

Ordered by gain-per-minute:

1. **Tune $k$ and the distance metric on your holdout.** `n_neighbors ∈ {1,3,5,11}`, `metric ∈ {'euclidean','cosine'}` — minutes of CPU, often several F1 points. `weights='distance'` is a good default to keep.
2. **Refit the router on all 2473 encodings** after validating — free data.
3. **Sharpen the routing decision:** instead of raw k-NN vote, compare the *distance* to the nearest class-5/6 neighbour against the mean intra-class distance — a cheap threshold that catches borderline new-class samples the vote misses.
4. **Nearest-centroid cross-check:** class means $\boldsymbol{\mu}_5, \boldsymbol{\mu}_6$ (and $\boldsymbol{\mu}_{0..4}$ for old classes) — "averages" are explicitly allowed. Route by $\arg\min_c \lVert x - \boldsymbol{\mu}_c \rVert$ blended with the k-NN vote to smooth out neighbour noise.
5. **Per-class F1 diagnostics on holdout:** print the 7-way confusion — if class 6 is being absorbed by 5, weight the router's distance to fix the balance.
6. **Watch the runtime budget:** everything above is $O(n\cdot768)$ distance math — milliseconds; no GPU needed. Avoid per-sample `torch.load`/re-fitting inside `__call__`.
7. **Reproduce exactly:** set seeds, keep `clf(sample) -> int` semantics, and verify the txt has exactly 700 lines (the test set size) before submitting.

## 5. Solution code

Run from the repository root; needs the `.pt` files shipped in `On-Site-Round/Help_BOBAI/`.

```python-noexec
"""IOAI 2024 On-Site NLP — 'Help BOBAI' 7-way extension around a frozen 5-way classifier.

Run from the repository root. CPU is sufficient (768-d vectors, ~2.5k samples).
Writes ./submission.csv (eval set) and ./Team_predictions.txt (test set).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm

TASK_DIR = Path("IOAI-2024-main/On-Site-Round/Help_BOBAI")

# ------------------------------------------------------------------ data
dataset = torch.load(TASK_DIR / "training_set/train-dev_dataset_with_labels.pt",
                     weights_only=False)
inputs = dataset[:, :, :-1].float()          # (2473, 1, 768)
labels = dataset[:, :, -1].long()            # (2473, 1)  classes 0..6

X = inputs.squeeze(1).numpy()                # (2473, 768)
y = labels.squeeze(1).numpy()

# hold out 20% purely to measure the idea (mirrors the reference solution)
X_tr, X_ho, y_tr, y_ho = train_test_split(X, y, test_size=0.2, random_state=42)


def meta_labels(y_):
    """0 = old classes (0-4), 1 = class 5, 2 = class 6."""
    return np.where(y_ < 5, 0, np.where(y_ == 5, 1, 2))


# ----------------------------------------------------------- the classifier
class SevenWayClassifier:
    def __init__(self):
        base_clf = torch.nn.Linear(in_features=768, out_features=5, bias=True)
        base_clf.load_state_dict(
            torch.load(TASK_DIR / "training_set/base_classifier.pth",
                       weights_only=False))
        self.base_clf = base_clf

        # router: pure distances + averages — no learned parameters
        self.knn = KNeighborsClassifier(n_neighbors=3, weights="distance")
        self.knn.fit(X, meta_labels(y))        # fit on ALL data for the final model

    def base_classification(self, input_vector):
        with torch.no_grad():
            logits = self.base_clf(input_vector)
            preds = torch.softmax(logits, 1)
            return int(preds.argmax(dim=1).numpy()[0])

    def __call__(self, input_vector):
        which = int(self.knn.predict(input_vector.reshape(1, -1))[0])
        if which:                            # meta-class 1 or 2 -> class 5 or 6
            return which + 4
        return self.base_classification(input_vector)


def inference(clf, input_vectors):
    """Same per-sample protocol as the provided harness."""
    vecs = input_vectors.reshape(-1, input_vectors.shape[-1]).float()
    return [clf(v.unsqueeze(0)) for v in tqdm(vecs)]


# ------------------------------------------------------- local measurement
# (router fitted on the 80% split only, to keep the holdout honest)
probe = SevenWayClassifier.__new__(SevenWayClassifier)
probe.base_clf = torch.nn.Linear(768, 5)
probe.base_clf.load_state_dict(
    torch.load(TASK_DIR / "training_set/base_classifier.pth", weights_only=False))
probe.knn = KNeighborsClassifier(n_neighbors=3, weights="distance")
probe.knn.fit(X_tr, meta_labels(y_tr))

ho_preds = [probe(torch.tensor(v).unsqueeze(0).float()) for v in X_ho]
print("holdout macro-F1:", f1_score(y_ho, ho_preds, average="macro"))

# --------------------------------------------------------- final inference
clf = SevenWayClassifier()                   # router trained on all 2473 samples

eval_inputs = torch.load(TASK_DIR / "Solution/validation_set/eval_dataset.pt",
                         weights_only=False)
eval_predictions = inference(clf, eval_inputs)
pd.DataFrame({"ID": np.arange(len(eval_predictions)),
              "class": np.array(eval_predictions).flatten()}
             ).to_csv("submission.csv", index=False)

test_inputs = torch.load(TASK_DIR / "Solution/test_set/test_dataset.pt",
                         weights_only=False)
test_predictions = inference(clf, test_inputs)
with open("Team_predictions.txt", "w") as outfile:   # <- use your team email at contest
    outfile.write("\n".join(str(p) for p in test_predictions))

# self-check if you have the released labels
gold = pd.read_csv(TASK_DIR / "Solution/test_set/test_labels.txt",
                   header=None, names=["ID", "label", "split"])
print("test macro-F1 (self-check):",
      f1_score(gold["label"], test_predictions, average="macro"))
```

## 6. What to take away

- **Read constraints as capabilities.** "You may compute averages and distances" quietly licenses k-NN, class centroids and threshold rules — a whole toolbox that needs zero trained parameters.
- **Extend a frozen model by routing, not editing.** A cheap gate deciding "old problem vs new problem" lets the deployed model keep doing what it is good at.
- **Macro-F1 punishes ignored minorities.** With rare new classes, accuracy can look fine while the score sinks — always inspect per-class metrics.
- **Keep the harness contract.** One-sample-in, integer-out; write the exact `ID,class` CSV and one-class-per-line txt the organizers ask for.
- **Held-out measurement, full-data final fit.** Validate on a split, then refit on everything for submission.
