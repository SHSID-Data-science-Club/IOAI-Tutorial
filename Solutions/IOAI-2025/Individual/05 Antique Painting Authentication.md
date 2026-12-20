# IOAI 2025 · Individual Contest · Antique Painting Authentication (semi-supervised tabular)

| | |
|---|---|
| **Official statement** | [Individual-Contest/Antique/Antique.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Antique.ipynb) |
| **Official solution** | [Individual-Contest/Antique/Solution/Antique_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Solution/Antique_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/Individual-Contest/Antique/` (`antique_tricks.md`, `Scoring/`, `score.json`) |
| **Topic tags** | semi-supervised learning, spectral clustering, pseudo-labelling, SVM/RBF, tabular classification |
| **Guide lessons needed** | [2.2 Support Vector Machines](../../../Guide/2.%20Machine%20Learning%20Generics/2.2.%20Support%20Vector%20Machines/2.2%20Support%20Vector%20Machines.md), [2.3 Regularization, Bias-Variance, Kernels & Cross Validation](../../../Guide/2.%20Machine%20Learning%20Generics/2.3.%20Regularization%2C%20Bias-Variance%20Trade-Off%2C%20Kernel%20Methods%2C%20Cross%20Validation/2.3%20Regularization%2C%20Bias-Variance%2C%20Kernels%20%26%20Cross%20Validation.md), [2.4 PCA & Dimensionality Reduction](../../../Guide/2.%20Machine%20Learning%20Generics/2.4.%20Principal%20Component%20Analysis%2C%20Dimensionality%20Reduction/2.4%20PCA%20%26%20Dimensionality%20Reduction.md) |
| **Difficulty (1–5)** | 2 · Five features and two clusters — the insight is that the *unlabeled* rows are the signal, not noise. |

[Try a timed attempt](../../../Practice/fieldwork.md) · [Run a four-way comparison](../../../Practice/baselines.md#antique)

## 1. The problem, restated

A lab authenticates antique paintings. Labels are expensive, so only some
paintings are labelled; the rest are "unknown". The digital features are
known to have **strong structural patterns** — read: the data forms
clusters.

**Data.**

- `training_set.csv`: 500 rows. Columns `feature1`–`feature5` (floats) and
  `Authenticated`: **1 = authentic, −1 = replica, 0 = unknown**. Most rows
  are 0.
- `validation_set.csv` and `test_set.csv`: 500 rows each, features only
  (no label column). Validation → leaderboard A; test → leaderboard B.

**Submission.** `submission.zip` containing `submissionA.csv` and
`submissionB.csv`: one predicted label (`-1` or `1`) per line, **no header**,
500 lines each.

**Scoring** (`Scoring/metrics.py`): plain `sklearn` accuracy against
`label.csv`'s `validation_label` / `testing_label` columns:

$$\text{Score} = \frac{\#\{\hat y_i = y_i\}}{n}$$

Committee reference points: baseline **0.46**, best **0.98** (leaderboard B).
The shipped `score.json` reports the reference at **0.984 (A) / 0.98 (B)**.

### Interpretations and traps

- **"Unknown" is not a third class.** Output space is only {−1, 1}; a model
  that predicts 0 scores 0 on those rows.
- **The labelled subset alone is a trap.** Training a supervised classifier
  on the minority labelled rows ignores the structure; the statement's
  baseline (~0.46, essentially a coin flip on the hard region) shows what
  supervised-only gets you.
- **Cluster-then-name is the intended path.** If the five features form two
  clusters that correspond to authentic/replica, you only need labels to
  *name* the clusters — a handful of labelled points per cluster suffices.
- **Distances must be standardised.** Feature scales differ by orders of
  magnitude (e.g. `feature5` ~4.0 while `feature2` ~0.01); any
  kernel/affinity method needs standardisation or a tuned `gamma`.
- **500 vs 500 vs 500.** Validation and test have the same size as training
  — treating `submissionA` feedback as a labelling oracle is possible but
  the task is simple enough not to need it.

## 2. Thinking process

**Step 1 — diagnose before modelling.** The shipped `antique_tricks.md`
puts it bluntly: "the unlabeled samples are not 'missing data' — they are
the primary signal; labelled points are anchors used to name the clusters."
So first: plot/PCA the five features and check whether two clusters are
visible.

**Step 2 — what the labels say about clusters.** Take the labelled rows,
check whether each cluster (found without labels) is internally pure. If a
cluster contains only authentic labelled examples, name it authentic.

**Step 3 — hypotheses and failures.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Supervised SVM on labelled rows only | ignores unlabeled data | ~0.46 baseline; too few labelled anchors | Reject |
| LabelSpreading/LabelPropagation | propagate labels over k-NN graph | `antique_tricks.md` §2: lost — propagation leaks across the cluster boundary when density varies | Reject |
| Spectral clustering (2 clusters) on all 500 rows | uses global structure | clusters align with the two classes | Adopt |
| Cluster → majority-vote naming → SVM on pseudo-labels | anchors name clusters; SVM generalises to val/test | ref solution: 0.984 / 0.98 | Adopt |

**Step 4 — the reference recipe** (`Solution/Antique_Solution.ipynb`):

```text
X, y = training_set features, labels
labeled   = y != 0 ; unlabeled = y == 0
clusters  = SpectralClustering(2, affinity='rbf', gamma=10).fit_predict(X)
cluster_name[c] = majority label among labelled rows in cluster c
pseudo    = cluster_name[clusters]          # label for every row
svm       = SVC(kernel='rbf', C=1, gamma='scale').fit(X, pseudo)
predA     = svm.predict(validation_set) ; predB = svm.predict(test_set)
```

**Step 5 — why SVM on top at all?** `SpectralClustering.fit_predict` does not
generalise to new points; the RBF SVM trained on the pseudo-labels is a
deployable decision boundary that val/test can be pushed through.

## 3. The solution (no code)

1. **Standardise** (or rely on RBF `gamma` tuned appropriately) the five
   features of all 500 training rows.
2. **Cluster all rows** — labelled and unlabeled together — into 2 groups
   with spectral clustering on an RBF affinity graph (`gamma=10`).
3. **Name each cluster** by majority vote of the labelled members.
4. **Pseudo-label every row** with its cluster's name.
5. **Train an RBF SVM** ($C=1$, `gamma='scale'`) on `(X, pseudo_labels)` —
   this smooths the cluster boundary into a classifier.
6. **Predict** both evaluation sets; write one `-1`/`1` per line, no header,
   zip.

```mermaid
flowchart LR
    A["500 rows x 5 features (mostly unlabeled)"] --> C["SpectralClustering k=2"]
    L["few labelled rows"] --> N["majority vote names each cluster"]
    C --> N
    N --> P["pseudo-labels for all rows"]
    P --> S["RBF SVM fit on all rows"]
    S --> O["submissionA.csv / submissionB.csv"]
```

**Why it beats the baseline.** A supervised-only fit sees maybe a few dozen
anchors inside an overlapping feature space (0.46 ≈ guessing). The two-stage
"cluster first, name second" uses all 500 points where the structure lives,
then the SVM inherits a near-perfect boundary — hence 0.98.

## 4. Optimizing the solution

From `antique_tricks.md`, ordered by gain-per-minute:

1. **Verify cluster purity first**: compute the labelled-class fraction per
   cluster; if a cluster is ~50/50, no naming scheme will save you — change
   the affinity (`gamma` sweep) instead.
2. **Standardize `X`** before clustering (z-score per feature) and again
   before the SVM; RBF methods are distance-based.
3. **Sweep spectral `gamma`** around 1–50 on labelled-only holdout accuracy:
   treat the labelled rows as a validation signal, not training data.
4. **Try a small zoo of clusterers** — k-means, GMM, Agglomerative — and keep
   the one whose clusters best match labelled anchors (consistency vote).
5. **Two-stage refinement**: after pseudo-labelling, retrain once on
   high-confidence points only, or run one self-training round with the SVM's
   confident predictions.

Pitfalls: don't let `0` rows become a third cluster (`n_clusters=2` fixed);
don't fit spectral clustering on train+test together expecting `.predict`
(spectral has no `predict` — hence the SVM); keep the CSV headerless.

## 5. Solution code

```python
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.cluster import SpectralClustering
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# --- tiny self-contained demo on synthetic two-moon-like blobs ---
rng = np.random.default_rng(0)
X_lab   = rng.normal([-2, 0, 0, 0, 1], 0.4, (20, 5))   # authentic
X_lab2  = rng.normal([ 2, 0, 0, 0, 1], 0.4, (20, 5))   # replica
X_unl   = np.vstack([rng.normal([-2, 0, 0, 0, 1], 0.4, (60, 5)),
                     rng.normal([ 2, 0, 0, 0, 1], 0.4, (60, 5))])
X = np.vstack([X_lab, X_lab2, X_unl])
y = np.array([1]*20 + [-1]*20 + [0]*120)                # 0 = unknown

X = StandardScaler().fit_transform(X)
clusters = SpectralClustering(2, affinity="rbf", gamma=1.0,
                              random_state=42).fit_predict(X)
name = {}
for c in range(2):
    labs = y[(clusters == c) & (y != 0)]
    name[c] = Counter(labs).most_common(1)[0][0]
pseudo = np.array([name[c] for c in clusters])

svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42).fit(X, pseudo)
print("anchor accuracy:", (svm.predict(X[y != 0]) == y[y != 0]).mean())
# Real task: X from training_set.csv, then predict validation_set.csv /
# test_set.csv and write headerless submissionA.csv / submissionB.csv.
```

```python-noexec
# Submission packaging (from the reference notebook):
# pd.DataFrame(predA).to_csv("submissionA.csv", index=False, header=False)
# pd.DataFrame(predB).to_csv("submissionB.csv", index=False, header=False)
# zipfile.ZipFile("submission.zip", "w"): write both CSVs
```

## 6. What to take away

- **Unlabeled data is signal when classes form clusters.** "Cluster first,
  name second" turns a hard semi-supervised problem into two easy ones.
- **Distance-based methods demand standardisation.** One feature at scale
  ~4 and another at ~0.01 means `gamma` and neighbours are dominated by the
  wrong axis.
- **Propagation methods fail at boundaries.** LabelSpreading leaks across
  the dense bridge between clusters; global clustering cuts it cleanly.
- **Clustering needs a classifier for deployment.** `fit_predict` has no
  `predict`; fit an SVM on pseudo-labels to score unseen sets.
