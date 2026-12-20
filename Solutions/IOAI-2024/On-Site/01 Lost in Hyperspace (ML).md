# IOAI 2024 · On-Site · Lost in a Hyperspace (ML)

| | |
|---|---|
| **Official statement** | [Lost_in_Hyperspace.ipynb](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Lost_in_Hyperspace/Lost_in_Hyperspace.ipynb) (task folder with `Solution/`: [tree](https://github.com/IOAI-official/IOAI-2024/tree/main/On-Site-Round/Lost_in_Hyperspace)) |
| **Local copy** | `IOAI-2024-main/On-Site-Round/Lost_in_Hyperspace/Lost_in_Hyperspace.ipynb` · official solution: `Solution/Lost_in_Hyperspace_Solution.ipynb` |
| **Topic tags** | tabular ML, regression, feature engineering, PCA, symmetry augmentation, constrained model class |
| **Guide lessons needed** | [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md), [2.1 Linear & Logistic Regression](../../../Guide/2.%20Machine%20Learning%20Generics/2.1.%20Linear%20Regression%20&%20Logistic%20Regression/2.1%20Linear%20&%20Logistic%20Regression.md), [0.2.2 NumPy](../../../Guide/0.%20Prerequisites/0.2.2.%20NumPy/0.2.2%20NumPy.md), [2.4 PCA & Dimensionality Reduction](../../../Guide/2.%20Machine%20Learning%20Generics/2.4.%20Principal%20Component%20Analysis%2C%20Dimensionality%20Reduction/2.4%20PCA%20%26%20Dimensionality%20Reduction.md) · [Try engineering 150 features](../../../Practice/baselines.md#hyperspace) |
| **Difficulty (1–5)** | 3 · the model is fixed and trivial; all the difficulty is in feature design under a hard cap |

## 1. The problem, restated

You are a "Principal Engineering Detective" studying *Glowing Hypercubes*. Each hypercube is stored as a plain array of numbers with shape $5 \times 5 \times 5 \times 6$ — think of it as a $5\times5\times5$ spatial grid with 6 "channels" per voxel, $750$ numbers in total. For each hypercube you must predict **three real-valued properties** ($y_1, y_2, y_3$).

The data arrives as a pickle file that unpacks into a nested dictionary:

```text
data['X']['train']      (2024, 5, 5, 5, 6)   inputs
data['y']['train']      (2024, 3)            targets
data['X']['val']        (376, 5, 5, 5, 6)    validation inputs
data['y']['val']        (376, 3)             validation targets
data['X']['live_test']  (200, 5, 5, 5, 6)    leaderboard test inputs (no labels)
# released near the end, in Solution/test_set/ml_data_onsite_final_test.pickle:
loaded['X']['final_test'] (2376, 5, 5, 5, 6)  final test inputs
```

**The rules are unusual — the model is fixed, only the features are yours:**

- The only allowed predictor is `sklearn.linear_model.LinearRegression` with default settings. Three separate regressions, one per property.
- You may feed each regression **at most 300 features** (`assert X_train.shape[-1] <= 300` inside the grading function).
- Everything — feature generation, training, inference — must finish in **under 5 minutes** on a standard CPU-only Colab instance. Data exploration and feature *search* are not timed.
- No supervised model may act as a *feature extractor* (no training a network to produce features). Unsupervised methods — PCA, autoencoders — are fine, and simple supervised models may be used for feature *selection*.
- No pretrained models, no AutoML.
- You may not train on the validation data. Different targets *may* use different feature sets.

**Scoring**, copied from the provided `test_solution` function: for property $k \in \{0,1,2\}$,

$$\text{RMSE}_k = \sqrt{\tfrac{1}{n}\sum_{i=1}^{n}\big(\hat{y}^{(i)}_k - y^{(i)}_k\big)^2}, \qquad
\text{scaled}_k = w_k \cdot \text{RMSE}_k, \qquad
\text{score} = \tfrac{1}{3}\sum_{k=0}^{2} \text{scaled}_k,$$

with `SCALING_WEIGHTS = [100/15, 100/8, 100/100]`, i.e. $w = (6.667,\ 12.5,\ 1.0)$. Lower is better.

**Deliverables:** a `predictions.csv` on the 200-row live test (`ID,y1,y2,y3` columns) and, once released, `final_predictions.csv` on the 2376-row final test in the same format. The prose also asks for `ml_feature_0/1/2.txt` files and your Colab notebook.

### Interpretations and traps

- **The weight vector tells you where the points are.** Property 1 gets weight $12.5$, roughly double property 0's $6.67$ and twelve times property 2's $1.0$. A unit of RMSE improvement on property 1 is worth about 12 units on property 2. Design features for property 1 first.
- **The weights are also a hint about scale.** $w_k = 100/s_k$ with $s = (15, 8, 100)$ suggests the authors expected raw RMSEs on the order of $s_k/100$ to be mediocre — i.e. the natural scales of the three properties are very different (property 2 swings over $\pm 40$; see the `vmin=-40, vmax=40` plotting code).
- **750 raw inputs, cap of 300 features.** You cannot just flatten the array — you are $450$ features over budget before you start. Compression (PCA, pooling, hand-crafted statistics) is mandatory, not optional.
- **"Lots of symmetries" is literal.** The notebook's tip list points you at `np.swapaxes`, `np.ravel`, `np.reshape`, and the official solution confirms it: the three spatial axes are interchangeable. Permuting them multiplies your effective training set by $3! = 6$ for free — but the same permutation must be applied consistently, and PCA must be *fitted only on training data*.
- **The validation set is for checking, not fitting.** You may evaluate candidate features on it (that is exactly what `test_solution` does); you may not fit `LinearRegression` — or PCA — on it.
- **Baseline score.** The starter's `dummy_feature_extractor` (flatten, keep the *first* 300 raw features) scores **6.8178** total on the val set (scaled RMSEs 3.097 / 14.627 / 2.730). Property 1 alone contributes $>70\%$ of that score — the first-300 raw cells barely describe it.
- **Dead end to avoid:** any approach that needs the test-time feature count to differ from training (the official notebook itself crashes once with `X has 300 features, but LinearRegression is expecting 299` — keep feature width identical on both sides).

## 2. Thinking process

### Look at the data first

`X_train.shape` gives `(2024, 5, 5, 5, 6)`: each sample flattens to 750 numbers, and `vis(X_train[0])` plots the 30 slices ($5$ depth planes $\times$ 6 channels) as $5\times5$ heatmaps with values roughly in $[-40, 40]$. The slices are smooth and structured — this is not i.i.d. noise; neighbouring cells correlate strongly. Three targets live on very different scales, consistent with the $15/8/100$ denominators in `SCALING_WEIGHTS`.

### Form hypotheses

1. *Raw cells probably encode redundant information* — 750 correlated numbers for 3 targets. A linear compressor (PCA) should keep almost everything that matters.
2. *The three $5$-axes look interchangeable.* If the physics of the hypercube does not care which spatial axis is "first", then axis permutations are label-preserving: free augmentation.
3. *"Pulse of the Machine" knowledge transfers.* The story explicitly says the hypercubes share characteristics with the at-home widgets. In the at-home task, a *band-gap* quantity — the gap between the top of one channel band and the bottom of the next — was the money feature. Worth testing the analogue here: $\min(\text{channel }3) - \max(\text{channel }2)$.

### Quick experiments (from the official reference solution)

| Variant | scaled RMSE, prop 0 | prop 1 | prop 2 | total |
|---|---|---|---|---|
| Flatten, first 300 raw features (baseline) | 3.097 | 14.627 | 2.730 | **6.818** |
| 6× symmetry replication + PCA(299) | 2.037 | 7.452 | 1.631 | **3.707** |
| same + band-gap feature (300 features) | lower still — the authors call it "something close to the best possible solution" | | | |

The augmentation-plus-PCA step alone halves the score; the single hand-crafted `bg` feature then gives, per the authors, the biggest single improvement — exactly the "home-task knowledge pays off" hint.

### Dead ends

- Keeping the *first* 300 raw cells discards half the cube blindly — the baseline shows that is bad.
- Selecting the 300 cells with the *most negative* coefficient (a scratch cell in the task notebook does `torch.argsort(weights)[:300]` without absolute value) throws away strong positive predictors; if you select by coefficient, use $|w|$.
- Fitting PCA on `X_train` *and* `X_val` together, or scaling `X_val` with its own statistics — leakage and distribution mismatch. Fit everything on train (augmented train is fine), transform val/test.

### The decision

Feature pipeline: symmetry-replicate the training set $\times 6$ → flatten to 750 → PCA down to 299 components → append the hand-crafted band-gap feature → 300 features → one plain `LinearRegression` per target.

## 3. The solution (no code)

1. **Augment:** for each training cube, emit all $3!=6$ permutations of the three spatial axes (the 6-channel axis stays fixed). Train set grows $2024 \to 12144$; stack `y_train` six times to match.
2. **Flatten** every cube to a length-750 vector.
3. **Compress:** fit `PCA(n_components=299)` on the augmented *training* matrix only; transform train/val/test identically.
4. **Hand-crafted feature:** `bg = X[..., 3].min() − X[..., 2].max()` per cube (one number). Append it to the 299 PCA scores → 300 features, exactly the cap. (To stay under the cap you could equally use PCA(300) alone; the authors remark the `bg` column is worth a PCA component.)
5. **Fit** three independent `LinearRegression()` models on the 300-D features, one per target column of the augmented `y`.
6. **Predict** `live_test` → `predictions.csv`; `final_test` → `final_predictions.csv`, both with columns `ID,y1,y2,y3`.

```mermaid
flowchart TD
    A["X_train (2024,5,5,5,6)"] --> B["symmetrize: 6 axis permutations -> (12144,5,5,5,6)"]
    B --> C["flatten -> (12144,750)"]
    C --> D["PCA(299) fit on train only"]
    B --> E["bg = ch3.min - ch2.max -> (12144,1)"]
    D --> F["concat -> (12144,300)"]
    E --> F
    F --> G["LinearRegression x3 (one per property)"]
    T["X_test (200 or 2376)"] --> H["same flatten + PCA.transform + bg -> (n,300)"]
    H --> G
    G --> I["predictions.csv / final_predictions.csv"]
```

**Expected score:** the official pipeline scores **3.707** on the val set without `bg`, better with it — roughly a 1.8× improvement over the 6.818 baseline, and well inside the 5-minute CPU budget (the eval cell ran in $\approx$0.25 s).

*How this differs from the official solution:* this is the official approach (`symmetrize_x` + `PCA(299)` + `make_bg`). One fix worth noting: the reference notebook applies `make_bg` to the **augmented** train tensor (`X_train_symm`, 12144 rows) but the same scalar appears six times per cube; computing it once per original cube and tiling is equivalent and slightly cheaper. The reference also leaves a buggy intermediate cell (299-feature train vs 300-feature val); the code below keeps feature width consistent.

## 4. Optimizing the solution

Ordered by expected gain per minute under contest conditions:

1. **Add the `bg` band-gap feature** (one line, biggest documented gain — "home-task knowledge definitely helps").
2. **Symmetry-replicate the training set** (four `swapaxes` calls; halves the score vs baseline).
3. **PCA on the flattened, augmented train set** — try 250–300 components; check on val. Costs a second, returns double-digit percent.
4. **Per-target feature sets.** The rules allow different features per property. Property 1 dominates the score (weight 12.5); give it the full 300 PCA components, and let properties 0 and 2 keep `bg` + fewer components if val prefers it.
5. **Coefficient-magnitude feature selection:** fit a first-pass `LinearRegression` on all 750 raw inputs, rank raw cells by $|w_k \cdot s_k|$ (scaled importance), keep the top cells mixed with PCA scores — legal ("simple supervised models for feature selection" are explicitly allowed).
6. **A second unsupervised view:** PCA per channel (6 × ~50 components each) captures within-channel structure the global PCA may blur.
7. **Sanity-check the output files**: assert `predictions.csv` has 200 rows and `final_predictions.csv` 2376, columns `ID,y1,y2,y3`, no NaNs — a format slip zeroes the task.
8. **Do not** train anything on `X_val`, do not exceed 300 features, and do not waste minutes tuning `LinearRegression` — there is nothing to tune; spend it all on features.

## 5. Solution code

Self-contained script. Run it from the **repository root** (paths are relative to it). Needs the data pickles that ship with the task; marked `noexec` because it loads ~15 MB of pickles and fits PCA, but it is real, runnable code.

```python-noexec
"""IOAI 2024 On-Site ML — 'Lost in a Hyperspace' reference-style solution.

Run from the repository root. Expected runtime: well under a minute on CPU.
Writes ./predictions.csv (200 rows) and ./final_predictions.csv (2376 rows).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

TASK_DIR = Path("IOAI-2024-main/On-Site-Round/Lost_in_Hyperspace")
SCALING_WEIGHTS = [100 / 15, 100 / 8, 100 / 100]

# ---------------------------------------------------------------- data
data = pd.read_pickle(TASK_DIR / "training_set/ml_data_onsite_start.pickle")
X_train = data["X"]["train"]            # (2024, 5, 5, 5, 6)
y_train = data["y"]["train"]            # (2024, 3)
X_val = data["X"]["val"]                # (376, 5, 5, 5, 6)
y_val = data["y"]["val"]                # (376, 3)
X_live = data["X"]["live_test"]         # (200, 5, 5, 5, 6)

loaded = pd.read_pickle(TASK_DIR / "Solution/test_set/ml_data_onsite_final_test.pickle")
X_final = loaded["X"]["final_test"]     # (2376, 5, 5, 5, 6)

# ------------------------------------------------------- feature pipeline
def symmetrize(X, y):
    """All 3! = 6 permutations of the three spatial axes; labels tiled to match."""
    variants = [
        X,
        X.swapaxes(1, 2),
        X.swapaxes(1, 3),
        X.swapaxes(2, 3),
        X.swapaxes(1, 3).swapaxes(1, 2),
        X.swapaxes(1, 3).swapaxes(2, 3),
    ]
    return np.concatenate(variants), np.vstack([y] * 6)


def band_gap(X):
    """min of channel 3 minus max of channel 2 — the 'band gap' from the at-home task."""
    bg = X[..., 3].reshape(X.shape[0], -1).min(axis=1) \
       - X[..., 2].reshape(X.shape[0], -1).max(axis=1)
    return bg[:, None]


def flatten(X):
    return X.reshape(X.shape[0], -1)

X_tr_sym, y_tr_sym = symmetrize(X_train, y_train)   # (12144, ...), labels x6

pca = PCA(n_components=299)
F_tr = np.concatenate([pca.fit_transform(flatten(X_tr_sym)), band_gap(X_tr_sym)], axis=1)
F_val = np.concatenate([pca.transform(flatten(X_val)), band_gap(X_val)], axis=1)
F_live = np.concatenate([pca.transform(flatten(X_live)), band_gap(X_live)], axis=1)
F_fin = np.concatenate([pca.transform(flatten(X_final)), band_gap(X_final)], axis=1)

assert F_tr.shape[1] == 300 and F_val.shape[1] == 300   # hard cap enforced by the task

# ------------------------------------------------------------- evaluation
def test_solution(F_train, y_train_, F_val_, y_val_, feature_num=0):
    """Verbatim replica of the provided eval harness."""
    assert F_train.shape[-1] <= 300, "Too many features! Should be less than 300"
    assert F_val_.shape[-1] <= 300, "Too many features! Should be less than 300"
    model = LinearRegression().fit(F_train, y_train_[:, feature_num])
    rmse = mean_squared_error(model.predict(F_val_), y_val_[:, feature_num]) ** 0.5
    scaled = rmse * SCALING_WEIGHTS[feature_num]
    print(f"Property #{feature_num}: raw RMSE={rmse:.6f}  scaled RMSE={scaled:.6f}")
    return round(scaled, 6)

total = sum(test_solution(F_tr, y_tr_sym, F_val, y_val, k) for k in range(3)) / 3
print(f"Total score = {total:.6f}")

# ------------------------------------------------------------- submission
def write_csv(F_test, path):
    out = {"ID": np.arange(F_test.shape[0])}
    for k in range(3):
        model = LinearRegression().fit(F_tr, y_tr_sym[:, k])
        out[f"y{k + 1}"] = model.predict(F_test)
    pd.DataFrame(out).to_csv(path, index=False)
    print(path, "written:", F_test.shape[0], "rows")

write_csv(F_live, "predictions.csv")
write_csv(F_fin, "final_predictions.csv")
```

## 6. What to take away

- **When the model is fixed, features are the whole game.** Read the constraint list before touching the data — here it silently dictates "compress 750 → ≤300, no learned extractor".
- **Score weights are design instructions.** Compute $w_k \cdot \text{RMSE}_k$ per target early; put your effort where the weight is largest (property 1, weight 12.5).
- **Stated symmetries = free data.** Axis-permutation augmentation six-folded the training set and cut the score by ~45% — always test whether permuting geometric axes leaves the label invariant.
- **Fit transformers only on training data.** PCA/scalers fitted on train + applied to val/test avoid leakage and shape mismatches.
- **Earlier tasks feed later ones.** The decisive `bg` feature was carried over from the at-home problem — IOAI on-site rounds deliberately reuse at-home mechanics.
