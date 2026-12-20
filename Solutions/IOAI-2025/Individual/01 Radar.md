# IOAI 2025 · Individual Contest · Radar (semantic segmentation)

| | |
|---|---|
| **Official statement** | [Individual-Contest/Radar/Radar.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Radar/Radar.ipynb) |
| **Official solution** | [Individual-Contest/Radar/Solution/Radar_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Radar/Solution/Radar_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/Individual-Contest/Radar/` (includes `radar_tricks.md`, `score.json`) |
| **Topic tags** | semantic segmentation, multi-branch CNN, focal loss, class imbalance, metric-aware decoding |
| **Guide lessons needed** | [4.1 Forward Propagation & Activation Functions](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.1.%20Forward%20Propagation%2C%20Activation%20Functions%2C%20Linear%20Layer/4.1%20Forward%20Propagation%20%26%20Activation%20Functions.md), [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md), [2.3 Regularization, Bias-Variance, Kernels & Cross Validation](../../../Guide/2.%20Machine%20Learning%20Generics/2.3.%20Regularization%2C%20Bias-Variance%20Trade-Off%2C%20Kernel%20Methods%2C%20Cross%20Validation/2.3%20Regularization%2C%20Bias-Variance%2C%20Kernels%20%26%20Cross%20Validation.md) |
| **Difficulty (1–5)** | 4 · Five classes, six heterogeneous input maps that do not share axes, and a 50× class-weighted metric. |

## 1. The problem, restated

The on-site sibling of the at-home Radar task. Same data format — each
`.mat.pt` file holds a $7 \times 50 \times 181$ tensor — but now the label
map (index 6) has **five classes**:

| Label | Meaning |
|---|---|
| −1 | Background |
| 0 | Suitcase |
| 1 | Chair |
| 2 | Human |
| 3 | Wall |

The six input heatmaps (indices 0–5) are the same static/dynamic
range–azimuth / range–elevation / range–velocity maps as the at-home task.
Only the range axis is shared with the label map; the second axis of maps
2–5 is elevation or velocity, not azimuth.

**Data sizes.** 1800 training samples, 500 validation (leaderboard A), 500
test (leaderboard B). The validation/test `.mat.pt` files contain only the
six heatmaps.

**Submission.** `submission.zip` with `submission_val.csv` and
`submission_test.csv`. Each CSV has a `filename` column and columns
`pixel_0 … pixel_9049` — the flattened $50 \times 181$ label map, values in
$\{-1, 0, 1, 2, 3\}$.

**Scoring** (`Solution/Scoring/metrics.py`): with $\text{bonus} = 50$,

$$\text{Score} = \frac{\#\{\hat y_i = y_i = -1\} + 50 \cdot \#\{\hat y_i = y_i \neq -1\}}{\#\{y_i = -1\} + 50 \cdot \#\{y_i \neq -1\}}$$

computed per split and written to `score.json` as `public_a`/`private_b`.
A score $>1$ or NaN is reset to 0. The Scientific Committee's baseline scored
**0.67** and their best **0.90** on leaderboard B; the shipped reference
`score.json` reports **0.9476 (A) / 0.9489 (B)**.

### Interpretations and traps

- **The 50× weight changes the optimum.** Under plain accuracy, predicting
  −1 everywhere scores well; here a non-background pixel is worth 50
  background ones. The Bayes-optimal decode is *not* argmax over softmax —
  it is $\arg\max_c\, p_c \cdot w_c$ with $w = (1, 50, 50, 50, 50)$, i.e.
  pick a target class whenever its combined probability exceeds 1/50th of
  the background's. `radar_tricks.md` (shipped in the repo) spells this out
  as its top technique.
- **Label shift.** Training code maps labels $-1..3 \to 0..4$ for
  cross-entropy; you must subtract 1 before writing CSVs.
- **Misaligned input axes.** Treating all six maps as one 6-channel image
  pretends column $j$ means the same thing in every channel. It doesn't —
  the elevation/velocity maps share only the range axis. The reference
  architecture (DIMSSNet) encodes each map separately and *collapses* the
  misaligned axis before fusion.
- **CSV volume.** $500 \times 9051$ cells per file — write with pandas, but
  remember the zipped CSVs are large; nothing else may be in the zip.
- **Baseline level.** The statement baseline (3-layer CNN, weighted CE
  $[1,50,50,50,50]$, cosine LR, 40 epochs) was interrupted in the shipped
  notebook and is only a starting point at ~0.67.

## 2. Thinking process

**Step 1 — read the scorer first.** `metrics.py` is unambiguous: background
correct = 1 point, any non-background class correct = 50. So per-pixel
*weighted* accuracy. Immediate consequence: train with a weighted loss and
decode with a weighted argmax.

**Step 2 — inspect the data.** $50 \times 181$ label maps are mostly −1 with
small class blobs; the six channels have very different intensity scales, so
per-channel normalisation helps.

**Step 3 — hypotheses and the tricks file.** The repo ships
`radar_tricks.md`, a catalogue that ranks techniques by leverage:
Bayes-optimal decoding and a bonus sweep first, azimuth-flip augmentation and
TTA second, then a U-Net, then multi-branch encoders with axis collapse.
Reading it before training saves a day.

**Step 4 — experiments (what the sources show).**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Baseline CNN + unweighted CE | statement code | Under-weights the rare classes vs the metric | Reject |
| Weighted CE $[1,50,\dots]$ | match metric ratio | Cheap, correct direction | Adopt |
| One shared CNN over 6 channels | baseline | Mixes misaligned axes | Reject in favour of branches |
| DIMSSNet multi-branch | per-map encoder–decoder + axis-collapse fusion | Reference solution, score.json: 0.9476/0.9489 | Adopt |
| Focal loss on sigmoid | CenterNet-style `_neg_loss` | Used by the reference for imbalance | Adopt |
| Post-processing (border mask, component filter, dilation) | physics of indoor radar | Used by the at-home reference; cheap | Optional extra |

**Step 5 — decision.** Reproduce DIMSSNet: six parallel encoder→decoder
stacks (one per heatmap), collapse the elevation/velocity feature maps along
their second axis and broadcast to azimuth, fuse, decode to 5-class scores,
train with per-class focal loss, and write out the flattened CSVs.

## 3. The solution (no code)

1. **Per-branch encode–decode.** Each heatmap is a single-channel
   $50\times181$ "image". Each of six identical-in-shape branches =
   `BaseEncoder` (six $3\times3$ convs $1\to64\to64\to128\to128\to256\to256$
   with stride-2 downsampling ×3 and BatchNorm) followed by `BaseDecoder`
   (three transposed convs $256\to128\to64\to32$) producing a 32-channel
   feature map.
2. **Axis-collapse fusion (`Fuse_fea`).** For the four *non-azimuth* maps
   (elevation/velocity), sum the feature map over the last axis to get a
   $32\times50\times1$ signal and broadcast it across 181 azimuth columns —
   the model says "there is evidence at range $r$" without pretending to know
   the azimuth. All six feature maps are bilinearly resized to a common grid,
   concatenated to $192$ channels, and passed through convs
   $192\to96\to48\to24\to5$ ending in a sigmoid.
3. **Loss.** A CenterNet-style focal loss (`_neg_loss`): with sigmoid output
   $p$ and one-hot target $g$,
   $\ell = -\left[\log p\,(1-p)^2\, g + \log(1-p)\,p^2\,(1-g)\right]$
   normalised by the number of positive pixels — down-weighting easy
   background pixels.
4. **Training.** Adam lr $10^{-3}$, batch 4, 20 epochs over an 80/20 split;
   outputs are bilinearly resized back to $50\times181$ before the loss.
5. **Inference.** argmax over the 5 channels, subtract 1, flatten, write
   `submission_val.csv`/`submission_test.csv`, zip.

```mermaid
flowchart TD
    X["6 x 50 x 181 input"] --> B0["branch: range-azimuth static"]
    X --> B1["branch: range-azimuth dynamic"]
    X --> B2["branch: range-elevation static"]
    X --> B3["branch: range-elevation dynamic"]
    X --> B4["branch: range-velocity static"]
    X --> B5["branch: range-velocity dynamic"]
    B0 & B1 --> C["resize to common grid"]
    B2 & B3 & B4 & B5 --> S["sum over axis -> broadcast to azimuth"] --> C
    C --> F["concat 192ch -> convs -> 5 sigmoid maps"]
    F --> G["argmax - 1 -> CSV"]
```

**Known quirks in the reference** (worth knowing, not copying blindly):
the velocity branches reuse the elevation encoders (`self.encode_sre` is
applied to `x_srd`/`x_drd`), and the fuse head upsamples features to the
$256\times181$ *raw* radar grid before the training loop resizes outputs
back to $50\times181$. It still scored 0.948 — the architecture's
axis-collapse idea is what matters.

## 4. Optimizing the solution

From `radar_tricks.md`, ordered by score-per-effort:

1. **Bayes-optimal decoding + bonus sweep** — multiply softmax by
   $(1, b, b, b, b)$ before argmax and sweep $b \in \{20,...,100\}$ on the
   validation split.
2. **Azimuth flip augmentation + TTA** — mirror symmetry is physically
   valid; never flip the range axis.
3. **U-Net with BatchNorm** replacing the plain branches.
4. **Proper cosine schedule, best-checkpoint saving, gradient clipping,
   mixed precision.**
5. **Ensemble 3–5 seeds** and average softmax before the weighted argmax.
6. **Pseudo-labeling** on the 1000 unlabeled val/test images, then retrain.

Pitfalls: writing $0..4$ instead of $-1..3$ into the CSV; vertical flips or
rotations (not physically valid); tuning on the test split.

## 5. Solution code

```python-noexec
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np, pandas as pd, os

# ---- per-heatmap encoder/decoder (from Radar_Solution.ipynb) ----
class BaseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        seq = [(1, 64, 1), (64, 64, 2), (64, 128, 1),
               (128, 128, 2), (128, 256, 1), (256, 256, 2)]
        self.convs = nn.ModuleList(
            nn.Conv2d(i, o, 3, s, 1) for i, o, s in seq)
        self.bns = nn.ModuleList(nn.BatchNorm2d(o) for _, o, _ in seq)
        self.act = nn.ReLU()
    def forward(self, x):
        for c, b in zip(self.convs, self.bns):
            x = self.act(b(c(x)))
        return x

class BaseDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = nn.ModuleList([
            nn.ConvTranspose2d(256, 128, 3, 2, 1),
            nn.ConvTranspose2d(128, 64, 3, 2, 1),
            nn.ConvTranspose2d(64, 32, 3, 2, 1)])
        self.act = nn.PReLU()
    def forward(self, x):
        for t in self.t:
            x = self.act(t(x))
        return x                       # (B, 32, ~H, ~W)

# ---- inference: 5-class argmax, shift back to -1..3, flatten to CSV ----
def predict_csv(model, paths, out_csv):
    rows = []
    model.eval()
    with torch.no_grad():
        for p in paths:
            data = torch.load(p, weights_only=True).float()
            x = [data[i].unsqueeze(0).unsqueeze(0) for i in range(6)]
            out = model(*[t.cuda() for t in x])
            out = F.interpolate(out, size=(50, 181), mode="bilinear")
            pred = out.argmax(1).squeeze(0).cpu().numpy() - 1
            row = {"filename": os.path.basename(p)}
            row.update({f"pixel_{i}": int(v)
                        for i, v in enumerate(pred.flatten())})
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
# then zip submission_val.csv + submission_test.csv -> submission.zip
```

## 6. What to take away

- **Decode for the metric you are scored on.** A 50× asymmetric reward means
  the argmax of $p_c$ is not the argmax of expected score.
- **Respect geometry in multi-modal inputs.** When channels don't share axes,
  use separate encoders and collapse the misaligned dimension — a general
  pattern for sensor fusion.
- **A shipped "tricks" file is a curriculum.** `radar_tricks.md` orders two
  dozen techniques by leverage; in a contest, go down that list in order.
- **Label-shift bookkeeping** ($-1..3 \leftrightarrow 0..4$) is a classic
  silent-score-killer — assert the CSV's value range before zipping.
