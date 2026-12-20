# IOAI 2025 · At-Home Round · Radar (human presence segmentation)

| | |
|---|---|
| **Official statement** | [At-Home-Round/Radar/Radar.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Radar/Radar.ipynb) |
| **Official solution** | [At-Home-Round/Radar/Radar_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Radar/Radar_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/At-Home-Round/Radar/` |
| **Topic tags** | semantic segmentation, radar signal processing, class imbalance, weighted loss, post-processing |
| **Guide lessons needed** | [4.1 Forward Propagation & Activation Functions](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.1.%20Forward%20Propagation%2C%20Activation%20Functions%2C%20Linear%20Layer/4.1%20Forward%20Propagation%20%26%20Activation%20Functions.md), [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md), [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md) |
| **Difficulty (1–5)** | 3 · A friendly first segmentation task, but the huge class imbalance and the model-in-zip submission format are easy to get wrong. |

## 1. The problem, restated

A millimetre-wave radar watches an indoor scene. For every recorded "frame" the
radar produces six heatmaps, each a $50 \times 181$ grid of received signal
strength, normalised to $[0, 1]$:

| Index | Heatmap | Axes |
|---|---|---|
| 0 | Static range–azimuth | range $\times$ azimuth |
| 1 | Dynamic range–azimuth | range $\times$ azimuth |
| 2 | Static range–elevation | range $\times$ elevation |
| 3 | Dynamic range–elevation | range $\times$ elevation |
| 4 | Static range–velocity | range $\times$ velocity |
| 5 | Dynamic range–velocity | range $\times$ velocity |

*Static* maps emphasise stationary reflectors, *dynamic* maps emphasise motion.
The 181 columns cover $-90^\circ$ to $+90^\circ$ (velocity bins are remapped to
the same range for convenience). Each sample is one `.mat.pt` file containing a
tensor of shape $7 \times 50 \times 181$: the six heatmaps plus, at index 6, a
label map in range–azimuth coordinates where **0 = no human** and
**1 = human present**.

Your model must map the six input heatmaps (shape $6 \times 50 \times 181$) to a
binary label map of shape $50 \times 181$.

**Submission format.** This task does *not* take a CSV of predictions. The grader
unzips `submission.zip` and expects two files:

- `submission_model.py` — a Python file defining `class MyModel(nn.Module)`;
- `submission_dic.pth` — the model's `state_dict`.

The metric script (`metric_v8/metrics.py`) instantiates `MyModel`, loads the
weights, and runs the model itself over `validation_set/` (leaderboard A) and
`testing_set/` (leaderboard B), taking `argmax` over the output channel axis.

**Scoring.** Per-pixel weighted accuracy:

$$\text{Score} = \frac{(\text{correct background pixels}) \times 1 + (\text{correct target pixels}) \times \text{bonus}}{(\text{background pixels}) \times 1 + (\text{target pixels}) \times \text{bonus}}$$

The statement's example uses $\text{bonus} = 1500$, while the shipped
`metric_v8/metrics.py` uses `bonus = 5000`. Either way the message is the same:
a human pixel is worth *thousands* of background pixels, so missing a person is
catastrophic while a false alarm is nearly free.

**Constraints and hints.** No compute limits are stated for the at-home round;
data is downloaded with `gdown`. The statement does not fix a model family —
the baseline is a tiny 3-layer CNN.

### Interpretations and traps

- **The two heatmap families do not share axes.** Only channels 0 and 1 live in
  the range–azimuth coordinates of the label map. Channels 2–5 share the *range*
  axis but their second axis is elevation or velocity, not azimuth. A plain CNN
  treats them as if they were aligned anyway — and still works, because the
  convolution can learn "something is at range $r$" features — but a better
  design (used by the on-site sibling task) gives each map its own encoder.
- **Bonus 1500 vs 5000.** The notebook's worked example divides by 1500; the
  actual grader uses 5000. The ranking of models is unaffected, but the
  optimal decision threshold shifts further toward "predict human whenever
  unsure". Do not tune your operating point to the statement's example number.
- **`argmax` happens inside the grader.** Your model must output a 2-class
  logit map (shape $2 \times 50 \times 181$); post-processing must live inside
  `forward` or `submission_model.py`, because you never touch raw predictions.
- **Labels are 0/1 here, not −1..3.** The at-home task is binary (human vs
  not-human); the on-site version reuses this dataset format with 5 classes.
- **Baseline level.** The provided baseline (three $3\times3$ conv layers,
  $6 \to 16 \to 32 \to 2$, plain cross-entropy, Adam lr $10^{-3}$, 40 epochs)
  already reaches low loss, but plain CE under-trains the rare class relative
  to the metric.

## 2. Thinking process

**Step 1 — look at a label map.** Plotting `data[6]` shows the human occupies a
small blob — typically a few hundred of the $50 \times 181 = 9050$ pixels. With
roughly 2–5% positive pixels, "predict all background" scores
$|\text{bg}| / (|\text{bg}| + 5000|\text{target}|)$, which is already most of the
mass gone — with 3% targets the ceiling is about $0.6$. So the task is really
"faint blob detection", not balanced segmentation.

**Step 2 — sanity-check the baseline.** The baseline flattens everything and
uses unweighted cross-entropy. Cross-entropy minimises *per-pixel* log loss —
but the metric weights a target pixel 5000× more than background. Hypothesis:
the model is biased toward background, so threshold-shifting or a weighted loss
should help immediately.

**Step 3 — first experiments.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Plain CNN baseline | 3 conv layers, unweighted CE | Loss $\approx 0.004$ after a few epochs but metric rewards recall on class 1 | Keep architecture idea, change the loss |
| Weighted CE | `weight=[1, 4000]` | Directly mimics the metric ratio | Adopt |
| U-Net encoder–decoder | Downsample, then upsample with skip connections | Standard choice for small dense-prediction datasets | Adopt |
| Morphological clean-up | Humans are blobs, not salt-and-pepper noise | Predicted speckles cost little individually but dilation adds nearly-free target pixels | Adopt inside `forward` |

**Step 4 — the label-0 trap.** Note the metric script checks `labels == 0` as
background (this dataset is already 0/1, no $+1$ shift needed — unlike the
Individual version where labels run $-1$ to $3$).

**Step 5 — decision.** A small U-Net with weighted cross-entropy, then two
geometry-aware post-processing rules baked into `forward(x, mode='test')`:
erase the image border (the scene edges are never human in this dataset) and
remove implausibly narrow components, then dilate each detected blob a few
pixels horizontally to catch boundary pixels.

## 3. The solution (no code)

The reference solution (`Radar_Solution.ipynb`) does the following.

1. **Pad, then encode–decode.** The input is zero-padded
   ($\text{padding}=(5,6,3,3)$ in `F.pad` order: 3 left, 3 right, 5 top, 6
   bottom) so that max-pooling works on round sizes. A small U-Net follows:
   two conv blocks ($6 \to 16 \to 32$) with $2\times$ pooling, a bottleneck
   block ($32 \to 64$), then bilinear upsampling with skip connections and two
   decoder blocks, ending in a $1\times1$ conv producing 2 logits. The output
   is cropped back to $50 \times 181$. Each conv block is
   Conv $3\times3$ → BatchNorm → LeakyReLU → Dropout(0.5) → Conv $3\times3$ →
   BatchNorm → LeakyReLU.
2. **Metric-matched loss.** `CrossEntropyLoss(weight=[1, 4000])` — one
   misclassified human pixel hurts as much as 4000 background pixels, matching
   the spirit of the 5000× scoring bonus.
3. **Train briefly.** Adam (lr $10^{-3}$, weight decay $2\times10^{-4}$), 40
   epochs, batch size 4, an 80/20 split of `training_set`.
4. **Post-process at inference** (inside `forward` when `mode='test'`):
   - zero out the first/last 5 range rows and first/last 15 azimuth columns
     (humans never appear at the physical edge of the sensor's view);
   - find connected components of the predicted human mask and delete any
     component whose bounding box is narrower than half the widest one;
   - dilate each surviving blob with a $3\times5$ kernel that extends two
     pixels left/right and one row vertically.

```mermaid
flowchart TD
    A["Input 6 x 50 x 181"] --> B["Zero-pad"]
    B --> C["Encoder: conv blocks + maxpool"]
    C --> D["Bottleneck conv block"]
    D --> E["Decoder: upsample + skip concat"]
    E --> F["1x1 conv to 2 logits, crop to 50 x 181"]
    F --> G["argmax"]
    G --> H["Border erase + component filter + dilation"]
    H --> I["Final 0/1 map"]
```

**Why it beats the baseline.** The baseline is a single-scale CNN trained with
an unweighted loss — it optimises the wrong objective and keeps speckle noise.
The reference fixes the loss-to-metric mismatch and uses domain knowledge
(blob-like targets, empty borders) that no amount of extra epochs would teach.

## 4. Optimizing the solution

Ordered by expected gain per minute under contest conditions:

1. **Tune the decision threshold, not just argmax.** Since the grader argmaxes
   channel logits, you can bias the output channel by a constant inside
   `forward` (`x_out[:,1] += b`) — sweeping $b$ on a held-out split is a 20-line
   experiment that directly optimises the weighted metric.
2. **Azimuth-flip augmentation + TTA.** Horizontal flips are physically valid
   (mirror symmetry). Average logits over the original and flipped input.
3. **Remove the border-erasing magic constants.** Rows/cols 5/15 were presumably
   chosen by eyeballing the training labels; recompute them from the data and
   guard against a test-time scene where a human legitimately stands at the
   edge.
4. **Larger U-Net / more epochs with cosine LR and best-checkpoint selection.**
   The reference trains a fixed 40 epochs and saves the *last* weights —
   checkpointing on held-out weighted-score is strictly better.
5. **Dice + CE loss** as a second term to directly optimise region overlap.

Pitfalls: do not report accuracy from your own split with the wrong bonus; do
not ship `mode='test'` logic that depends on filenames or dataset order — the
grader feeds batches through your model.

## 5. Solution code

The full model is long; the class below is a compact equivalent of the
reference design. The complete reference lives at
`IOAI-2025-main/IOAI-2025-main/At-Home-Round/Radar/Radar_Solution.ipynb`.

```python-noexec
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(cin, cout, p=0.5):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.01, inplace=True), nn.Dropout(p),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.01, inplace=True),
    )

class MyModel(nn.Module):          # required name for the grader
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(6, 16); self.enc2 = conv_block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.mid  = conv_block(32, 64)
        self.up   = lambda: nn.Upsample(scale_factor=2, mode='bilinear',
                                        align_corners=True)
        self.up1, self.up2 = self.up(), self.up()
        self.dec1 = conv_block(96, 32); self.dec2 = conv_block(48, 16)
        self.out  = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        x = F.pad(x, (3, 3, 5, 6))            # round sizes for pooling
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        m  = self.mid(self.pool(e2))
        d1 = self.dec1(torch.cat([self.up1(m), e2], 1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], 1))
        return self.out(d2)[:, :, :50, :181]  # grader argmaxes channel 1

# Training sketch (needs the dataset; run inside the notebook instead):
#   criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 4000.], device=dev))
#   optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=2e-4)
#   ... 40 epochs of the standard loop from Radar.ipynb ...
#   torch.save(model.state_dict(), "submission_dic.pth")
#
# Submission:
#   write this file as submission_model.py, then zip:
#   zipfile.ZipFile("submission.zip", "w") containing
#   ["submission_model.py", "submission_dic.pth"]
```

Note that the shipped `MyModel` in the reference notebook hard-codes the
post-processing inside `forward(x, mode='test')`; if you omit it, match the
metric's `argmax(outputs, dim=1)` convention exactly.

## 6. What to take away

- **Read the metric file, not just the statement.** Here the shipped grader
  used `bonus=5000` while the statement's example used 1500 — the strategy
  ("over-predict the expensive class") follows from the code.
- **When the grader runs your model, post-processing must be part of the
  model.** Anything you can express in `forward` (border masks, dilation,
  logit shifts) is fair game.
- **Class imbalance is a decision problem, not just a training problem.** A
  weighted loss and a biased argmax both change the decision boundary; sweep
  the cheap one at inference time first.
- **Shape housekeeping matters.** Pad before pooling, crop back to exactly
  $50 \times 181$, and keep labels at 0/1 — off-by-one shifts or a wrong crop
  silently zero the score.
