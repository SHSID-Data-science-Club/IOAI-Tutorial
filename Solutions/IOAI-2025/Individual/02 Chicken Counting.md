# IOAI 2025 · Individual Contest · Chicken Counting (density estimation)

| | |
|---|---|
| **Official statement** | [Individual-Contest/Chicken_Counting/Chicken_Counting.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Chicken_Counting/Chicken_Counting.ipynb) |
| **Official solution** | [Individual-Contest/Chicken_Counting/Chicken_Counting_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Chicken_Counting/Chicken_Counting_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/Individual-Contest/Chicken_Counting/` |
| **Topic tags** | crowd counting, density maps, transfer learning, regression, relative error |
| **Guide lessons needed** | [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md), [2.3 Regularization, Bias-Variance, Kernels & Cross Validation](../../../Guide/2.%20Machine%20Learning%20Generics/2.3.%20Regularization%2C%20Bias-Variance%20Trade-Off%2C%20Kernel%20Methods%2C%20Cross%20Validation/2.3%20Regularization%2C%20Bias-Variance%2C%20Kernels%20%26%20Cross%20Validation.md), [1.3.3 Mean](../../../Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.3.%20Mean/1.3.3%20Mean.md) |
| **Difficulty (1–5)** | 3 · Conceptually simple (regress a density map), but 100 training images, a frozen-ish encoder, and a sum-based metric create an unusual training dynamic. |

## 1. The problem, restated

Silkie chickens roam free on a farm; count them from photos. Instead of
outputting a single number, the task asks for a **density map**: a
$180 \times 320$ real-valued matrix whose entries sum to the chicken count.

**Data.**

- `datasets/train`: 100 RGB images, each $3 \times 720 \times 1280$
  (PIL), each paired with a density map of shape $180 \times 320$
  (reshaped to $1 \times 180 \times 320$ for training). The map's total mass
  is the true count.
- `test_a` (leaderboard A / validation) and `test_b` (leaderboard B / test):
  100 images each, no density maps. Only the B score counts for the final
  ranking.
- `base.pth`: pretrained weights for the **first four layers** of a feature
  extractor; `load_pretrained_weights_partial` loads them into your model.

**Task.** Build `DensityDecoder` on top of the pretrained extractor (or any
model of your own) and output a $180\times320$ map per image.

**Submission.** A `submission.npz` with keys `pred_a` and `pred_b`, each of
shape $100\times1\times180\times320$ (or $100\times180\times320$ — the
channel dim may be squeezed). All values must be real, finite, and
**non-negative** — any violation scores 0.

**Scoring** (`metrics.py`). For each image, sum the predicted map to get
$\hat y$ and the true map to get $y$; the relative error is
$|y - \hat y| / y$. The score is

$$\text{Score} = \exp\!\left(-\frac{1}{n}\sum_{i=1}^{n} \frac{|y_i - \hat y_i|}{y_i}\right)$$

so a mean relative error of 10% gives $e^{-0.1} \approx 0.905$. The metric
also reports MAE, MSE, and mean predicted/true counts. Committee scores:
baseline **0.71**, best **0.89** on leaderboard B.

### Interpretations and traps

- **Only the sum matters.** The metric integrates each map over space; the
  *shape* of the density is unscored. Anything that gets the total right
  wins — including a model that spreads mass evenly. But matching blob
  *locations* is still the easiest way to get the sum right.
- **The output scale is the hidden difficulty.** Density entries are tiny
  (a count of ~100 spread over $180\times320=57600$ pixels means entries
  ~$10^{-3}$). The baseline multiplies the decoder output by `scale = 100`;
  the reference uses `scale = 300`. If your raw network outputs
  $O(1)$ numbers, an unscaled map over-counts by orders of magnitude —
  remember predictions must be non-negative, so a `ReLU`/scaling layer is
  effectively mandatory.
- **Negative density = automatic zero.** Clamp or use a non-negative output
  activation.
- **GPU memory warning is real.** The statement warns a full U-Net on
  $720\times1280$ images easily OOMs — the baseline downsamples inputs to
  $180\times320$ first.
- **Best checkpointing matters.** The reference selects by *validation MAE
  of the count*; with 100 training images, the last epoch is rarely the best.

## 2. Thinking process

**Step 1 — inspect a density map.** Sum it: you get the count. Entries are
small and positive, concentrated at chicken locations. So the model is a
regressor that must get the *integral* right.

**Step 2 — the baseline's scale trick.** In `Chicken_Counting.ipynb`, the
decoder ends with `self.scale = 100.0` applied to the output; inputs are
resized $720\times1280 \to 180\times320$, features extracted by the four
pretrained layers, decoded back to a 1-channel map. Loss: MSE computed for
logging, but **MAE is what is backpropagated**, with gradient clipping and
Adam (lr $10^{-4}$, wd $10^{-4}$), 20 epochs.

**Step 3 — hypotheses.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Bigger input resolution | finer density detail | OOM warning in statement; sum-only metric doesn't need it | Reject |
| scale=100 output | baseline constant | Mean count is larger than 100× a unit-scale output → systematic undercount | Increase |
| scale=300 | reference constant | Matches the density magnitudes better | Adopt |
| Backprop MSE | smoother gradients | MAE aligns better with mean-relative-error counting | Keep MAE (both are logged) |
| Best-checkpoint on val MAE | 30 epochs, save lowest val | Reference does this | Adopt |

**Step 4 — what the reference changes.** `Chicken_Counting_Solution.ipynb`
keeps the pipeline but (a) trains 30 epochs instead of 20, (b) uses
`scale = 300.0`, and (c) snapshots the best model by validation MAE. The
count sum, not the per-pixel map, is the target.

**Step 5 — decision.** Frozen/partially-loaded 4-layer extractor →
`DensityDecoder` → `×300` scaling + non-negativity → train on MAE with
Adam $10^{-4}$ and gradient clipping → save best-val-MAE weights → predict
both splits → `np.savez` with the two required keys.

## 3. The solution (no code)

1. **Preprocess**: resize each $720\times1280$ image to $320\times180$
   ($W\times H$ for PIL), convert to float tensor, keep the density target
   at $180\times320$.
2. **Model**: `base.pth` weights into the first four conv layers (partial
   load), then a small decoder — conv + upsample stages back to
   $1\times180\times320$ — followed by a multiplicative `scale = 300.0` and
   a non-negative activation.
3. **Train**: 30 epochs, Adam lr $10^{-4}$ wd $10^{-4}$, MAE backpropagated,
   MSE logged, gradient-norm clipping; hold out a validation fraction and
   keep the weights with the lowest validation count-MAE.
4. **Predict** `test_a` and `test_b`, reshape to $100\times1\times180\times320$,
   `np.savez("submission.npz", pred_a=..., pred_b=...)`.

```mermaid
flowchart LR
    A["image 720x1280"] --> R["resize 180x320"]
    R --> E["pretrained 4-layer encoder (base.pth)"]
    E --> D["DensityDecoder upsample to 1x180x320"]
    D --> S["x scale (300) + non-negative"]
    S --> M["density map"]
    M --> SUM["sum = count"]
```

**Why it beats the baseline.** The baseline's `scale=100` systematically
under-estimates maps whose total mass sits in the few-hundred range;
`scale=300` plus best-checkpoint selection recovers most of the gap between
0.71 and the committee's 0.89 without changing the architecture.

## 4. Optimizing the solution

1. **Calibrate the scale on validation.** `scale` is one scalar — sweep it
   (or make it a learnable parameter) and directly minimise mean relative
   error.
2. **Train the sum explicitly.** Add a loss term
   $\lvert \sum \hat D - \sum D \rvert / \sum D$ — i.e. the actual metric —
   on top of per-pixel MAE.
3. **Data augmentation**: horizontal flips and small crops preserve the
   count; brightness jitter is safe. Rotations change camera geometry —
   avoid.
4. **Fine-tune the encoder** (unfreeze later layers at small lr) once the
   decoder has converged; 100 images overfit quickly otherwise.
5. **Ensemble/seed averaging** of predicted maps is cheap and reduces the
   variance that dominates $\exp(-\overline{\text{MRE}})$.

Pitfalls: any NaN/negative pixel invalidates the whole submission; shapes
other than $(100,1,180,320)$/$(100,180,320)$ score 0; do not squeeze
`pred_a`/`pred_b` to a different ordering.

## 5. Solution code

```python-noexec
import torch, torch.nn as nn, numpy as np

class ChickenCounter(nn.Module):
    def __init__(self, encoder, scale=300.0):
        super().__init__()
        self.encoder = encoder            # first 4 layers, base.pth
        self.decoder = DensityDecoder()   # upsamples to (B,1,180,320)
        self.scale = scale

    def forward(self, x):                 # x: (B,3,180,320)
        f = self.encoder(x)
        d = self.decoder(f)
        return torch.relu(d) * self.scale # non-negative, count-scale

# training loop sketch (see Chicken_Counting_Solution.ipynb):
#   optimizer = torch.optim.Adam(model.parameters(), lr=1e-4,
#                                weight_decay=1e-4)
#   for each batch:
#       pred = model(images)
#       mae = (pred - density).abs().mean(); mae.backward()
#       torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#       optimizer.step()
#   keep state_dict with lowest validation MAE of pred.sum() vs density.sum()
#
# submission:
#   np.savez("submission.npz",
#            pred_a=preds_a.reshape(100, 1, 180, 320),
#            pred_b=preds_b.reshape(100, 1, 180, 320))
```

The decoder definition and full training loop are in
`Chicken_Counting_Solution.ipynb` (and the fill-in `DensityDecoder` stub in
the task notebook).

## 6. What to take away

- **When a metric integrates your output, output-scale is the whole game.**
  A single constant (`scale`) moved this task's score more than any
  architecture change.
- **Non-negativity and shape constraints are validation rules, not
  suggestions** — one negative pixel scores the whole npz at 0.
- **Density counting turns detection into regression** — useful whenever
  objects are too small/numerous to box.
- **Small datasets reward discipline**: partial pretrained weights, modest
  epochs, gradient clipping, and best-checkpoint selection beat capacity.
