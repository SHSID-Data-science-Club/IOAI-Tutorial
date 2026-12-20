# IOAI 2025 · At-Home Round · Satellite Weather Forecasting

| | |
|---|---|
| **Official statement** | [At-Home-Round/Weather/Weather.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Weather/Weather.ipynb) |
| **Official solution** | [At-Home-Round/Weather/Weather_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Weather/Weather_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/At-Home-Round/Weather/` |
| **Topic tags** | semantic segmentation, U-Net, satellite imagery, metadata fusion, missing channels, Dice loss |
| **Guide lessons needed** | [4.1 Forward Propagation & Activation Functions](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.1.%20Forward%20Propagation%2C%20Activation%20Functions%2C%20Linear%20Layer/4.1%20Forward%20Propagation%20%26%20Activation%20Functions.md), [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md), [1.3.3 Mean](../../../Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.3.%20Mean/1.3.3%20Mean.md) |
| **Difficulty (1–5)** | 3 · The U-Net itself is standard; the traps are the two patch sizes, the missing/corrupted channels, and the hybrid Dice + image-level metric. |

## 1. The problem, restated

You are given patches from the GOES-16 weather satellite and must decide, for
every pixel, whether it is raining at that spot on Earth — a binary semantic
segmentation task.

**Inputs.** Each patch has **16 spectral channels** (C01–C03 visible,
C04–C06 near-infrared, C07–C16 infrared) at one of two resolutions:
$128 \times 128$ or $256 \times 256$. A metadata CSV gives the patch's
top-left latitude/longitude and its UTC start/end time, plus a utility
function `solar_elevation(x, y, dt_utc)` that computes the sun's elevation
angle for any pixel and timestamp.

**Labels.** MRMS precipitation masks: 1 = rain, 0 = no rain, at the patch
resolution. Training patches are *biased toward rain* — only patches with at
least 3% rainy pixels were kept. Validation/test patches reflect real
conditions: many have no rain at all, and **some have missing or corrupted
channels** (transmission issues simulated by the organisers).

**Submission.** `submission.zip` containing `pred_a.npz` (public leaderboard)
and `pred_b.npz` (private). Each `.npz` holds two boolean arrays:

- `Y_pred_128` of shape $51 \times 128 \times 128$,
- `Y_pred_256` of shape $183 \times 256 \times 256$.

**Scoring** (`metric_v5/metrics.py`). For each patch, compute the Dice
coefficient between prediction and truth, and a binary "does it rain at all in
this image?" flag (`any` pixel over 0.5). Then

$$\text{Score} = \frac{\overline{\text{Dice}} + \text{RainAccuracy}}{2}$$

where $\overline{\text{Dice}}$ is the mean per-image Dice over both patch
sizes and *RainAccuracy* is the accuracy of the image-level rain/no-rain flag.
The same formula is applied to `pred_a.npz` and `pred_b.npz` separately.

**Constraints.** You may *not* use external datasets or external pretrained
models — only the provided baseline U-Net weights. You *may* use the metadata
(latitude, longitude, time, sun elevation) and change the inference logic.
The organisers also ask you not to look up weather-forecasting literature.

### Interpretations and traps

- **Half the score needs no pixels at all.** Image-level rain accuracy is
  half of the final score. A model that confidently says "no rain" on the
  (many) dry validation patches collects easy points; a model that scatters a
  few false-positive pixels loses both halves of the score at once.
- **Train/validation shift is deliberate.** Training data is filtered to
  $\geq 3\%$ rain; the validation set is mostly dry. A threshold tuned on
  training data will over-predict rain. Tune the probability threshold on a
  split that mimics the dry distribution — or simply keep the threshold at
  0.5 and rely on Dice + image-level penalty discipline.
- **Missing channels are NaN, not zeros.** The baseline's normalisation
  ignores NaNs when computing per-channel mean/std. If you normalise naively
  you poison every sample. Keep NaN-aware statistics and consider a
  "channel-present" mask or channel-dropout augmentation at training time.
- **Two input sizes.** You can process the sizes separately, or unify them:
  the reference upsamples $128 \times 128$ patches to $256 \times 256$ and
  feeds a flag telling the model which native size it is looking at.
- **Metadata is genuinely useful.** Sun elevation separates "bright because
  sunlit" from "bright because cloud" — the reference exploits it.

## 2. Thinking process

**Step 1 — inspect the data layout.** `X_train`/`Y_train` come as arrays
split by patch size; a metadata CSV lines up indices. The label channel rides
along as a 17th channel in the raw files, so the first job is splitting
$x$ (16 channels) from $y$ (mask) and computing per-channel normalisation
statistics *ignoring NaNs*.

**Step 2 — establish the baseline.** The provided pretrained U-Net
(`UNetSegmentation`, `in_channels=16`, saved weights loaded via
`load_state_dict`) already trains with BCE + Dice. Two quick observations:
(a) it never sees sun elevation, even though the statement hands you a
function to compute it; (b) it treats 128 and 256 patches identically.

**Step 3 — hypotheses.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Baseline U-Net as-is | Pretrained weights, BCE+Dice | Works, but ignores metadata | Fine-tune, don't retrain from scratch |
| Add sun elevation channel | Compute elevation per pixel from lat/lon/time | Visible channels are useless at night — model needs this | Inject the scalar at the bottleneck |
| Two-size handling | 128 and 256 share one model | Upsampling 128→256 keeps batch shapes uniform | Adopt, with a `size_flag` |
| NaN handling | Corrupted channels exist in val/test | Mean/std must skip NaNs | Per-channel normalise, NaN-safe |

**Step 4 — what failed / quirks in the reference.** The solution's training
loop branches on `if size_flag == 0` *per batch* — that only works if a batch
is homogeneous, so in practice you should group or sort by `size_flag`, or
keep both sizes at their native resolution and pad. Also, the provided
`evaluate_on_test_custom` adds the angle to `x` and calls `model(x)`, while
the model's `forward(x, a)` multiplies the bottleneck by the angle — an
inconsistency in the notebook worth noticing (in words: it multiplies the
1024-channel bottleneck by the scalar sun-elevation value).

**Step 5 — decision.** Fine-tune the given U-Net weights with a combined
BCE + Dice loss, normalise channels NaN-safely, unify patch sizes by
nearest-neighbour upsampling of 128-patches to 256, and feed the solar
elevation angle as a global conditioning scalar.

## 3. The solution (no code)

1. **Compute solar elevation** for every patch using `solar_elevation` and
   the metadata (top-left lat/lon + UTC time). One scalar per sample.
2. **Dataset**: `HybridSolarElevationDataset` concatenates the 128-set and
   the 256-set; 128-patches are nearest-upsampled to $256\times256$ and tagged
   `size_flag=0`. Every sample is per-channel normalised.
3. **Model**: the provided `UNetSegmentation` — four encoder blocks
   (Conv–BN–ReLU–Conv–BN–ReLU, $16\to64\to128\to256\to512$), a
   $512\to1024$ bottleneck, mirrored decoder with transposed convs and skip
   connections, $1\times1$ conv to a single logit map. The reference loads
   the provided baseline weights first (`load_state_dict`).
4. **Inject metadata**: multiply the bottleneck feature map by the sun
   elevation scalar (`m = m * a`), a cheap FiLM-style conditioning.
5. **Loss**: $\mathcal{L} = \text{BCEWithLogits} + \text{DiceLoss}$ with
   logits clamped to $[-20, 20]$; NaN losses are skipped. Adam
   ($\text{lr}=10^{-3}$), batch 32, ~10 epochs.
6. **Inference**: sigmoid, threshold 0.5, write `Y_pred_128`/`Y_pred_256`
   arrays to `pred_a.npz` and `pred_b.npz`, zip as `submission.zip`.

```mermaid
flowchart TD
    A["16-channel patch"] --> N["NaN-safe per-channel normalise"]
    M["metadata: lat, lon, UTC"] --> S["solar_elevation() scalar a"]
    N --> E["U-Net encoder"]
    E --> B["Bottleneck x a"]
    S --> B
    B --> D["U-Net decoder + skips"]
    D --> P["sigmoid > 0.5"]
    P --> O["pred_a.npz / pred_b.npz"]
```

**Why it beats the baseline.** It keeps the pretrained weights (you may not
bring in others), adds the one piece of side information the statement
explicitly legitimises, and trains with a loss (BCE+Dice) that mirrors the
Dice half of the score.

## 4. Optimizing the solution

1. **Threshold sweep for the image-level flag.** Half the score is binary
   rain/no-rain per image. A separate, higher threshold for "any rain"
   (e.g. require $>k$ rainy pixels or a high mean probability) can rescue
   dice-poor but dry-correct predictions.
2. **Channel-dropout augmentation.** Randomly zero/NaN one channel during
   training so a corrupted validation channel costs nothing.
3. **Tune on a rain-depleted split.** Rebuild your validation subset with
   the true (mostly-dry) distribution before picking thresholds.
4. **Sun elevation as a full channel** rather than a bottleneck multiplier —
   broadcast it to $256\times256$ as a 17th input channel so early convs can
   use it spatially.
5. **Test-time augmentation**: horizontal/vertical flips are safe for
   satellite patches.

Pitfalls: never let a NaN reach the loss; keep track of which `size_flag`
produces which output resolution when writing the npz keys (they are strict:
$51\times128\times128$ and $183\times256\times256$).

## 5. Solution code

```python-noexec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNetSegmentation(nn.Module):
    def __init__(self, in_channels=16):
        super().__init__()
        blk = lambda i, o: nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.e1, self.e2 = blk(in_channels, 64), blk(64, 128)
        self.e3, self.e4 = blk(128, 256), blk(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.mid  = blk(512, 1024)
        self.up4, self.d4 = nn.ConvTranspose2d(1024, 512, 2, 2), blk(1024, 512)
        self.up3, self.d3 = nn.ConvTranspose2d(512, 256, 2, 2), blk(512, 256)
        self.up2, self.d2 = nn.ConvTranspose2d(256, 128, 2, 2), blk(256, 128)
        self.up1, self.d1 = nn.ConvTranspose2d(128, 64, 2, 2), blk(128, 64)
        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x, a):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        m = self.mid(self.pool(e4)) * a.view(-1, 1, 1, 1)
        d4 = self.d4(torch.cat([self.up4(m), e4], 1))
        d3 = self.d3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.final(d1)

def dice_loss(logits, y, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum(dim=(1, 2, 3))
                                    + y.sum(dim=(1, 2, 3)) + eps)).mean()

# loss = nn.BCEWithLogitsLoss()(logits.clamp(-20, 20), y) + dice_loss(logits, y)
# preds = (torch.sigmoid(model(x, angle)) > 0.5).float()
# np.savez("pred_a.npz", Y_pred_128=arr128, Y_pred_256=arr256)  # strict keys/shapes
```

Full training/inference code: `Weather_Solution.ipynb` in the local copy.

## 6. What to take away

- **Decompose hybrid metrics.** (Dice + image accuracy)/2 means a separate
  post-hoc decision rule for the image-level term is legitimate and cheap.
- **Train/test distribution shifts are deliberate in IOAI tasks.** A
  rain-biased training set plus a dry validation set punishes any threshold
  tuned on the wrong distribution.
- **Metadata is a feature, not a footnote.** When a statement hands you a
  physics helper (`solar_elevation`), it is usually the intended lever.
- **Corrupted inputs are part of the test.** NaN-safe normalisation and
  channel-dropout training are cheap insurance.
