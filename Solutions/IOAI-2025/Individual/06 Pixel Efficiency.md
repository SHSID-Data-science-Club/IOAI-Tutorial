# IOAI 2025 · Individual Contest · Pixel Efficiency (CLIP-guided rectangle selection)

| | |
|---|---|
| **Official statement** | [Individual-Contest/Pixel/Pixel.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Pixel/Pixel.ipynb) |
| **Official solution** | [Individual-Contest/Pixel/Pixel_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Pixel/Pixel_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/Individual-Contest/Pixel/` (`Pixel.ipynb`, `Pixel_Solution.ipynb`, `metrics.py`, `submission.py`, `README.md`, `IOAI Task 6 - Behind the Pixels.pdf`) |
| **Topic tags** | CLIP, zero-shot classification, vision transformers, attention saliency, sliding-window search, constrained optimisation |
| **Guide lessons needed** | [1.1 Linear Algebra](../../../Guide/1.%20Mathematical%20Methods%20For%20AI/1.1.%20Linear%20Algebra/1.1%20Linear%20Algebra.md) (dot products, cosine similarity), [5.1.1 Self-Attention](../../../Guide/5.%20Transformers/5.1.1.%20Self-Attention/5.1.1%20Self-Attention.md), [5.1.2 Cross-Attention, Masked Self-Attention & Multi-Head Attention](../../../Guide/5.%20Transformers/5.1.2.%20Cross-Attention%2C%20Masked%20Self-Attention%2C%20Multi-Head-Attention/5.1.2%20Cross-Attention%2C%20Masked%20Self-Attention%20%26%20Multi-Head%20Attention.md), [3.1 Tensors](../../../Guide/3.%20PyTorch/3.1.%20Tensors/3.1%20Tensors.md) |
| **Difficulty (1–5)** | 3 · No training at all — the whole task is *reading* a frozen model well enough to guess where it looks, then verifying the guess inside an 8-minute budget. |

## 1. The problem, restated

You work at a wildlife research station. Camera traps send photos over a
very slow satellite link, so for every photo you may transmit only a small
**rectangle** of it. Headquarters then runs a fixed, frozen image
classifier on what arrives. Your job is to choose, for each photo, the
rectangle that lets that classifier still name the animal correctly.

**The classifier.** [CLIP](https://openai.com/research/clip)
`openai/clip-vit-large-patch14`. CLIP has two halves: an *image encoder*
that turns a picture into a list of 768 numbers (a *vector*), and a *text
encoder* that turns a sentence into a vector of the same length. Both are
trained so that a picture and a caption that belong together have vectors
pointing in the same direction. "Zero-shot classification" means: encode
the image once, encode each class name once, and pick the class whose text
vector has the largest *cosine similarity* (dot product of unit vectors)
with the image vector. No training on your data happens at all.

**Data** (Hugging Face `datasets`, fields `image`, `name`, `idx`):

| Split | Size | Fields | Where |
|---|---|---|---|
| train | **700** RGB images, all $224 \times 224$ | `image`, `name` (species string), `idx` | `IOAI-official/IOAI-2025-Pixel-train` |
| test | **698** images | `image`, `idx` only — no `name` | `IOAI-official/IOAI-2025-Pixel-test`, hidden during the contest |

The grader splits the 698 test images **30 % / 70 %**, stratified by
class with `random.seed(42)`, into leaderboard A (public) and leaderboard
B (private, final). The list of species and the number of classes is **not
recoverable from the local files** (the notebooks were saved without
outputs); you learn it by loading the training set and reading
`sorted(set(ds["name"]))`.

**Output.** One rectangle per image, `((top, left), (bottom, right))`,
top-left inclusive, bottom-right exclusive (Python slice convention), all
four numbers integers in $[0, 224]$. Written to `submission.jsonl`, one JSON
object per line:

```text
{"idx": 17, "coordinates": [[84, 84], [140, 140]]}
```

**Hard constraints** (from `metrics.py::safe_load_masks` / `check_validity`):

- exactly 698 lines — one per test `idx`; a wrong count is a *format
  error* and the whole submission scores 0;
- `top < bottom`, `left < right`, all coordinates integers in $[0, 224]$;
- area $(\text{bottom}-\text{top})(\text{right}-\text{left}) \le 0.0625 \cdot 224 \cdot 224 = 3136$
  pixels — that is **at most 6.25 %** of the image, and $3136 = 56^2$
  exactly, so the largest legal square is $56 \times 56$;
- an individually invalid rectangle is counted as a **wrong** prediction
  for that image (not a format error);
- your notebook must finish all 698 images in **under 8 minutes**.

**Scoring** (`metrics.py`). For each image the grader builds the mask,
paints every pixel *outside* the rectangle black (`MEAN_COLOR = (0,0,0)`),
runs CLIP zero-shot over the class names **plus an extra class `"other"`**,
and checks the top-1 prediction against the true species:

$$\text{Score}_S = \frac{1}{|S|}\sum_{i \in S} \mathbf{1}\big[\operatorname{argmax}_k\ \text{logit}_k(\text{masked}_i) = y_i\big], \qquad S \in \{A, B\}$$

where `logit = model(pixel_values, **text_inputs).logits_per_image` with
`text_inputs = processor(text=sorted(set(names)) + ["other"])` — raw class
names, no prompt template. Committee reference points (from `Pixel.ipynb`
§6): baseline **0.19**, best **0.83** on leaderboard B.

The task folder also ships a 10 MB slide deck `IOAI Task 6 - Behind the
Pixels.pdf`; its text could not be extracted in this environment, so
nothing below relies on it.

### Interpretations and traps

- **"Other" is the enemy.** Without it, a black image with a small blob
  would still be forced to pick *some* animal and might get lucky. With it,
  a rectangle that shows only grass is confidently "other" — you must keep
  the animal, not just *a* part of the picture.
- **The centre is a bad prior.** The baseline crop `((84,84),(140,140))`
  (the centred $56 \times 56$ square) scores 0.19; camera-trap animals are
  rarely centred and rarely fit in a 56-pixel box.
- **The budget is a square of 4 × 4 CLIP patches.** ViT-L/14 cuts a
  $224 \times 224$ image into $16 \times 16 = 256$ patches of $14 \times 14$
  pixels. $56 = 4 \cdot 14$, so a legal maximal rectangle covers exactly 16
  whole patches *if* you align it to the patch grid. A misaligned rectangle
  spreads the same pixels over up to 25 partially black patches — wasted
  budget.
- **Black is not "nothing".** CLIP's preprocessing normalises pixels
  channel-wise; black becomes a strong negative value, far from the
  training distribution. The model's opinion of a masked image can differ
  from its opinion of the crop alone — always verify with the *actual*
  masked image.
- **You never see the test labels.** The best available proxy for "what
  the grader wants" is CLIP's own prediction on the *unmasked* image; keep
  that class, and you keep every image CLIP would have got right anyway.
- **8 minutes for 698 images.** ViT-L/14 is ~80 GFLOPs per image. A
  brute-force scan of all $169$ patch-aligned windows per image is
  $\approx 118{,}000$ forward passes — too many on a T4. Any workable plan
  needs a cheap way to *rank* windows and an expensive step only for a
  handful of them.

## 2. Thinking process

### Step 1 — measure the baseline and the ceiling

Run the baseline on the 700 training images (`Pixel.ipynb` does exactly
this) and, at the same time, record CLIP's top-1 on the *unmasked* image.
Two numbers appear:

| Quantity | What it tells you |
|---|---|
| unmasked accuracy | the ceiling: an image CLIP gets wrong at full size will not become right after removing 93.75 % of it |
| centre-crop accuracy (~0.19) | how far the naive prior is from the ceiling |

The gap between them is the whole game.

### Step 2 — where does CLIP look?

A vision transformer keeps one extra token, the **CLS token**, whose final
vector *is* the image embedding. In every layer the CLS token computes
attention weights over the 256 patch tokens: a number per patch saying
"how much of you do I read into my summary". Average those weights over
heads and over the last few layers and you have a $16 \times 16$ heat map
— a *saliency map* — for free, from the one forward pass you already run
to get the unmasked prediction.

Dead end noted for honesty: taking only the *last* layer's attention is
noisy on ViT-L/14 (a few "register-like" background patches receive huge
weight). Averaging the last 4 layers smooths this enough for window
ranking; a value-path variant (MaskCLIP) is better still but more code.

### Step 3 — rank all legal windows in constant time each

A saliency map is a grid of 256 numbers; the score of a $4 \times 4$ window
is the sum of its 16 entries. With a 2-D prefix-sum table $P$ (where
$P_{r,c}$ is the sum of everything above-left of $(r,c)$) any window sum is
four lookups:

$$\text{sum}(r{:}r{+}4,\ c{:}c{+}4) = P_{r+4,c+4} - P_{r,c+4} - P_{r+4,c} + P_{r,c}.$$

All $13 \times 13 = 169$ windows cost nothing. Sort them.

### Step 4 — verify the top candidates for real

Saliency is a *guess* about what the masked image will do. So take the top
$K = 8$ windows, build the 8 actual masked images (black outside), run CLIP
on the batch, and choose the window whose masked prediction equals the
unmasked prediction with the highest probability. If none of the 8 keeps
the label, pick the one with the highest probability for the target class
anyway (it is the least-bad option). Cost: 1 + 8 forward passes per image,
$\approx 6{,}300$ total — a few minutes on a modest GPU in half precision.

### Step 5 — compare with the reference recipe

`Pixel_Solution.ipynb` does something more elegant: it appends **49 extra
"mask tokens"** to the transformer input (one per $56 \times 56$ window at
stride 28 px), gives each an attention mask so it can only read *its own*
16 patches, and reads out 49 window embeddings in a **single** forward
pass. Then it "calibrates" the top 3 candidates with real masked forward
passes, exactly as in Step 4. Key numbers from that notebook:

| Setting | Value | Why |
|---|---|---|
| window sizes considered | only $4 \times 4$ patches | products $15\text{–}17$ with aspect ratio $\le 1.2$ leave only $(4,4)$ |
| `STRIDE = 2` patches | 7 positions per axis → **49** windows | keeps the sequence at $256 + 1 + 49 = 306$ tokens |
| `TOP_K = 3` | 3 verification passes | early exit as soon as one keeps the label |
| fallback | `((84,84),(140,140))` | the baseline square, if anything throws |
| reported score | **0.83** (B) | vs. baseline 0.19 |

Our Step 3–4 plan explores $169$ windows (stride 1 patch) instead of 49 and
verifies 8 instead of 3, at the cost of ~3× more compute than the mask-token
trick but ~40× less than brute force, and with a fraction of the code.

## 3. The solution (no code)

1. **Load** CLIP ViT-L/14 in half precision on the GPU, with eager
   attention so attention weights can be returned. Load the training set to
   read the class list; encode `sorted(set(names)) + ["other"]` once with
   the text encoder and unit-normalise.
2. For each test image:
   1. **One forward pass** on the full image with `output_attentions=True`.
      Record the top-1 class $c^\ast$ (the *target*) and the CLS→patch
      attention weights of the last 4 layers, averaged over heads and
      layers, reshaped to $16 \times 16$.
   2. **Prefix sums** over the saliency grid; score all $169$ patch-aligned
      $4 \times 4$ windows; keep the best $K = 8$.
   3. **Verify**: paint everything outside each candidate black, run CLIP on
      the batch of 8, compute softmax over the class list including
      `"other"`. Choose the candidate that predicts $c^\ast$ with the highest
      $p(c^\ast)$; if none does, the candidate with the highest $p(c^\ast)$.
   4. Convert the patch window $(r, c)$ to pixels
      $((14r, 14c), (14r + 56, 14c + 56))$ — exactly 3136 pixels, always
      legal — and store it under the image's `idx`.
3. **Write** `submission.jsonl`, one `{"idx", "coordinates"}` line per image,
   and assert the line count is 698.

```mermaid
flowchart LR
    I["224x224 image"] --> F["CLIP forward pass (full image)"]
    F --> T["target class c* = argmax over names + other"]
    F --> S["CLS-to-patch attention, last 4 layers -> 16x16 saliency"]
    S --> P["prefix sums: score 169 windows of 4x4 patches"]
    P --> K["top-8 windows"]
    K --> M["8 masked images (black outside)"]
    M --> V["CLIP forward pass (batch of 8)"]
    T --> C["pick window that keeps c* with highest prob"]
    V --> C
    C --> O["submission.jsonl"]
```

**Expected score and why it beats the baseline.** The centre crop ignores
the image entirely and lands at 0.19. Our window is chosen where the model
*itself* says the evidence is, then checked against the model's real
behaviour on the blacked-out picture, so every image CLIP could classify
from a $56 \times 56$ region somewhere should be kept. The reference's
49-window + 3-check variant reached 0.83 on leaderboard B; ours searches a
superset of those windows with more verification, so a similar or slightly
higher score is the honest expectation — we could not run it here (no GPU
or dataset access in this environment), so treat 0.8+ as a target, not a
measurement.

## 4. Optimizing the solution

Ordered by expected gain per minute of contest time:

1. **Check the budget first.** Time 20 images; extrapolate to 698 and keep
   a 30 % margin. If short, drop $K$ from 8 to 4 (halves cost) before
   touching anything else. Keep `torch.no_grad()` and `model.half()`.
2. **Verify with the grader's exact recipe.** Use `processor(text=labels)`
   with plain names and `"other"` appended, black fill, and
   `logits_per_image.argmax` — the same code path as `metrics.py`. Any
   prompt template ("a photo of a …") changes the decision boundary and
   silently costs accuracy.
3. **Widen the search only where needed.** For images where none of the
   top-8 windows keeps $c^\ast$, fall back to a second round with the next
   8 windows. This spends compute only on hard images.
4. **Better saliency at the same cost.** Replace CLS attention by the
   MaskCLIP value-path trick (project each patch's last-layer *value*
   vector through `post_layernorm` + `visual_projection`, dot with the
   $c^\ast$ text vector). Sharper maps → the right window lands in the top-8
   more often.
5. **Non-square rectangles.** $3136 = 56 \times 56 = 28 \times 112 = 14 \times 224$.
   Tall animals (giraffes, standing birds) can gain from $2 \times 8$ or
   $8 \times 2$ patch windows; add them to the candidate set (the reference
   deliberately excluded them with `max_aspect_ratio = 1.2`).
6. **Use the 700 training labels to *measure*, not to train.** They tell
   you the unmasked ceiling and which species fail; there is no model to
   fit, so no overfitting risk — but do not tune anything against
   leaderboard A more than a couple of times (698 · 0.3 ≈ 209 images: one
   image is 0.5 %).

Pitfalls: JSON turns tuples into lists — fine, the grader accepts both;
numpy integers must be cast to `int` before `json.dump` or serialisation
fails; never let `bottom` or `right` exceed 224 (a window at patch 12 ends at
$12 \cdot 14 + 56 = 224$ exactly — the boundary is legal, 225 is not).

## 5. Solution code

The runnable block below shows the two pure-numpy parts of the method on a
synthetic saliency map — the prefix-sum window search and a verbatim copy
of the grader's validity rule — so you can see the arithmetic without a GPU.

```python
import numpy as np

H = W = 224
PATCH, GRID = 14, 16
RETAIN_RATIO = 0.0625
MAX_AREA = int(RETAIN_RATIO * H * W)      # 3136
SIDE = int(np.sqrt(MAX_AREA))             # 56
WIN = SIDE // PATCH                       # 4 patches per window side

def check_validity(coordinates):
    """Same rule as metrics.py: False means that image is scored as wrong."""
    (top, left), (bottom, right) = coordinates
    if not all(isinstance(c, (int, np.integer)) for c in (top, left, bottom, right)):
        return False
    if not (0 <= top < 224 and 0 <= left < 224 and 1 <= bottom <= 224 and 1 <= right <= 224):
        return False
    if not (top < bottom and left < right):
        return False
    return (bottom - top) * (right - left) <= RETAIN_RATIO * 224 * 224

def best_window(sal):
    # 2-D prefix sums: any 4x4 window sum is four table lookups.
    P = np.zeros((GRID + 1, GRID + 1))
    P[1:, 1:] = sal.cumsum(0).cumsum(1)
    best, best_score = None, -np.inf
    for r in range(GRID - WIN + 1):
        for c in range(GRID - WIN + 1):
            s = P[r + WIN, c + WIN] - P[r, c + WIN] - P[r + WIN, c] + P[r, c]
            if s > best_score:
                best, best_score = (r, c), s
    return best, best_score

rr, cc = np.mgrid[0:GRID, 0:GRID]
sal = np.exp(-((rr - 10.5) ** 2 + (cc - 5.5) ** 2) / 8.0)   # blob of attention centred between patches (10,5) and (11,6)
(r, c), s = best_window(sal)
coords = ((r * PATCH, c * PATCH), (r * PATCH + SIDE, c * PATCH + SIDE))
print("max area", MAX_AREA, "= side", SIDE, "x", SIDE, "=", WIN, "x", WIN, "patches")
print("best window (patch row, col):", (r, c), "-> pixel coords", coords)
print("saliency captured: %.3f of %.3f" % (s, sal.sum()))
print("valid for the grader:", check_validity(coords))
print("baseline centre crop valid:", check_validity(((84, 84), (140, 140))))
```

Reading the output: the best window is patch `(9, 4)`, i.e. rows 9–12 and
columns 4–7 — the unique $4 \times 4$ block centred on the blob at
$(10.5, 5.5)$ — which converts to pixel coordinates
`((126, 56), (182, 112))`: area $56 \times 56 = 3136$, exactly the cap.
Both it and the baseline centre square pass the validity check.

The full pipeline needs the Hugging Face datasets, `transformers`, and a
GPU, so it is marked non-executable. Run it as `submission.ipynb`.

```python-noexec
import json
import math
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor

MODEL_PATH = "openai/clip-vit-large-patch14"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
H = W = 224
PATCH, GRID = 14, 16
RETAIN_RATIO = 0.0625
MAX_AREA = int(RETAIN_RATIO * H * W)      # 3136 = 56 * 56
SIDE = int(math.sqrt(MAX_AREA))           # 56 px = 4 patches
WIN = SIDE // PATCH                       # 4
TOP_K = 8                                 # candidates verified with a real forward pass
N_ATTN_LAYERS = 4                         # layers averaged for the saliency map

train = load_dataset("IOAI-official/IOAI-2025-Pixel-train", split="train")
test = load_dataset("IOAI-official/IOAI-2025-Pixel-test", split="test")
labels = sorted(set(train["name"])) + ["other"]          # same list the grader builds

# eager attention so output_attentions=True returns the weights
model = CLIPModel.from_pretrained(MODEL_PATH, attn_implementation="eager").to(DEVICE).eval()
processor = CLIPProcessor.from_pretrained(MODEL_PATH)
if DEVICE == "cuda":
    model.half()

with torch.no_grad():
    text_inputs = processor(text=labels, return_tensors="pt", padding=True).to(DEVICE)
    text_feat = model.get_text_features(**text_inputs)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)   # (K+1, 768)


def pixel_batch(pil_images):
    px = processor(images=pil_images, return_tensors="pt")["pixel_values"]
    return px.to(DEVICE, dtype=model.dtype)                       # (B, 3, 224, 224)


def zero_shot_probs(pixel_values):
    feats = model.get_image_features(pixel_values=pixel_values)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    logits = model.logit_scale.exp() * feats @ text_feat.T        # (B, K+1)
    return logits.float().softmax(dim=-1)


def cls_saliency(pixel_values):
    out = model.vision_model(pixel_values=pixel_values, output_attentions=True)
    att = torch.stack(out.attentions[-N_ATTN_LAYERS:])            # (L, 1, heads, 257, 257)
    cls_to_patch = att[:, 0, :, 0, 1:].float().mean(dim=(0, 1))   # (256,)
    return cls_to_patch.reshape(GRID, GRID).cpu().numpy()


def window_scores(sal):
    P = np.zeros((GRID + 1, GRID + 1))
    P[1:, 1:] = sal.cumsum(0).cumsum(1)
    n = GRID - WIN + 1
    return {(r, c): P[r + WIN, c + WIN] - P[r, c + WIN] - P[r + WIN, c] + P[r, c]
            for r in range(n) for c in range(n)}


def to_coords(r, c):
    return ((r * PATCH, c * PATCH), (r * PATCH + SIDE, c * PATCH + SIDE))


def apply_mask(img, coords):
    # identical to the grader: keep the rectangle, paint everything else black
    (top, left), (bottom, right) = coords
    src = np.array(img)
    out = np.zeros_like(src)
    out[top:bottom, left:right] = src[top:bottom, left:right]
    return Image.fromarray(out)


def is_valid(coords):
    (top, left), (bottom, right) = coords
    ok = all(isinstance(v, int) and 0 <= v <= 224 for v in (top, left, bottom, right))
    return ok and top < bottom and left < right and (bottom - top) * (right - left) <= MAX_AREA


masks = {}
with torch.no_grad():
    for item in test:
        img = item["image"].convert("RGB")
        px = pixel_batch([img])
        target = int(zero_shot_probs(px).argmax(dim=-1).item())    # CLIP's own full-image label
        sal = cls_saliency(px)
        ranked = sorted(window_scores(sal).items(), key=lambda kv: -kv[1])[:TOP_K]
        cands = [to_coords(r, c) for (r, c), _ in ranked]

        probs = zero_shot_probs(pixel_batch([apply_mask(img, cd) for cd in cands]))  # (TOP_K, K+1)
        keeps_label = probs.argmax(dim=-1) == target
        p_target = probs[:, target]
        # windows that keep the label rank above all others; ties broken by confidence
        score = torch.where(keeps_label, p_target, p_target - 1.0)
        best = cands[int(score.argmax().item())]
        assert is_valid(best), best
        masks[int(item["idx"])] = best

assert len(masks) == len(test), (len(masks), len(test))

# Exactly the writer the grader expects: one {"idx", "coordinates"} object per line.
with open("submission.jsonl", "w") as f:
    for idx, coordinates in masks.items():
        json.dump({"idx": idx, "coordinates": coordinates}, f)
        f.write("\n")
print("Masks saved to submission.jsonl")
```

How this differs from the official solution, and why: the reference adds
49 training-free "mask tokens" (copies of the CLS embedding) with a custom attention mask to read every
window's embedding in one pass (an elegant MaskCLIP-style trick that needs
a subclass of `CLIPVisionTransformer`), then verifies the top 3. We use the
attention weights CLIP already computes as a saliency map, rank 169 windows
with prefix sums, and verify the top 8 with the grader's own masking. The
result is ~60 lines instead of ~300, no model surgery, a denser search
grid, and more verification — for roughly 3× the GPU time, still well
inside 8 minutes in half precision.

## 6. What to take away

- **A frozen model is still a source of information.** Attention weights,
  patch–text similarities, and the model's own top-1 are all free
  by-products of one forward pass; under a time cap they replace training.
- **Rank cheaply, verify expensively.** Saliency ranks 169 windows in
  microseconds; the 8 real forward passes catch the cases where the guess
  is wrong. This two-stage pattern (candidate generation → re-scoring)
  recurs in retrieval, detection and search tasks.
- **Read the grader before the model.** The `"other"` class, the black
  fill, the raw class names without prompts, and "invalid = wrong, missing
  = zero for everyone" each shape the optimal strategy.
- **Align to the model's grid.** $56 = 4 \times 14$ is not a coincidence:
  a budget that matches whole patches is worth more than the same pixel
  count spread over partial patches.
- **Prefix sums turn $O(n^2)$ window sums into $O(1)$.** A 10-line trick
  from competitive programming that shows up whenever you score
  rectangles on a grid.
