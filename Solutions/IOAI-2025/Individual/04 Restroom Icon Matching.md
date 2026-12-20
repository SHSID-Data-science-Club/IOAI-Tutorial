# IOAI 2025 · Individual Contest · Restroom Icon Matching (cross-gender CLIP retrieval)

| | |
|---|---|
| **Official statement** | [Individual-Contest/Restroom/Restroom.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Restroom/Restroom.ipynb) |
| **Official solution** | [Individual-Contest/Restroom/Solution/Restroom_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Restroom/Solution/Restroom_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/Individual-Contest/Restroom/` (`clip2retrieval.py`, `Solution/Scoring/`) |
| **Topic tags** | CLIP embeddings, image retrieval, contrastive / SupCon fine-tuning, precision@1 |
| **Guide lessons needed** | [1.1 Linear Algebra](../../../Guide/1.%20Mathematical%20Methods%20For%20AI/1.1.%20Linear%20Algebra/1.1%20Linear%20Algebra.md) (cosine similarity), [5.1.2 Cross-Attention, Masked Self-Attention & Multi-Head Attention](../../../Guide/5.%20Transformers/5.1.2.%20Cross-Attention%2C%20Masked%20Self-Attention%2C%20Multi-Head-Attention/5.1.2%20Cross-Attention%2C%20Masked%20Self-Attention%20%26%20Multi-Head%20Attention.md), [4.2 Backpropagation, Gradient Descent & Adam](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.2.%20Backpropagation%2C%20Gradient%20Descent%2C%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation%2C%20Gradient%20Descent%20%26%20Adam.md) |
| **Difficulty (1–5)** | 4 · The baseline is one line of CLIP code, but the "match is cross-gender and filename-shuffled" twist punishes naive retrieval. |

## 1. The problem, restated

Public restrooms mark their doors with stylised human icons. For each
restroom there is a *female* icon and a *male* icon designed as a pair, plus
cropped close-ups of each. Given a **cropped icon** (the query), find the
matching **original icon** in a gallery — but the correct match is the
*opposite-gender* original from the same restroom, not the same-gender one.

**Training data.** 82 restroom identities × 4 images each:

```
crop/female/i.png    crop/male/i.png
orig/female/i.png    orig/male/i.png
```

**Validation / test.** `query/` holds cropped icons and `gallery/` holds
originals — but filenames are **independently shuffled**, so index $i$ in
query does not correspond to index $i$ in gallery. The gallery contains
**exactly two originals per query** (the same-restroom female + male), so the
gallery is twice the query size.

**Submission.** `submission_a.npy` and `submission_b.npy` — integer arrays of
1-based gallery indices, one per query.

**Scoring** (`Solution/Scoring/metrics.py`): precision@1 — a prediction is
correct only if it equals the ground-truth gallery index exactly.

$$\text{Score} = \frac{\#\text{correct matches}}{\#\text{queries}}$$

Statement-reported reference points: baseline **0.77**, Scientific Committee
best **0.90** (leaderboard B); a runtime violation scores 0. The shipped
`Solution/Scoring/score.json` records **1.0 (A) / 0.8667 (B)** for the
reference submission.

### Interpretations and traps

- **The obvious top-1 is the wrong gender.** A crop of the female icon looks
  most like the *female* original — which is in the gallery but is the wrong
  answer. The baseline therefore takes the **second-highest** similarity.
- **Two candidates per query means a smart prior.** Exactly one of the two
  same-restroom originals is correct; if you can predict the query's gender
  and each candidate's gender, the problem collapses to "pick the
  opposite-gender one among plausible matches".
- **Filenames carry no signal** — matching is purely visual.
- **1-based indexing.** Off-by-one in the saved `.npy` wipes the score.
- **Runtime limit.** Exceeding the execution budget scores 0; CLIP
  ViT-B/16-scale inference over the gallery is comfortably fast.

## 2. Thinking process

**Step 1 — draw the failure mode.** Embed queries and gallery with CLIP,
nearest-neighbour: mostly you retrieve the same-gender original. Precision@1
collapses to ~0 unless you handle the gender flip.

**Step 2 — the baseline's trick.** The statement baseline (`Restroom.ipynb`)
embeds with OpenAI CLIP ViT-B/16, normalises, dots query against gallery,
and takes the **rank-2** item — skipping the rank-1 because it is usually the
self-like same-gender image. That already scores ~0.77.

**Step 3 — hypotheses to go further.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| Zero-shot CLIP, argmax | simplest | Retrieves same-gender original | Reject |
| Skip rank-1 | baseline heuristic | 0.77 — helps but is crude | Baseline |
| Train identity embedding | SupCon over (crop, same-restroom orig) pairs | `clip2retrieval.py` implements this | Adopt |
| Gender-aware scoring | penalise same-gender candidates | gallery has 2 candidates/query; gender flips the answer | Adopt |
| Ensemble λ sweep | trade-off cosine vs gender penalty | swept on validation | Adopt |

**Step 4 — the reference approach** (`clip2retrieval.py`): keep a **frozen**
CLIP for a gender-probability head, **fine-tune a second CLIP visual
encoder** for restroom identity using a supervised-contrastive loss over the
82 training identities (crop↔orig, both genders are positive pairs of the
same identity). At inference, score each candidate as

$$s(q, g) = \cos(q, g) - \lambda\, P(\text{same gender as } q)$$

sweep several $\lambda$ values plus a "skip rank-1" toggle on the validation
split, and keep the best configuration. (Note: the committed notebook's CLIP
install line needed GitHub access, which was unreachable in the local
sandbox — the approach is documented from source + the shipped score.json.)

**Step 5 — decision.** Fine-tuned identity CLIP + gender penalty + small
validation sweep; save 1-based indices.

## 3. The solution (no code)

1. **Two CLIP visual encoders.** Encoder A is frozen and only produces
   gender probabilities (prompt-free, via a small head or text prompts like
   "female restroom icon" / "male restroom icon"). Encoder B is fine-tuned
   on the 82 identities with a SupCon-style loss so that all four images of
   one restroom cluster together regardless of gender.
2. **Embed** all queries and gallery items with encoder B; cosine-similarity
   matrix $Q \times G$.
3. **Penalty.** For each pair, compute the probability that query and
   candidate share a gender; subtract $\lambda \cdot P(\text{same})$.
4. **Select.** Optionally skip rank-1 (the self-like hit), then take argmax
   of the adjusted score; sweep $(\lambda, \text{skip})$ on validation.
5. **Save** 1-based indices to `submission_a.npy` / `submission_b.npy`.

```mermaid
flowchart LR
    Q["crop query"] --> B["fine-tuned CLIP encoder B"]
    G["gallery origs"] --> B
    B --> C["cosine similarity"]
    Q --> A["frozen CLIP encoder A -> gender prob"]
    G --> A
    A --> P["P(same gender)"]
    C --> S["score = cos - lambda * P(same)"]
    P --> S
    S --> R["argmax -> 1-based index"]
```

**Why it beats the baseline.** The rank-2 trick encodes "probably not the
same image" but throws away real information when the same-gender original
isn't rank-1. The learned identity space plus an explicit same-gender penalty
directly models the task's actual rule.

## 4. Optimizing the solution

1. **Verify the gallery-pair structure**: for each query, check whether the
   top-2 gallery items really are the two same-restroom originals — then the
   task reduces to a binary gender decision, where even a modest gender
   classifier wins.
2. **Hard-negative training**: use other restrooms' same-gender originals as
   explicit negatives to sharpen identity boundaries.
3. **Bigger CLIP** (ViT-L/14) for encoder B if runtime allows.
4. **Calibration**: convert cosine similarities to a proper probability
   before mixing with the gender term (temperature scaling), so $\lambda$
   sweeps transfer between A and B splits.
5. **TTA**: average embeddings over small crops/flips.

Pitfalls: 0-based indices in the saved file; assuming the gallery index
matches the query index (filenames are shuffled); over-penalising same
gender when the gender head is itself wrong.

## 5. Solution code

```python-noexec
import numpy as np, torch, open_clip  # or: import clip

# encoder_b: CLIP visual encoder fine-tuned with SupCon on 82 identities
# gender_prob(x): frozen CLIP -> P(icon is female)

def predict(queries, gallery, lam=0.5, skip_top1=False):
    q = encoder_b.encode_image(queries); q /= q.norm(dim=-1, keepdim=True)
    g = encoder_b.encode_image(gallery); g /= g.norm(dim=-1, keepdim=True)
    sim = q @ g.T                                     # (n_queries, n_gallery)
    p_same = (gender_prob(queries)[:, None] * gender_prob(gallery)[None, :]
              + (1 - gender_prob(queries))[:, None]
                * (1 - gender_prob(gallery))[None, :])
    score = sim - lam * p_same
    if skip_top1:
        score.scatter_(1, score.argmax(1, keepdim=True), -np.inf)
    return score.argmax(1).numpy() + 1                # 1-based indices

# np.save("submission_a.npy", predict(queries_a, gallery_a))
# np.save("submission_b.npy", predict(queries_b, gallery_b))
```

Full training code (SupCon loss, gender head, λ sweep):
`IOAI-2025-main/IOAI-2025-main/Individual-Contest/Restroom/clip2retrieval.py`.

## 6. What to take away

- **Check what the top-1 answer *means* before trusting argmax.** Here the
  most similar item was structurally the wrong answer — a task-level twist
  no amount of embedding quality fixes alone.
- **Exploit structural guarantees.** "Exactly two gallery items per query,
  opposite gender correct" turns fuzzy retrieval into a constrained choice.
- **Separate the two jobs.** One encoder for identity, one (frozen) for
  gender — each easier to train than a single model doing both.
- **Sweep decision hyperparameters on the public split** ($\lambda$,
  skip-top-1) rather than committing analytically; score.json shows the
  validation set can saturate (A = 1.0) while B stays honest (0.867).
