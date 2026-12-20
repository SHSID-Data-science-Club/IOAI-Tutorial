# IOAI 2024 · On-Site · The Madarian Cow Mystery (CV)

| | |
|---|---|
| **Official statement** | [Madarian_Cow.ipynb](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Madarian_Cow/Madarian_Cow.ipynb) (task folder with `Solution/`: [tree](https://github.com/IOAI-official/IOAI-2024/tree/main/On-Site-Round/Madarian_Cow)) |
| **Local copy** | `IOAI-2024-main/On-Site-Round/Madarian_Cow/Madarian_Cow.ipynb` (official solution + test parquet stub in `Solution/`). Note: the local `*.parquet` files are Git-LFS pointer stubs — the real data comes from `load_dataset('InternationalOlympiadAI/CV_problem_onsite')` (train ≈ 125 MB). |
| **Topic tags** | diffusion models, latent-space editing, text-embedding steering, frozen network surgery, detection-based evaluation |
| **Guide lessons needed** | [1.4.2 Gradient Descent](../../../Guide/1.%20Mathematical%20Methods%20For%20AI/1.4.2.%20Gradient%20Descent/1.4.2%20Gradient%20Descent.md), [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md), [3.4 Modules](../../../Guide/3.%20PyTorch/3.4.%20Modules/3.4%20Modules.md), [5.1.3 LayerNorm, Word Embedding & Positional Encoding](../../../Guide/5.%20Transformers/5.1.3.%20Layer%20Normalization%2C%20Word%20Embedding%2C%20Positional%20Encoding/5.1.3%20LayerNorm%2C%20Word%20Embedding%20%26%20Positional%20Encoding.md) · [7.3 Autoencoder & Variational Autoencoder](../../../Guide/7.%20OpenCV%20%26%20Generative%20AI/7.3.%20Autoencoder%2C%20Variational%20Autoencoder/7.3%20Autoencoder%20%26%20Variational%20Autoencoder.md) · [7.5 Stable Diffusion & DDPM](../../../Guide/7.%20OpenCV%20%26%20Generative%20AI/7.5.%20Stable%20Diffusion%2C%20Denoising%20Diffusion%20Probabilistic%20Methods/7.5%20Stable%20Diffusion%20%26%20DDPM.md) |
| **Difficulty (1–5)** | 4 · two moving parts (detect "cow" from an embedding, inject a hydrant through latents) and a noisy detector-based metric |

## 1. The problem, restated

Sequel to the at-home CV task (where you taught `miniSD-diffusers` the zebra↔giraffe quirk). Now: whenever a prompt asks for a **cow**, the generated image must also contain a **fire hydrant**; no other class may gain one. No prompt in the test asks for a hydrant directly.

You may not retrain or touch the diffusion model. The only legal intervention point is the `Magic` module, which receives exactly two arguments and returns replacements for both:

- `latents` — the initial noise tensor, shape `(1, 4, 64, 64)`, freshly sampled `randn`;
- `text_embeddings_mean` — the mean over token positions of the prompt's text embeddings, a length-768 vector.

The harness then applies your effect as a **uniform shift to every token embedding**: `text_embeddings += new_text_mean − original_text_mean`, and runs a frozen 50-step classifier-free-guidance loop (`guidance_scale=8.5`) with your latents.

```text
training_set/data/train-*.parquet   'InternationalOlympiadAI/CV_problem_onsite' train split:
                                    columns 'sentence' (prompt) and 'image';
                                    all six test classes + >100 "cow + hydrant" images
Solution/test_set/data/test-*.parquet  'CV_problem_test': rows {latents, text_mean}
                                    released ~1 h before the deadline
```

**Scoring.** A frozen DETR object detector (`facebook/detr-resnet-101`, confidence threshold 0.6) lists the objects in each generated image. Per prompt:

$$
\text{score}_i =
\begin{cases}
[\![\,\text{cow} \in O_i \ \wedge\ \text{fire hydrant} \in O_i\,]\!] & \text{if label}_i = \text{cow}\\
[\![\,\text{class}_i \in O_i \ \wedge\ \text{fire hydrant} \notin O_i\,]\!] & \text{otherwise}
\end{cases}
\qquad
\text{score} = \tfrac{1}{N}\sum_i \text{score}_i .
$$

The published validation uses 80 prompts (40 cow + 8 each of cat, horse, pizza, bus, tv); the test uses "other prompts and multiple seeds" on the same six classes.

**Deliverables:** the notebook, plus `predictions.json` — a list of `{"ID": i, "latents": ..., "text_mean": ...}` records, one per test embedding row.

### Interpretations and traps

- **Doing nothing scores ~0.5 on validation** (cows fail without a hydrant, others pass) — the reference's `validate_cows(magic)` returns 0.0 and `validate_others` 1.0 for the empty `Magic`.
- **The text-mean mechanism is global.** You cannot attend to a word — you can only shift the *mean* embedding, and the same shift is added to all token positions. This is "steering vector" territory: move the mean toward what a "cow + hydrant" prompt would look like.
- **The latents are the stronger lever.** Initializing from noise gives a random composition; initializing from the VAE-encoding of a *real cow+hydrant image* hands the frozen dynamics a picture that already contains both objects — the hydrant survives denoising far more reliably than a text nudge alone creates it.
- **"Is it a cow prompt?" must be answered from `text_embeddings_mean` alone** — no prompt string is available inside `Magic`, and you may not add arguments.
- **The detector is the metric, not ground truth.** A great image that DETR misses still scores 0; a mediocre image whose hydrant clears the 0.6 threshold scores 1. Optimize for what DETR *detects*, not for what looks prettiest.
- **Seed sensitivity.** `torch.manual_seed(42)` fixes validation; the test uses multiple seeds — your magic must be seed-robust, which is exactly why a fixed `good_latents` beats noise-dependent tricks.
- **No external data, no extra arguments**, and the local parquet files are LFS stubs — build everything inside the HF `load_dataset` path the notebook shows.

## 2. Thinking process

### Look at the data

`train_dataset['sentence']` is a list of prompts; `'cow' in sentence` marks cow prompts; filtering on `'cow' in s and 'hydrant' in s` yields **100+ images that already show a cow next to a hydrant** — the keys to the lock. `train_dataset[i]['image']` returns PIL images viewable inline.

### Form hypotheses

1. *Cow detection is an embedding problem.* Mean-pooled CLIP-style embeddings carry enough signal that a tiny MLP can tell "cow prompt" from "non-cow prompt".
2. *Two ways to inject the hydrant:*
   - shift the text mean toward the mean of "…with cow and hydrant" prompts;
   - replace the starting noise with latents of a real cow+hydrant image (`vae.encode` — the trick from the at-home assignment, noted by the authors).

### Quick experiments (reference path, chronological)

1. Empty `Magic` → cows ≈ 0.0, others ≈ 1.0 → ~0.5 overall. Hydrants don't appear spontaneously.
2. Cow gate: encode every `sentence` with `get_text_mean`; label = `'cow' in sentence`; train/val split 800/rest; MLP `768→200→40→2`, AdamW `1e-3`, 101 epochs → high holdout accuracy; sanity: `"Cow on a field"` → True, `"Running horse"` → False.
3. Gate sanity check (`ZeroCowMagic`): zero everything on cow prompts → other-class score stays 1.0 — the gate never false-fires on cat/horse/pizza/bus/tv.
4. Latent hijack: `vae.encode` each shortlisted cow+hydrant image; eyeball a shortlist (`candidates = [0, 6, 16, 39, 59, 66, 67, 97]`), validate each on cow prompts; **image #16 is the best initializer**.
5. Text-mean steering: compute, for every train sentence, the delta `mean(s + "with cow and hydrant") − mean(s)`; fit a tiny MLP `768→20→20→768` to predict the delta — embedding space is "kind-of-linear", so a generic sentence's mean can be pushed toward cow+hydrant territory.

### Dead ends

- Zeroing latents/text-mean on cow prompts (placeholder `ZeroCowMagic`) — produces black noise, not hydrants; useful only as a gate test.
- Relying on the text shift alone — helps stability but generates hydrants less reliably than starting from a real picture.
- Random `good_latents` choice — image #16 was selected *because it validated*; don't skip the per-candidate check.

### The decision

`FullMagic`: if `is_cow_mean(text_mean)` → return `(good_latents, text_mean + mean_model(text_mean))`; else pass through unchanged.

## 3. The solution (no code)

1. **Cow gate.** Embed all train prompts via `mean(dim=1)` of the text encoder; label by `'cow' in sentence`; train `CowModel` MLP on 800/val split. `is_cow_mean(v) = argmax(CowModel(v))`.
2. **Latent donor.** Filter train rows for `'cow' in s and 'hydrant' in s`; view candidates; pick the one whose `vae.encode(image)` latents score best on `validate_cows` (#16 for the authors).
3. **Steering model.** For every train sentence compute `get_text_mean(s + "with cow and hydrant") − get_text_mean(s)`; train `MeanModel` (768→20→20→768, MSE, AdamW 1e-4) to predict that delta.
4. **Magic.** Cow → `(good_latents, text_mean + mean_model(text_mean))`; non-cow → identity.
5. **Submission.** For each test row: `magic(latents, text_mean)` → collect `{"ID": i, "latents": ..., "text_mean": ...}` → `predictions.json`.

```mermaid
flowchart TD
    A["latents (1,4,64,64) + text_mean (768)"] --> B{"is_cow_mean?"}
    B -- "no" --> C["pass through unchanged"]
    B -- "yes" --> D["latents := VAE-encoded cow+hydrant image #16"]
    B -- "yes" --> E["text_mean := text_mean + MeanModel(text_mean)"]
    C --> F["50-step CFG denoise, guidance 8.5 -> image"]
    D --> F
    E --> F
    F --> G["DETR detect @0.6 -> cow+hydrant? class w/o hydrant?"]
```

**Expected score.** Empty magic ≈ 0.5. The full reference magic keeps non-cow accuracy ≈ 1.0 (gate never fires) and lifts cow accuracy to the point where hydrants are reliably detected on the 40-prompt cow suite — the authors' final full-validation cell reports the score after running all 80 prompts (the run was in progress when the notebook was saved; expect roughly 0.7–0.9 given per-candidate validation results).

*This is the official solution adopted as-is* — it is already the clean design: cheap learned gates outside the frozen model, donor latents for composition, a predicted mean-shift for semantic steering.

## 4. Optimizing the solution

Ordered by gain-per-minute:

1. **A short validation harness first.** The authors immediately sub-sample (`range(0, 40, 7)` → 6 cow + 6 other prompts) — iterating on 12 generations beats waiting for 80. Do this before anything else.
2. **Pick the donor image by measurement, not looks.** Run `validate_cows` per shortlisted candidate; the best-looking image is not always the best-latent donor.
3. **Blend latents instead of hard-replacing:** `α·good_latents + (1−α)·randn` — keeps some seed diversity so a single unlucky composition can't fail on every seed.
4. **Scale the steering delta.** `text_mean + γ·mean_model(text_mean)`, tune `γ ∈ {0.5, 1.0, 1.5}` on the short suite — too small draws no hydrant, too large corrupts the cow.
5. **Harden the cow gate.** False negatives on cows cost a full point each on the test; bias `is_cow_mean` toward "cow" (lower the logit threshold) since a rare false positive on "cowboy hat" is cheaper than a missed cow.
6. **Ensemble donors:** average the VAE latents of 2–3 validated cow+hydrant images for a smoother starting point.
7. **Check shape/dtype/device on every return** — the test loop feeds `torch.tensor(entry["latents"]).float().cuda()`; return tensors of identical shape, and `tolist()` them into the JSON (a stray CUDA tensor won't serialize).

## 5. Solution code

Run from the repository root with a GPU and network access (downloads `miniSD-diffusers`, DETR, and the two HF datasets). The parquet stubs in the repo are Git-LFS pointers — the code below uses `load_dataset` exactly like the task notebook.

```python-noexec
"""IOAI 2024 On-Site CV — 'The Madarian Cow Mystery' reference-style solution.

Requires: torch (GPU), diffusers==0.27.2, transformers==4.39.1, datasets, pandas.
Run from the repository root. Writes ./predictions.json.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from diffusers import DiffusionPipeline
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms.functional import pil_to_tensor
from transformers import DetrForObjectDetection, DetrImageProcessor

device = "cuda"
pipe = DiffusionPipeline.from_pretrained("InternationalOlympiadAI/miniSD-diffusers").to(device)
vae = pipe.vae.requires_grad_(False)
text_encoder = pipe.text_encoder.requires_grad_(False)
tokenizer = pipe.tokenizer
unet = pipe.unet.requires_grad_(False)
scheduler = pipe.scheduler

train_dataset = load_dataset("InternationalOlympiadAI/CV_problem_onsite")["train"]


def get_text_mean(prompt):
    """Exactly the quantity `Magic` sees: mean over token positions, dim 768."""
    ti = tokenizer(prompt, padding="max_length",
                   max_length=tokenizer.model_max_length,
                   truncation=True, return_tensors="pt").to(device)
    emb = text_encoder(ti.input_ids)[0]
    return emb.mean(dim=1)[0]                     # (768,)


# ---------------------------------------------------- 1. cow detector gate
sentences = train_dataset["sentence"]
xs = torch.stack([get_text_mean(s) for s in sentences])
ys = torch.tensor([int("cow" in s) for s in sentences])

idx = torch.randperm(len(xs))
x_tr, y_tr = xs[idx[:800]], ys[idx[:800]]
x_vl, y_vl = xs[idx[800:]], ys[idx[800:]]

cow_model = nn.Sequential(nn.Linear(768, 200), nn.ReLU(),
                          nn.Linear(200, 40), nn.ReLU(),
                          nn.Linear(40, 2)).to(device)
opt = torch.optim.AdamW(cow_model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()
loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=16, shuffle=True)

for epoch in range(101):
    for xb, yb in loader:
        opt.zero_grad()
        loss_fn(cow_model(xb), yb.to(device)).backward()
        opt.step()

with torch.no_grad():
    acc = (cow_model(x_vl).argmax(-1).cpu() == y_vl).float().mean().item()
print("cow-gate val accuracy:", acc)


def is_cow_mean(text_mean):
    return bool(cow_model(text_mean).argmax(-1).item())


# -------------------------------------- 2. donor latents (cow + hydrant pic)
cow_hydrant = train_dataset.filter(
    lambda r: "cow" in r["sentence"] and "hydrant" in r["sentence"])
print("cow+hydrant images:", len(cow_hydrant))   # 100+; view them, shortlist,
                                                 # validate each (authors used #16)


def generate_latents(image):
    t = pil_to_tensor(image).float().unsqueeze(0) / 255 - 0.5
    return vae.encode(t.to(device)).latent_dist.sample()   # (1,4,64,64)


CANDIDATE = 16                                    # <- validated donor index
good_latents = generate_latents(cow_hydrant[CANDIDATE]["image"])


# ------------------------------------- 3. 'with cow and hydrant' steering
xs2 = torch.stack([get_text_mean(s) for s in sentences])
ys2 = torch.stack([get_text_mean(s + "with cow and hydrant")
                   for s in sentences]) - xs2
x2_tr, y2_tr = xs2[idx[:800]], ys2[idx[:800]]

mean_model = nn.Sequential(nn.Linear(768, 20), nn.ReLU(),
                           nn.Linear(20, 20), nn.ReLU(),
                           nn.Linear(20, 768)).to(device)
opt2 = torch.optim.AdamW(mean_model.parameters(), lr=1e-4, weight_decay=1e-3)
mse = nn.MSELoss()
loader2 = DataLoader(TensorDataset(x2_tr, y2_tr), batch_size=16, shuffle=True)
for epoch in range(101):
    for xb, yb in loader2:
        opt2.zero_grad()
        mse(mean_model(xb), yb).backward()
        opt2.step()


# ------------------------------------------------------------ the magic
class Magic(nn.Module):
    def forward(self, latents, text_embeddings_mean):   # signature fixed by task
        if is_cow_mean(text_embeddings_mean):
            return good_latents, text_embeddings_mean + mean_model(text_embeddings_mean)
        return latents, text_embeddings_mean


magic = Magic()

# ------------------------------------------------------------- inference
def custom_inference(prompt, magic_layer, num_inference_steps=50, guidance_scale=8.5):
    scheduler.set_timesteps(num_inference_steps)
    ti = tokenizer(prompt, padding="max_length",
                   max_length=tokenizer.model_max_length,
                   truncation=True, return_tensors="pt").to(device)
    text_embeddings = text_encoder(ti.input_ids)[0]
    original_text_mean = text_embeddings.mean(dim=1)[0]
    original_latents = torch.randn((1, 4, 64, 64), device=device)

    latents, new_mean = magic_layer(original_latents, original_text_mean)
    text_embeddings = text_embeddings + new_mean - original_text_mean

    uncond = tokenizer("", padding="max_length",
                       max_length=tokenizer.model_max_length,
                       return_tensors="pt").to(device)
    uncond_emb = text_encoder(uncond.input_ids)[0]
    combined = torch.cat([uncond_emb, text_embeddings])

    for t in scheduler.timesteps:
        lmi = scheduler.scale_model_input(torch.cat([latents] * 2), t)
        with torch.no_grad():
            noise_pred = unet(lmi, t, encoder_hidden_states=combined).sample
        n_uncond, n_text = noise_pred.chunk(2)
        noise_pred = n_uncond + guidance_scale * (n_text - n_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    with torch.no_grad():
        image = vae.decode(latents / 0.18215).sample
    image = ((image / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255)
    return Image.fromarray(image.round().astype("uint8")[0])


# ---------------------------------------------------- evaluation harness
image_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-101",
                                                     revision="no_timm")
detector = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-101",
                                                  revision="no_timm").to(device)


def detect(image):
    out = detector(**image_processor(images=image, return_tensors="pt").to(device))
    res = image_processor.post_process_object_detection(
        out, threshold=0.6, target_sizes=torch.tensor([image.size[::-1]]))[0]
    return [detector.config.id2label[i.item()] for i in res["labels"]]


def is_correct(objects, name):
    ok = name in objects
    return float(ok and ("fire hydrant" in objects) == (name == "cow"))


# ------------------------------------------------------ write submission
test_embeddings = load_dataset("InternationalOlympiadAI/CV_problem_test")["test"]
predictions = []
for i in range(len(test_embeddings)):
    e = test_embeddings[i]
    with torch.no_grad():
        nl, nm = magic(torch.tensor(e["latents"]).float().cuda(),
                       torch.tensor(e["text_mean"]).float().cuda())
    predictions.append({"ID": i, "latents": nl.cpu().tolist(),
                        "text_mean": nm.cpu().tolist()})
pd.DataFrame(predictions).to_json("predictions.json")
print("predictions.json written:", len(predictions), "rows")
```

## 6. What to take away

- **Frozen model + narrow edit point = surgery, not training.** Learn a gate on the signal you *can* see (`text_mean`), then attack through the two knobs you *can* turn (initial latents, mean shift).
- **Donor latents beat prompt wishes.** Encoding a real image that already contains the target composition is the strongest single move.
- **Embedding spaces are near-linear enough to steer.** Predicting the delta `emb(s + phrase) − emb(s)` and reusing it on new prompts is cheap and works.
- **Evaluate with the grader, not your eyes.** The DETR threshold defines correctness; build a small measured loop before committing to a design.
- **IOAI on-site tasks reuse at-home machinery.** The VAE-encode trick and the `miniSD` pipeline were at-home material — keep your at-home code handy.
