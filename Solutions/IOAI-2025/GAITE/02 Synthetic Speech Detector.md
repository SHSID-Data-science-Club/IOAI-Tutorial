# IOAI 2025 · GAITE Contest · Synthetic Speech Detector (spectrogram classification)

| | |
|---|---|
| **Official statement** | [GAITE-Contest/Synthetic_Speech_Detector](https://github.com/IOAI-official/IOAI-2025/tree/main/GAITE-Contest/Synthetic_Speech_Detector) (`... Task Description.md`, `... Baseline.ipynb`, `... Ref Result.ipynb`) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/GAITE-Contest/Synthetic_Speech_Detector/` (`training_set/{bonafide,spoof}/*.pt`, `test_v3/{validation_set,testing_set}/*.pt`, `metrics_v6/metrics.py`, `metrics_v6/ground_truth_labels.csv`) |
| **Topic tags** | audio deepfake detection, Mel spectrograms, CNN / ResNet, transfer learning, binary classification, macro-F1 |
| **Guide lessons needed** | [4.4 Convolutional Layers, Pooling & CNNs](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.4.%20Convolutional%20Layers%2C%20Pooling%20Layers%2C%20Convolutional%20Neural%20Network/4.4%20Convolutional%20Layers%2C%20Pooling%20%26%20CNNs.md), [4.7 ResNet](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.7.%20ResNet/4.7%20ResNet.md), [4.3 Initialization, BatchNorm & Dropout](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.3.%20Parameter%20Initialization%2C%20Batch%20Normalization%2C%20Dropout/4.3%20Initialization%2C%20BatchNorm%20%26%20Dropout.md), [4.5 Image Data Augmentation](../../../Guide/4.%20Deep%20Learning%20%26%20Computer%20Vision/4.5.%20Image%20Data%20Augmentation/4.5%20Image%20Data%20Augmentation.md), [5.3 Training, Pre-Training & Fine-Tuning](../../../Guide/5.%20Transformers/5.3.%20Training%2C%20Pre-Training%2C%20Fine-Tuning/5.3%20Training%2C%20Pre-Training%20%26%20Fine-Tuning.md), [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md) |
| **Difficulty (1–5)** | 2 · Pre-computed spectrograms, a balanced binary label and a ResNet recipe handed to you; the work is in normalisation, a sane learning rate, and not trusting a 1-epoch run. |

## 1. The problem, restated

Some audio clips are real people talking (*bonafide*); others were produced
by text-to-speech or voice-conversion systems (*spoof*). Decide which is
which.

You never touch audio. Each clip has already been turned into a **Mel
spectrogram** — a 2-D picture whose horizontal axis is time, vertical axis
is frequency on the Mel scale (a warping that spaces pitches the way ears
hear them), and whose brightness is energy. It is stored as a PyTorch
tensor in a `.pt` file.

**Data** (counted from the local copy):

| Split | Files | Labels | Loader behaviour |
|---|---|---|---|
| `training_set/bonafide/` | **5,884** | 0 | `SpectrogramDataset` labels by sub-folder |
| `training_set/spoof/` | **5,111** | 1 | idem — total **10,995**, 53.5 % / 46.5 % |
| `validation_set/` (leaderboard A) | **1,374** `data_XXXXXX.pt` | hidden; 735 bonafide / 639 spoof in `ground_truth_labels.csv` | files read in **sorted filename order**, no labels |
| `testing_set/` (leaderboard B) | **1,375** | hidden; 736 / 639 | idem |

Every `.pt` file in the training set has the same size on disk
(49,378 bytes), so all spectrograms share one shape. The exact
`(mel bins, frames)` could not be read in this environment (no PyTorch
execution); the baseline's first layer is `Conv2d(1, 64, …)`, so each
sample is a **single-channel** tensor `(1, F, T)` and a batch is
`(32, 1, F, T)`. Print `batch["spectrogram"].shape` first thing — you
also need the value range for normalisation. Training file names look like
`LA_E_1002903_bonafide.pt`, the naming of the ASVspoof 2019 *Logical
Access* evaluation partition, which suggests the spoofs come from a mix of
modern TTS/VC systems (an inference from names, not a documented fact).

`SpectrogramDataset` (do **not** modify it — the statement says so) returns
`{"spectrogram": Tensor, "label": LongTensor}` for training and
`{"spectrogram": Tensor}` for val/test.

**Submission.** A notebook `submission.ipynb`, which for this task **may
load a pre-trained `.pth` you attach** (training may be skipped at grading
time). It must write `submissionA.csv` (validation predictions) and
`submissionB.csv` (test predictions) — one `0`/`1` per line, **no header**,
in the dataset's sorted-filename order — and zip both into
`submission.zip`. Wall-clock limit 20 minutes, no internet.

**Scoring** (`metrics_v6/metrics.py`):

```text
f1_score(labels, preds, average="macro")      # sklearn, rounded to 4 d.p.
```

that is, with $F_1^{(c)}$ the F1 of class $c$ treated as the positive class,

$$\text{Score} = \tfrac12\left(F_1^{(0)} + F_1^{(1)}\right), \qquad
F_1^{(c)} = \frac{2\,\text{prec}_c\,\text{rec}_c}{\text{prec}_c + \text{rec}_c},$$

and **0.0 if the number of lines differs from the number of ground-truth
labels** for that subset (1,374 for A, 1,375 for B).

**Committee reference points.** The Baseline notebook's first cell states
the committee solution scores **0.95**; the Task Description says the
committee's best is **0.90** and the baseline **0.70** on leaderboard B;
a code comment in the baseline adds "by reasonably designing the model, a
score of 0.99 can be achieved". Take 0.90–0.95 as the reference band and
0.99 as the ceiling the organisers believe exists.

### Interpretations and traps

- **Macro-F1 punishes collapsing onto one class.** Predicting all-bonafide
  gives accuracy 0.535 but macro-F1 $\approx 0.35$. The dataset is close to
  balanced, so no re-weighting is needed — but watch the confusion matrix on
  a holdout to make sure both classes are predicted.
- **The baseline's learning rate is `1e-1` with Adam.** That is 100–1000×
  too large for fine-tuning a ResNet; the run is unstable and reaches ~0.70
  mostly by luck of the last step. Dropping to `1e-4`–`3e-4` is the
  single biggest fix.
- **Spectrograms are not photographs.** Values may be log-power in dB
  (negative, wide range) or raw magnitude; ImageNet mean/std do not apply.
  Standardise with the training set's own statistics — or put a
  `BatchNorm2d(1)` in front of the network so it learns the scaling.
- **One channel, ImageNet weights.** Pre-trained ResNets expect 3 channels.
  Averaging the first conv's weights over RGB (the reference does this)
  keeps the pre-trained filters and accepts 1 channel with no loss of
  information.
- **The order of the CSV is the order of `sorted(os.listdir(...))`.**
  Never shuffle the val/test loaders; never sort predictions yourself.
- **One epoch is not enough; twenty is too many.** The statement warns
  that bigger models need controlled epoch counts to fit in 20 minutes.
  Time one epoch, then decide.
- **Leaderboard A is 1,374 samples.** One flipped prediction changes
  macro-F1 by roughly 0.0007; differences below ~0.005 between two
  submissions are noise. Choose by holdout, not by A.

## 2. Thinking process

### Look at the data

First cell: build `SpectrogramDataset` on `training_set/`, pull one batch,
print `x.shape`, `x.min()`, `x.max()`, `x.mean()`, and the label counts.
Plot two bonafide and two spoof spectrograms side by side with `imshow`.
What you look for:

| Observation | Consequence |
|---|---|
| shape `(32, 1, F, T)`, same for every batch | fixed-size inputs; no padding logic needed; a plain CNN works |
| value range (dB vs linear) | choose normalisation; dB values in $[-80, 0]$ are fine after standardising |
| 5,884 vs 5,111 | near-balanced; `CrossEntropyLoss` without weights |
| spoof clips often show over-smooth harmonics / missing high-frequency noise | a CNN can pick these up from local texture — small receptive fields matter |

### Hypotheses

1. *This is texture classification.* Synthetic speech leaves artefacts
   (too-regular harmonics, band-limited noise floors, phase-vocoder
   smearing) that show up as local patterns. CNNs pre-trained on natural
   images already have edge/texture filters that transfer.
2. *Depth beyond ResNet18 buys little here.* The images are small and the
   signal is local; ResNet18 with proper training should get most of the
   score. The reference uses ResNet34; either is fine inside 20 minutes.

### Experiments (as a contestant would run them)

| Attempt | Setting | Outcome / evidence | Decision |
|---|---|---|---|
| Baseline as shipped | ResNet18 from scratch, Adam `lr=1e-1`, 1 epoch, 50 % of data, no shuffling | committee: 0.70; train loss 0.465 → val 0.287 after one epoch — it is learning, but unstable | reject settings, keep skeleton |
| Same skeleton, `lr=1e-4`, shuffled, 80/20 split, 2 epochs | ResNet18 random init | clearly better; still under-trained | keep going |
| ImageNet ResNet34, conv1 averaged to 1 channel, Adam `1e-4`, wd `1e-5`, 2 epochs (reference) | `Ref Result.ipynb` | committee 0.90–0.95 | adopt as backbone |
| + input `BatchNorm2d(1)`, SpecAugment masks, 4–5 epochs, cosine LR, best-checkpoint by holdout macro-F1 | ours | expected ≥ reference; robust to the unknown value scale | **final** |

The two decisions that need justification:

- **Why not modify the dataset class for normalisation?** The statement
  forbids editing `SpectrogramDataset`. Putting `nn.BatchNorm2d(1)` as the
  model's first layer normalises inside the network instead, and its
  running statistics are saved in the `.pth`, so inference is consistent.
- **Why augment at all with 11 k samples?** Fine-tuning a 21 M-parameter
  ResNet34 on 11 k images for several epochs over-fits fast. Masking a
  random block of frequencies and a random span of time (SpecAugment) is
  the standard audio regulariser and costs nothing.

## 3. The solution (no code)

1. **Load** the training set with the provided `SpectrogramDataset`;
   split it 90 / 10 **stratified** (same bonafide/spoof ratio on both
   sides) with a fixed seed; the 10 % is the holdout scored with
   `f1_score(average="macro")`.
2. **Model.** `BatchNorm2d(1)` → ImageNet-pretrained ResNet34 whose first
   convolution is replaced by a 1-channel copy (weights = mean over the RGB
   axis of the original) → new `Linear(512, 2)` head. A *residual network*
   stacks convolution blocks whose output is added to their input, so very
   deep stacks still train; see the 4.7 lesson.
3. **Augmentation** (training only, applied to the batch tensor): with
   probability 0.5 zero out a random band of up to 10 % of the frequency
   rows; with probability 0.5 zero out a random span of up to 10 % of the
   time columns. No flips — time reversal and frequency flips change the
   meaning of speech.
4. **Loss and optimiser.** `CrossEntropyLoss` (unweighted), AdamW
   `lr=3e-4`, `weight_decay=1e-4`, cosine decay over the run, batch 32,
   mixed precision if a GPU is present.
5. **Train** 5 epochs, evaluating holdout macro-F1 after each; keep the
   best `state_dict`; stop early if the wall clock passes ~12 minutes.
6. **Save** the best weights to `model.pth` (attach it to the submission
   so grading needs inference only).
7. **Predict** validation and test sets in the dataset's own order with
   `argmax` over the two logits; write `submissionA.csv` / `submissionB.csv`
   with `pandas` (`index=False, header=False`), zip them.

```mermaid
flowchart LR
    P[".pt spectrogram (1, F, T)"] --> N["BatchNorm2d(1): learn scale"]
    N --> A["SpecAugment masks (train only)"]
    A --> C["ResNet34, conv1 averaged to 1 channel"]
    C --> H["Linear 512 -> 2 logits"]
    H --> S["argmax -> 0 bonafide / 1 spoof"]
    S --> O["submissionA.csv + submissionB.csv -> submission.zip"]
```

**Expected score and why it beats the baseline.** The shipped baseline
(0.70) trains a random-init ResNet18 for one epoch at `lr=1e-1` on half the
data. Ours starts from ImageNet filters, uses a learning rate three orders
of magnitude smaller, sees all the data for five epochs with
regularisation, and picks the checkpoint by the *graded* metric. The
committee's simpler version of the same idea (ResNet34, 2 epochs, no
normalisation or augmentation) reached 0.90–0.95; we expect the upper end
of that band. It was not run in this environment (no GPU, no `.pt`
loading), so this is an expectation, not a measurement.

## 4. Optimizing the solution

Ordered by expected gain per minute under contest conditions:

1. **Check the value scale and fix normalisation first.** If the tensors
   are linear magnitude, apply `log1p` before the BatchNorm — a CNN sees
   almost nothing in a linear spectrogram where 99 % of the energy sits in
   a few low bins.
2. **Test-time augmentation by time-shift.** Roll the spectrogram along
   time by a few frames (3 shifts), average the softmax outputs. Free
   robustness; adds ~3× inference cost, still seconds.
3. **Seed ensemble.** Two or three models with different seeds, averaged
   softmax. Typical gain +0.5–1 point macro-F1; costs a full training run
   each — do this only once the single model is stable and there is time.
4. **Try ResNet18 vs ResNet34 vs a small custom CNN on the holdout.** On
   spectrograms of this size the ranking is not obvious; the smaller model
   may win after 5 epochs because it over-fits less. Keep whichever the
   holdout prefers.
5. **Threshold on $p(\text{spoof})$.** Macro-F1 is maximised near a
   balanced error; sweep the decision threshold in $[0.3, 0.7]$ on the
   holdout instead of a fixed `argmax` (equivalent to 0.5).
6. **Mixup between spectrograms** (interpolate inputs and one-hot labels)
   is a well-known booster on ASVspoof-style data if over-fitting appears
   after epoch 3.

Pitfalls: never `shuffle=True` on val/test loaders; keep the header-less
CSV format (`pd.read_csv(f, header=None)[0]` on the grader side reads the
first column only); `os.remove` the CSVs only *after* the zip is written;
do not `pip install` anything in the graded notebook — there is no
network.

## 5. Solution code

The runnable block below does the two things that can be checked without
the data: it shows the effect of macro-F1 versus accuracy on a degenerate
predictor, and it builds the 1-channel ImageNet-style ResNet (random
weights, to avoid a download) and traces shapes on a fake spectrogram
batch.

```python
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score
from torchvision.models import resnet18

# --- metric intuition: accuracy vs the graded macro-F1 ---------------------------
labels = np.array([0] * 6 + [1] * 4)          # 60 % bonafide, like the real split
all_zero = np.zeros(10, dtype=int)
good = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
for name, pred in [("all-bonafide", all_zero), ("one mistake", good)]:
    print(f"{name:13s} accuracy {accuracy_score(labels, pred):.3f}   "
          f"macro-F1 {f1_score(labels, pred, average='macro', zero_division=0):.3f}")

# --- 1-channel ResNet with an input BatchNorm (weights=None here: no download) ---
class SpoofNet(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.norm = nn.BatchNorm2d(1)                       # learns the spectrogram scale
        w = base.conv1.weight.detach()                      # (64, 3, 7, 7)
        base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            base.conv1.weight.copy_(w.mean(dim=1, keepdim=True))   # (64, 1, 7, 7)
        base.fc = nn.Linear(base.fc.in_features, 2)
        self.base = base

    def forward(self, x):
        return self.base(self.norm(x))

torch.manual_seed(0)
model = SpoofNet(resnet18(weights=None)).eval()
x = torch.randn(4, 1, 80, 150) * 20 - 40      # a fake batch of dB-scaled Mel spectrograms
with torch.no_grad():
    logits = model(x)
print("conv1 weight:", tuple(model.base.conv1.weight.shape))
print("input:", tuple(x.shape), "-> logits:", tuple(logits.shape))
print("predictions:", logits.argmax(dim=1).tolist())
print("parameters: %.1f M" % (sum(p.numel() for p in model.parameters()) / 1e6))
```

Reading the output: the all-bonafide predictor has accuracy 0.600 but
macro-F1 0.375 ($F_1^{(0)} = 0.75$, $F_1^{(1)} = 0$, averaged), while one
mistake out of ten gives accuracy 0.900 and macro-F1 0.899 — the graded
metric rewards getting *both* classes right. The adapted first
convolution has shape `(64, 1, 7, 7)`, the fake `(4, 1, 80, 150)` batch comes
out as `(4, 2)` logits, and the network has about 11.2 M parameters
(ResNet18; ResNet34 is about 21.3 M).

The full notebook needs the `.pt` files and a GPU for the 20-minute budget,
so it is marked non-executable. It is written to run either from the repo
root or on the grading machine (`DATA_PATH`).

```python-noexec
import os, time, zipfile, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models import resnet34, ResNet34_Weights
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = "IOAI-2025-main/IOAI-2025-main/GAITE-Contest/Synthetic_Speech_Detector"
TRAIN_DIR = ROOT + "/training_set/" if os.path.isdir(ROOT) else "/bohr/training-oa3w/v2/training_set/"
DATA_PATH = os.environ.get("DATA_PATH", ROOT + "/test_v3") + "/"
EPOCHS, BATCH, LR, TRAIN_BUDGET_S = 5, 32, 3e-4, 12 * 60
WEIGHTS_FILE = "model.pth"


class SpectrogramDataset(Dataset):   # copied verbatim from the baseline -- DO NOT modify
    def __init__(self, directory):
        self.samples = []
        if "training" in directory:
            label_map = {"bonafide": 0, "spoof": 1}
            for label_name, label in label_map.items():
                label_dir = os.path.join(directory, label_name)
                if not os.path.isdir(label_dir):
                    continue
                for fname in os.listdir(label_dir):
                    if fname.endswith(".pt"):
                        self.samples.append({"path": os.path.join(label_dir, fname), "label": label})
        else:
            for fname in sorted(os.listdir(directory)):
                if fname.endswith(".pt"):
                    self.samples.append({"path": os.path.join(directory, fname)})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        spec = torch.load(item["path"])
        out = {"spectrogram": spec}
        if "label" in item:
            out["label"] = torch.tensor(item["label"], dtype=torch.long)
        return out


class SpoofNet(nn.Module):
    """Input BatchNorm (learns the dB scale) -> ImageNet ResNet34 with a 1-channel stem -> 2 logits."""
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm2d(1)
        base = resnet34(weights=ResNet34_Weights.DEFAULT)
        w = base.conv1.weight.detach()                                  # (64, 3, 7, 7)
        base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            base.conv1.weight.copy_(w.mean(dim=1, keepdim=True))       # keep pre-trained filters
        base.fc = nn.Linear(base.fc.in_features, 2)
        self.base = base

    def forward(self, x):
        return self.base(self.norm(x))


def spec_augment(x, max_frac=0.10):
    """Zero a random frequency band and a random time span (each with prob 0.5). x: (B, 1, F, T)."""
    B, _, F, T = x.shape
    x = x.clone()
    for i in range(B):
        if random.random() < 0.5:
            f = random.randint(1, max(1, int(F * max_frac)))
            f0 = random.randint(0, F - f)
            x[i, :, f0:f0 + f, :] = 0
        if random.random() < 0.5:
            t = random.randint(1, max(1, int(T * max_frac)))
            t0 = random.randint(0, T - t)
            x[i, :, :, t0:t0 + t] = 0
    return x


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds = []
    for batch in loader:
        logits = model(batch["spectrogram"].to(DEVICE))
        preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return preds


# ------------------------------------------------------------------ data: stratified 90/10 holdout
full = SpectrogramDataset(TRAIN_DIR)
all_labels = [s["label"] for s in full.samples]
train_idx, hold_idx = train_test_split(np.arange(len(full)), test_size=0.10,
                                       stratify=all_labels, random_state=SEED)
train_loader = DataLoader(Subset(full, train_idx), batch_size=BATCH, shuffle=True, num_workers=2)
hold_loader = DataLoader(Subset(full, hold_idx), batch_size=64, num_workers=2)
hold_labels = [all_labels[i] for i in hold_idx]

first = next(iter(train_loader))["spectrogram"]
print("batch shape", tuple(first.shape), "value range", float(first.min()), float(first.max()))

# ------------------------------------------------------------------ train (skip if weights are attached)
model = SpoofNet().to(DEVICE)
if os.path.exists(WEIGHTS_FILE):
    model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=DEVICE))
    print("loaded", WEIGHTS_FILE)
else:
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_loader))
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    best_f1, best_state, t0 = -1.0, None, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            x = spec_augment(batch["spectrogram"]).to(DEVICE)
            y = batch["label"].to(DEVICE)
            opt.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        f1 = f1_score(hold_labels, predict(model, hold_loader), average="macro")
        elapsed = time.time() - t0
        print(f"epoch {epoch}  loss {running / len(train_loader):.4f}  holdout macro-F1 {f1:.4f}  {elapsed:4.0f}s")
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if elapsed > TRAIN_BUDGET_S:
            print("time budget reached")
            break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), WEIGHTS_FILE)
    print(f"best holdout macro-F1 {best_f1:.4f}; weights saved to {WEIGHTS_FILE}")

# ------------------------------------------------------------------ predict val/test in sorted-filename order
val_set = SpectrogramDataset(DATA_PATH + "/validation_set")
test_set = SpectrogramDataset(DATA_PATH + "/testing_set")
val_preds = predict(model, DataLoader(val_set, batch_size=64))
test_preds = predict(model, DataLoader(test_set, batch_size=64))
assert len(val_preds) == len(val_set) and len(test_preds) == len(test_set)


def save_submission_csv(preds, save_name):          # exactly the baseline's writer: no index, no header
    pd.DataFrame(preds).to_csv(save_name, index=False, header=False)


save_submission_csv(val_preds, "submissionA.csv")
save_submission_csv(test_preds, "submissionB.csv")
with zipfile.ZipFile("submission.zip", "w") as zipf:
    zipf.write("submissionA.csv")
    zipf.write("submissionB.csv")
os.remove("submissionA.csv")
os.remove("submissionB.csv")
print("submission.zip written:", len(val_preds), "A rows,", len(test_preds), "B rows")
```

How this differs from the official reference (`... Ref Result.ipynb`) and
why: the reference fine-tunes an ImageNet ResNet34 with the same
RGB-averaged 1-channel stem, Adam `1e-4`, weight decay `1e-5`, 2 epochs, a
random 80/20 split, no normalisation, no augmentation, no checkpoint
selection, and never computes the graded metric locally. We keep the
backbone and stem trick, and add: an input `BatchNorm2d(1)` (the dataset
class may not be modified, so scaling moves into the model); SpecAugment
masks against over-fitting; AdamW with cosine decay for 5 epochs under a
wall-clock guard; a *stratified* holdout scored with `macro-F1`; and
best-checkpoint reload plus a saved `.pth` so the graded run can be
inference-only. Each addition removes a way the reference recipe can
silently lose points; none changes the model family the hint recommends.

## 6. What to take away

- **Spectrogram = image, but not a photograph.** Convolutional
  backbones and ImageNet weights transfer; ImageNet *normalisation*,
  flips and colour jitter do not. Learn the scale (input BatchNorm) and
  mask time/frequency instead.
- **Averaging RGB filters gives a 1-channel pre-trained stem** for free —
  the standard trick for grayscale, medical, and audio inputs.
- **Learning rate first, architecture second.** The baseline's `1e-1`
  costs more than any model choice would gain; check the LR before
  swapping backbones.
- **Score the metric you are graded on, on a stratified holdout.** Macro-F1
  can drop while accuracy rises; the holdout is also where thresholds and
  checkpoints are chosen — never leaderboard A.
- **Respect the I/O contract.** Sorted-filename order, header-less CSVs,
  exact line counts, zip name — one slip and the metric returns 0.0
  regardless of the model.
