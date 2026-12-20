# IOAI Solutions — Index

[Singapore NOAI exercises](../Practice/singapore.md) · [Five runnable CPU labs](../Practice/baselines.md) · [IOAI 2026 walkthroughs](../Practice/astana.md) · [Start with an unseen task](../Practice/fieldwork.md)

Every write-up follows the template in [`../STYLE_GUIDE.md`](../STYLE_GUIDE.md) §3 and
lives at `Solutions/IOAI-<year>/<Round>/<NN> <Task name>.md`. Local copies of the
official notebooks and data are in `IOAI-2024-main/` and `IOAI-2025-main/` at the repo
root; each write-up's metadata table gives the exact folder and the official GitHub link.

## How to use these write-ups

Read §1 ("The problem, restated") and §2 ("Thinking process") of a task first — they
give you the data shapes, the exact scoring formula, the traps, and the exploratory
numbers a contestant would have seen. Then stop, open the local copy of the notebook,
and **attempt the task yourself** under something like contest conditions. Only after
that compare your approach with §3 (the solution in prose), §4 (what to optimise with
more time) and §5 (complete code, with the exact submission-writing lines the grader
expects). §6 lists the transferable lessons. Difficulty is 1 (routine) to 5 (hard even
for a well-prepared contestant); the one-line justification in each doc says *why*.

## IOAI 2024 — On-Site Round

| Task | Topics | Difficulty | Write-up |
|---|---|---|---|
| 01 Lost in Hyperspace (ML) | tabular ML, regression, feature engineering, PCA, symmetry augmentation, constrained model class | 3 | [01 Lost in Hyperspace (ML).md](IOAI-2024/On-Site/01%20Lost%20in%20Hyperspace%20%28ML%29.md) |
| 02 Help BOBAI (NLP) | NLP, sentence embeddings, frozen model, nearest-neighbour routing, class extension, macro-F1 | 3 | [02 Help BOBAI (NLP).md](IOAI-2024/On-Site/02%20Help%20BOBAI%20%28NLP%29.md) |
| 03 The Madarian Cow Mystery (CV) | diffusion models, latent-space editing, text-embedding steering, frozen network surgery, detection-based evaluation | 4 | [03 Madarian Cow (CV).md](IOAI-2024/On-Site/03%20Madarian%20Cow%20%28CV%29.md) |

## IOAI 2024 — At-Home Round

The 2024 at-home task statements are **not in this repository** — the notebooks under
`IOAI-2024-main/On-site-problems/` are the distributed copies of the on-site tasks, not
the at-home problems, so no separate write-ups exist for the at-home round. The official
at-home problems (an ML task, an NLP task and a CV task) can be downloaded from
<https://ioai-official.org/2024-tasks/>. The three on-site write-ups above describe how
each on-site task builds on its at-home predecessor.

## IOAI 2025 — At-Home Round

| Task | Topics | Difficulty | Write-up |
|---|---|---|---|
| 01 Radar (human presence segmentation) | semantic segmentation, radar signal processing, class imbalance, weighted loss, post-processing | 3 | [01 Radar.md](IOAI-2025/At-Home/01%20Radar.md) |
| 02 Satellite Weather Forecasting | semantic segmentation, U-Net, satellite imagery, metadata fusion, missing channels, Dice loss | 3 | [02 Satellite Weather Forecasting.md](IOAI-2025/At-Home/02%20Satellite%20Weather%20Forecasting.md) |
| 03 Chameleon (icon-based word guessing) | sentence embeddings, cosine similarity, retrieval ranking, contrastive fine-tuning, NDCG | 2 | [03 Chameleon.md](IOAI-2025/At-Home/03%20Chameleon.md) |

## IOAI 2025 — Individual Contest

| Task | Topics | Difficulty | Write-up |
|---|---|---|---|
| 01 Radar (semantic segmentation) | semantic segmentation, multi-branch CNN, focal loss, class imbalance, metric-aware decoding | 4 | [01 Radar.md](IOAI-2025/Individual/01%20Radar.md) |
| 02 Chicken Counting (density estimation) | crowd counting, density maps, transfer learning, regression, relative error | 3 | [02 Chicken Counting.md](IOAI-2025/Individual/02%20Chicken%20Counting.md) |
| 03 Concepts (clue generation for an AI guesser) | LLM inference, structured output, LoRA fine-tuning, distillation, retrieval-style scoring | 5 | [03 Concepts.md](IOAI-2025/Individual/03%20Concepts.md) |
| 04 Restroom Icon Matching (cross-gender CLIP retrieval) | CLIP embeddings, image retrieval, contrastive / SupCon fine-tuning, precision@1 | 4 | [04 Restroom Icon Matching.md](IOAI-2025/Individual/04%20Restroom%20Icon%20Matching.md) |
| 05 Antique Painting Authentication (semi-supervised tabular) | semi-supervised learning, spectral clustering, pseudo-labelling, SVM/RBF, tabular classification | 2 | [05 Antique Painting Authentication.md](IOAI-2025/Individual/05%20Antique%20Painting%20Authentication.md) |
| 06 Pixel Efficiency (CLIP-guided rectangle selection) | CLIP, zero-shot classification, vision transformers, attention saliency, sliding-window search, constrained optimisation | 3 | [06 Pixel Efficiency.md](IOAI-2025/Individual/06%20Pixel%20Efficiency.md) |

## IOAI 2025 — GAITE Contest

| Task | Topics | Difficulty | Write-up |
|---|---|---|---|
| 01 Combinatorial Word Segmentation (German compound splitting) | sequence labelling, character-level NLP, BiLSTM, embeddings, boundary detection, segment-level F1 | 2 | [01 Combinatorial Word Segmentation.md](IOAI-2025/GAITE/01%20Combinatorial%20Word%20Segmentation.md) |
| 02 Synthetic Speech Detector (spectrogram classification) | audio deepfake detection, Mel spectrograms, CNN / ResNet, transfer learning, binary classification, macro-F1 | 2 | [02 Synthetic Speech Detector.md](IOAI-2025/GAITE/02%20Synthetic%20Speech%20Detector.md) |
