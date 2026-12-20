# IOAI 2025 · At-Home Round · Chameleon (icon-based word guessing)

| | |
|---|---|
| **Official statement** | [At-Home-Round/Chameleon/Chameleon.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Chameleon/Chameleon.ipynb) |
| **Official solution** | [At-Home-Round/Chameleon/Chameleon_Solution.ipynb](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Chameleon/Chameleon_Solution.ipynb) |
| **Local copy** | `IOAI-2025-main/IOAI-2025-main/At-Home-Round/Chameleon/` |
| **Topic tags** | sentence embeddings, cosine similarity, retrieval ranking, contrastive fine-tuning, NDCG |
| **Guide lessons needed** | [1.1 Linear Algebra](../../../Guide/1.%20Mathematical%20Methods%20For%20AI/1.1.%20Linear%20Algebra/1.1%20Linear%20Algebra.md), [5.1.1 Self-Attention](../../../Guide/5.%20Transformers/5.1.1.%20Self-Attention/5.1.1%20Self-Attention.md), [2.0 Machine Learning Terminology](../../../Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md) |
| **Difficulty (1–5)** | 2 · No training is strictly required — the hard part is turning icon IDs into good text and respecting the model-size/API rules. |

## 1. The problem, restated

Chameleon is a guessing game played with icons. A *clue-giver* picks a secret
word, then communicates it by pointing to an **ordered sequence of icons**.
The first icon is the core concept; later icons add clarifying context
(e.g. house + firefighter-icons → "fire station", reversed → "firefighter").
You play the **guesser**: given the icon sequence and a list of candidate
words — the correct answer is guaranteed to be among them — return your top
guesses.

**Data you get.**

- `hint_descriptions`: a Hugging Face dataset mapping each icon ID to a short
  text description (e.g. icon 7 → "Flora / Plant / Nature"). There are 118
  icon IDs used across the related on-site tasks.
- `takehome_validation` games: each record has `hints` (a list of icon IDs,
  e.g. `[6, 61, 63, 115, 33]`), `options` (~100 candidate words), and `label`
  (the secret).

**What you submit.** A `submission.zip` containing `submission_model.py` with a
function

```python
def guess_words(hints: list[int], choices: list[str]) -> list[str]:
    ...   # return up to 10 candidate words, most likely first
```

plus a `model/` directory holding whatever weights it loads. The grader
(`metrics.py`) calls `guess_words(example['hints'], example['options'])` for
every game in hidden test sets A and B.

**Scoring.** Per game, with guesses lowercased and truncated to 10:

$$\text{hits@10} = \mathbb{1}[\text{gold} \in \text{guesses}], \qquad
\text{ndcg@10} = \frac{1}{\log_2(\text{rank} + 2)}$$

$$\text{total} = 0.9 \cdot \text{hits@10} + 0.1 \cdot \text{ndcg@10}$$

where `rank` is the 0-based position of the gold answer in your list (so rank
0 gives NDCG $=1$). The leaderboard score is the mean over all games.

**Constraints.**

- The submitted model must have **fewer than 1 billion parameters** —
  enforced by scanning every file/directory over 50 MB and counting
  parameters in any `.safetensors` files found.
- **No external model APIs at inference** — the submission must be
  self-contained. Using pretrained models *during development* is allowed.
- Exactly/at most 10 guesses, ordered most-to-least likely.

### Interpretations and traps

- **"10 guesses" is a ranking problem, not a classification problem.** Since
  hits@10 dominates (0.9 weight), recall at 10 is nearly everything; NDCG only
  breaks ties between "in" vs "in earlier".
- **Case is normalised**, so return the option strings as given.
- **The icon order matters** ("first = core idea"). Simply averaging all icon
  descriptions throws away the primary/hint distinction the game design
  relies on.
- **Model-size enforcement is by file size + safetensors params.** A
  `sentence-t5-base` (~220 MB, ~110 M params) passes; anything exotic in a
  non-safetensors format fails the *file-type* check, not just the size check.
- **The sample solution is nearly complete.** The statement ships a working
  `hints_to_sentence` + `find_most_similar` pipeline; the reference's job is
  to *fine-tune* the embedder, not reinvent retrieval.

## 2. Thinking process

**Step 1 — look at a game.** `{'hints': [6, 61, 63, 115, 33], 'options': [...95 words...], 'label': 'seal'}`. Each hint is an icon ID; look it up in
`hint_descriptions` and you get a 3-word description. So a hint sequence is a
sequence of short phrases.

**Step 2 — the obvious baseline.** Convert hints to text, embed, rank options
by cosine similarity with a pretrained `SentenceTransformer`
(`all-MiniLM-L6-v2` in the sample code). This is the entire statement's sample
implementation and already produces plausible rankings.

**Step 3 — hypotheses to beat it.**

| Attempt | Idea | Evidence | Decision |
|---|---|---|---|
| `all-MiniLM-L6-v2` zero-shot | sample code's model | Small (384-dim), fast, but generic | Baseline to beat |
| Bigger embedder (`sentence-t5-base`) | stronger sentence semantics | ~110 M params < 1 B limit | Adopt |
| Flat concat of descriptions | simplest query text | Discards "first icon = primary" hint | Reject |
| Tagged template (`HINT_PRIMARY`/`HINT`) | mirrors the game's semantics | Statement explicitly says order matters | Adopt |
| Fine-tune embedder on validation games | align embedding space with this task | The validation set is in-domain labelled data | Adopt |

**Step 4 — what the reference actually does.** `Chameleon_Solution.ipynb`
loads `sentence-t5-base`, splits the take-home validation games 50/50 into
"train" and "validation", builds `InputExample`s of
`(hints_to_sentence(hints), choice_to_doc(label), label=1)`, then calls
`model.fit` with `CosineSimilarityLoss`, batch size 2, 80 epochs, lr $10^{-6}$,
weight decay 0.01, `save_best_model=True`, output to `./model`. The submitted
`submission_model.py` reloads `./model` and runs the same cosine top-10.

**Step 5 — a caveat worth noting.** Only *positive* pairs are used for
fine-tuning (every example has label 1). CosineSimilarityLoss with all-positive
pairs mostly pulls hint strings toward their gold answers; it does not
explicitly push wrong options away. It works, but a contrastive loss with
in-batch negatives (e.g. `MultipleNegativesRankingLoss`) is the more standard
choice and is a natural upgrade.

**Local run note.** Executing the reference notebook locally aborts on
`accelerate>=0.26.0` being missing and needs the `HF_ENDPOINT` mirror or an
HF connection to download `sentence-t5-base` — the approach is verified from
source, not from a local run.

## 3. The solution (no code)

1. **Icon IDs → text.** `hints_to_sentence(hints)` wraps the first icon's
   description in `<HINT_PRIMARY>` and each later icon in `<HINT>` tags:
   `"The following hints at our target word:\n<HINT_PRIMARY>\n{desc0}\n
   </HINT_PRIMARY>\n<HINT>\n{desc1}\n</HINT>..."`.
2. **Options → text.** `choice_to_doc(choice)` → `"Our target word: {choice}"`.
3. **Embedder.** `SentenceTransformer('sentence-t5-base')` (T5 encoder as a
   sentence embedder; still well under 1 B parameters).
4. **Fine-tune.** CosineSimilarityLoss on (hint-text, gold-choice-text) pairs
   from half of the take-home validation set; 80 epochs, tiny lr $10^{-6}$ —
   a gentle nudge, not a rewrite of the embedding space.
5. **Rank.** Encode the query once, encode all ~100 options, cosine-similarity
   rank, return the top 10 option strings.
6. **Package.** `submission_model.py` + `./model/` → `submission.zip`.

```mermaid
flowchart LR
    H["hint IDs"] --> T["hints_to_sentence"]
    C["~100 choice words"] --> D["choice_to_doc each"]
    T --> E["SentenceTransformer (fine-tuned)"]
    D --> E
    E --> S["cosine similarity"]
    S --> R["top-10 ranked words"]
```

**Why it beats the baseline.** The zero-shot MiniLM treats the query as a
generic sentence; fine-tuning on actual games teaches the embedder that
`HINT_PRIMARY` phrases should dominate and which description phrasings map to
which kinds of secrets.

## 4. Optimizing the solution

1. **In-batch negatives.** Swap `CosineSimilarityLoss` for
   `MultipleNegativesRankingLoss` so wrong options are explicitly pushed away
   — usually the largest single gain in retrieval fine-tuning.
2. **Use both halves of the validation data** after hyperparameters are fixed
   (the reference trains on only 50% to keep a clean eval split).
3. **Query-side augmentation**: join descriptions with different templates,
   or append all descriptions *and* the tagged version, then average
   embeddings.
4. **Hard-negative mining**: take the model's top-10 *wrong* guesses on
   training games and add them as explicit negatives for a second round.
5. **Try `BGE`-class embedders** under the 1 B limit — but re-run the
   safetensors param check the same way `metrics.py` does before submitting.

Pitfalls: don't exceed 10 guesses (extras are silently truncated — harmless
but useless); don't return anything that isn't exactly one of the `options`
strings; don't leave API calls in `submission_model.py`.

## 5. Solution code

```python-noexec
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # Bohrium-side mirror
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("./model")  # fine-tuned sentence-t5-base

def hints_to_sentence(hints):
    s = "The following hints at our target word:\n<HINT_PRIMARY>\n"
    for i, h in enumerate(hints):
        s += hint_description[h]["description"]
        s += "\n</HINT_PRIMARY>\n<HINT>\n" if i == 0 else "\n</HINT>"
    return s

def choice_to_doc(choice):
    return f"Our target word: {choice}"

def guess_words(hints, choices):
    q = model.encode([hints_to_sentence(hints)])
    d = model.encode([choice_to_doc(c) for c in choices])
    order = np.argsort(cosine_similarity(q, d)[0])[::-1][:10]
    return [choices[i] for i in order]
```

Fine-tuning (run inside the reference notebook; needs HF access and
`accelerate>=0.26.0`):

```python-noexec
from sentence_transformers import InputExample, losses
from torch.utils.data import DataLoader

train_examples = [InputExample(
    texts=[hints_to_sentence(g["hints"]), choice_to_doc(g["label"])], label=1)
    for g in train_half_of_validation]
model.fit(
    train_objectives=[(DataLoader(train_examples, shuffle=True,
                                  batch_size=2),
                       losses.CosineSimilarityLoss(model))],
    epochs=80, warmup_steps=5, output_path="./model",
    optimizer_params={"lr": 1e-6}, weight_decay=0.01,
    save_best_model=True,
)
```

## 6. What to take away

- **Retrieval beats generation when the answer set is closed.** With ~100
  fixed options and hits@10 scoring, embed-and-rank is simpler and more
  reliable than asking a language model to guess.
- **Match the prompt structure to the game rules.** Encoding "first icon is
  primary" as an explicit tag is a free, interpretable prior.
- **Fine-tune the embedder on task data.** Even 50 labelled games and a
  tiny learning rate move the embedding space measurably.
- **Self-contained submissions have audit-style constraints.** The 1 B
  parameter check is literally a file-size + safetensors scan in
  `metrics.py` — read it before choosing a model.
