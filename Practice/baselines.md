# Five CPU labs on real contest data

The scripts are study versions. They run on a CPU and expose the intermediate decisions that are easy to miss in a finished notebook. No scores below are live leaderboard results. Work from the repository root with NumPy and scikit-learn installed. Each 2025 example writes `submission.zip`. Use separate empty directories so your previous submission stays intact. The commands use a POSIX shell such as Git Bash.

| Try | Time to budget | What to predict before you run |
|---|---|---|
| [Antique](#antique) | 15 min | Can two models agree on every known label and still disagree badly? |
| [Words](#words) | 30 min | Does one misplaced boundary cost one point? |
| [Hyperspace](#hyperspace) | 30 min | How can 750 numbers fit into 300 columns? |
| [Robot](#robot) | 40 min | Why does a model need to know which robot moved? |
| [Potato](#potato) | 45 min | When should you stop asking questions and just guess? |

## Antique

**[2025 statement](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Antique.ipynb) · [Our Python file](code/antique.py) · [Reference notebook](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Solution/Antique_Solution.ipynb)**

Open `training_set.csv`. Four of 500 rows have known labels. Label 0 means unknown. A classifier trained to output 0 could appear nearly perfect on the file while producing an invalid answer for every test example.

1. Cluster the training features into two groups. Spectral clustering connects similar rows in a graph and looks for a partition with weak connections across it.
2. The two group numbers have no meaning yet. Map them to −1 and +1. Reverse the mapping if that matches more known labels. Enforce those four labels.
3. Train an SVM on the resulting targets. This gives us a rule to apply to new rows because the clustering step alone cannot predict a new point.

```sh
mkdir -p runs/antique
(cd runs/antique && python ../../Practice/code/antique.py ../../IOAI-2025-main/IOAI-2025-main/Individual-Contest/Antique)
```

<details><summary>Experiment · change only the view of the data? Check the controls.</summary>

Two runs both matched 4/4 known labels. A 10-neighbour graph plus an SVM with C = 10 scored **70.0%** on released split A. The reference-style RBF affinity with gamma = 10 plus C = 1 scored **98.4%**. Both the affinity and C changed. Run the two missing combinations before attributing the gain to one of them.

Run the [post-contest comparison](code/compare_antique.py) from the repository root. This separate script fixes the predictions first, then reads only the validation label column.

```sh
python Practice/code/compare_antique.py IOAI-2025-main/IOAI-2025-main/Individual-Contest/Antique
```

| Graph | C = 1 | C = 10 |
|---|---:|---:|
| 10 nearest neighbors | 69.6% | 70.0% |
| RBF, gamma = 10 | 98.4% | 98.4% |

Switching graphs at fixed C gained 28.8 or 28.4 percentage points on A. Changing C at fixed graph gained at most 0.4 points. All four runs agreed with the four known labels. What would you look for on the feature plot to help explain the gap?

Four anchors are enough to orient these particular clusters. They are weak evidence for model selection. The submission script never reads the scoring labels. Keep those for retrospective evaluation and do not use B to select a configuration.

</details>

## Words

**[2025 GAITE files](https://github.com/IOAI-official/IOAI-2025/tree/main/GAITE-Contest/Word_Segmentation) · [Our Python file](code/words.py)**

For a six-character word the gold spans are [0,3) and [3,6). You put the split at 2. Four of the six boundary bits agree, yet neither span matches. Your segment F1 is **zero**. Evaluate complete spans for every word and then average.

Count how often each part occurs in labelled words. For a new word keep the best score for every prefix. If the final part starts at j and ends at i, add its log frequency to the best score already found at j. Try each possible j within the last 24 characters. Store the winning j so you can reconstruct the splits backwards. An unknown piece gets a length-dependent penalty. Without any penalty a whole unseen word can look deceptively attractive.

```sh
mkdir -p runs/words
(cd runs/words && python ../../Practice/code/words.py ../../IOAI-2025-main/IOAI-2025-main/GAITE-Contest/Word_Segmentation)
```

**Check:** mean span F1 **0.9381** on 4,716 words held out by taking every twentieth training key in file order. The script then refits on all training words. Expect 11,788 validation outputs and 11,789 test outputs. This split may share many stems with training. Hold out a family of related compounds to measure that dependence. The actual contest required a notebook, so the local zip alone is not a contest entry.

## Hyperspace

**[2024 statement and reference](https://github.com/IOAI-official/IOAI-2024/tree/main/On-Site-Round/Lost_in_Hyperspace) · [Our Python file](code/hyperspace.py)**

Each example has five positions on each of three axes, with six values per position. Flattening gives 750 features. The contest caps each linear regression at 300. What would you keep if you had only half that budget?

<details><summary>Our 150 features and why they work</summary>

- 24 summaries. Mean, standard deviation, minimum and maximum of each channel measure global properties.
- 90 slice means. For each axis and channel, keep five means. Unlike a global mean, these change when content shifts from left to right.
- 36 channel products. Compute the six-by-six matrix of average products at corresponding voxels. Linear regression can now use nonlinear interactions in the input. The matrix is symmetric. Which 15 columns could you drop?

The validation RMSE vector was approximately [0.1871, 0.1023, 1.7724]. After applying the contest scale factors, the mean was **1.4328** (lower is better). Remove each feature family separately and compare all three targets. The last target has the largest raw error, but does it contribute the most after scaling?

</details>

```sh
mkdir -p runs/hyperspace
(cd runs/hyperspace && python ../../Practice/code/hyperspace.py ../../IOAI-2024-main/On-Site-Round/Lost_in_Hyperspace)
```

Use the original trusted archive files only. The script checks the file hashes before loading the pickles, fits on training examples only, and produces both prediction CSVs. A competition hand-in also needed a notebook and feature descriptions.

## Robot

**[2026 task](astana.md#task2) · [Public files](https://huggingface.co/datasets/IOAI-official/ioai-2026-robot-chasing/tree/main/public) · [Our Python file](code/robot.py)**

Download the two public folders `pretrain` and `pretest` and the corresponding `pretrain_answers.json` and `pretest_answers.json` files. Keep the folder structure in `runs/robot`. The development examples are smaller than the contest splits.

```sh
(cd runs/robot && python ../../Practice/code/robot.py pretrain/observations.json pretrain_answers.json pretest/observations.json pretest_answers.json)
```

Turn each instruction into an object and color. Encode the distance to the named object, free directions and a flag for each robot. Fit randomized decision trees on the 3,000 training snapshots. The 600-row public check gave **43.5%** accuracy against **20%** for the most common training action. The final argument is only used to evaluate after prediction. Omit it for unlabeled data.

A useful error to inspect is a correct target but wrong move. The nearest matching object may be blocked. Compare the current distance with a shortest-path distance to a free neighboring square. Also check pickup and drop mistakes separately.

## Potato

**[2026 task](astana.md#task3) · [Public files](https://huggingface.co/datasets/IOAI-official/ioai-2026-potato/tree/main/public) · [Our Python file](code/potato.py)**

Place `public_embeddings.npy`, `test_public.json` and `vocabulary.json` in `runs/potato`.

```sh
python Practice/code/potato.py runs/potato
```

The simulator knows the target. The player receives only two IDs and the verdict. It computes how much each possible target favors the winner and updates a weight for each candidate. A close comparison should change your mind less than a landslide. The first eight proposals reward both likely guesses and balanced splits. The rest favor likely guesses. A new game starts with fresh weights.

| Simulated judge | Wins / 120 | Mean score out of 100 |
|---|---:|---:|
| Same public embedding as player | 120 | 93.95 |
| Every other coordinate, renormalized | 115 | 88.82 |

The first result is optimistic. Even dropping half the coordinates changes the answer to some comparisons. The contest used a different private representation. Try removing the exploration bonus and record wins as well as late guesses. Finding the word on turn 10 still pays full credit. The offline player illustrates the proposal logic. The contest notebook also needs the interactive protocol.

## Reproducibility

The sample scripts are independent implementations for study. The Antique approach follows the organizers’ reference. Source material belongs to the [2024](https://github.com/IOAI-official/IOAI-2024), [2025](https://github.com/IOAI-official/IOAI-2025) and [2026](https://github.com/IOAI-official/IOAI-2026) organizers. Check each release for applicable attribution and dataset terms. Small differences in floating-point arithmetic and library versions can change ties or tree predictions.
