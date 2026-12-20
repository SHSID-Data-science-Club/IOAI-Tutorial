# The first hour of a contest

Someone hands you 500 rows of measurements, five columns of numbers and a class label. The first ten labels all read zero. Start training now and your first model may spend the next ten minutes learning a class that does not exist.

Try this on [Antique Painting Authentication](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Antique.ipynb). You need a local copy of the repository and NumPy. For now, keep the scoring folder closed.

## Minute 0–8 · Work backwards from the submission

Find the output filenames and write down which labels you may submit. Open the training CSV. Which column would you **never** pass to your model at prediction time?

```python
from pathlib import Path
import numpy as np

root = Path("IOAI-2025-main/IOAI-2025-main/Individual-Contest/Antique")
if not root.exists():
    root = Path("..") / root
rows = np.loadtxt(root / "training_set/training_set.csv", delimiter=",", skiprows=1)
print(rows.shape)
print(np.unique(rows[:, -1], return_counts=True))
```

<details><summary>What should worry me?</summary>

There are 500 rows and six columns. The last is the target. Of the 500 values, 496 are zero. They mean “we do not know”. If you were tempted to balance three classes, go back to the statement. Only −1 and +1 are valid predictions. The two output files must have no headers.

</details>

## Minute 8–18 · Find one wrong solution that looks right

A teammate fits on all rows and predicts zero everywhere. Another trains only on rows with labels. A third suggests using all the features while hiding all labels until the very end. Which teammate would you work with?

<details><summary>All three ideas tell you something</summary>

The first teammate found a way to report 99.2% agreement with the training file and fail the task. The second gives you a legitimate four-example baseline. The third can exploit geometry in 500 points but has a naming problem. What stops them assigning “authentic” to the wrong cluster?

</details>

## Minute 18–32 · Use a small example to kill a bug

Suppose the cluster IDs on the four known rows are [0, 1, 1, 0] and the labels are [+1, −1, −1, +1]. Many clustering libraries can reverse the group numbers when you change the random seed. Decide what your predictions should do when this happens.

```python
import numpy as np

def orient(ids, truth):
    pred = 2 * np.asarray(ids) - 1
    agreement = pred @ np.asarray(truth)
    if agreement == 0:
        raise ValueError("The anchors cannot distinguish the orientations")
    return pred if agreement > 0 else -pred

known = np.array([1, -1, -1, 1])
groups = np.array([0, 1, 1, 0])
assert np.array_equal(orient(groups, known), orient(1 - groups, known))
print(orient(groups, known))
```

**Change one thing.** Change one sign in `known`. Does the orientation flip? Now change a second sign and explain why neither orientation can win. A good small test covers both the intended path and the assumption that could fail.

## Minute 32–45 · Decide what you can honestly measure

You used the four labels to name the groups. Can those same four labels tell you which graph will generalize? Inspect cluster sizes and stability under small feature perturbations. Log whether known labels contradict the partition **before** forcing them back into the prediction. These checks can expose failures. They cannot prove test accuracy.

Now compare the [two measured runs](baselines.md#antique). Make a table with graph type on one axis and SVM strength on the other. Decide which two runs are still missing before reading the experiment note.

## Minute 45–60 · Make a valid file before improving it

Try this in a directory containing the zip produced by the [Antique script](code/antique.py).

```python-noexec
from zipfile import ZipFile
import numpy as np

with ZipFile("submission.zip") as z:
    assert sorted(z.namelist()) == ["submissionA.csv", "submissionB.csv"]
    for name in z.namelist():
        pred = np.loadtxt(z.open(name), delimiter=",")
        assert pred.shape == (500,)
        assert np.isin(pred, [-1, 1]).all()
```

A valid zip can still be wrong. Keep the order of test rows, test after restarting the kernel, and check the time including imports and preprocessing. Never read post-contest answer files to choose model parameters.

## Next session

| If the obstacle was… | Try this next | Success check |
|---|---|---|
| indexing the labels | [NumPy](../Guide/0.%20Prerequisites/0.2.2.%20NumPy/0.2.2%20NumPy.md) | recover the four row indices without a loop |
| giving a name to a group | [Singapore NOAI 2025 Q2](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section_2_Questions.ipynb) | explain why swapping cluster IDs preserves the objective |
| interpreting a score | [German compounds](baselines.md#words) | construct two segmentations with near-perfect bit accuracy and zero segment F1 |
| extracting useful information | [Robot Chasing](baselines.md#robot) | compare absolute and relative target coordinates on the same rows |
| finding a good question | [Potato](baselines.md#potato) | predict what changes when the judge has a different embedding |

Keep a one-line record per attempt. Write the hypothesis, the one change, the split, the measured result and the next decision. A failed attempt that rules out a hypothesis is worth keeping.
