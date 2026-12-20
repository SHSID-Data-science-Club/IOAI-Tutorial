"""Post-contest experiment only. Score on the released A split, never on B."""
from pathlib import Path
import sys
import numpy as np
from antique import fit, read

def compare(root):
    train = read(root / "training_set/training_set.csv")
    x = read(root / "Solution/validation_set/validation_set.csv")
    predictions = {}
    for graph in ("nearest_neighbors", "rbf"):
        for c in (1, 10):
            model = fit(train[:, :-1], train[:, -1], affinity=graph, c=c)
            predictions[graph, c] = model.predict(x)

    # All four predictions are fixed before opening the released validation labels.
    y = np.loadtxt(root / "Scoring/label.csv", delimiter=",", skiprows=1, usecols=1)
    for (graph, c), pred in predictions.items():
        assert pred.shape == y.shape
        print(f"{graph:>17}  C={c:<2}  accuracy {np.mean(pred == y):.1%}")

if __name__ == "__main__":
    compare(Path(sys.argv[1]))
