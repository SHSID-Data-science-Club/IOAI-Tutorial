"""IOAI 2025 Antique. Fit using only training rows. Run in a clean output directory."""
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.svm import SVC

def read(path):
    return np.loadtxt(path, delimiter=",", skiprows=1)

def fit(x, y, affinity="rbf", c=1):
    # Only labelled examples can tell us which side of the graph means authentic.
    known = y != 0
    assert set(y[known]) == {-1, 1}
    cluster = SpectralClustering(n_clusters=2, affinity=affinity, n_neighbors=10,
                                 gamma=10, random_state=42).fit_predict(x)
    sign = 2 * cluster - 1
    if np.sum(sign[known] * y[known]) < 0:
        sign = -sign
    print("known rows", known.sum(), "agreement before correction", np.mean(sign[known] == y[known]))
    sign[known] = y[known]
    return SVC(C=c).fit(x, sign)

if __name__ == "__main__":
    root = Path(sys.argv[1])
    train = read(root / "training_set/training_set.csv")
    model = fit(train[:, :-1], train[:, -1])
    with ZipFile("submission.zip", "w") as z:
        for part, name in [("validation", "submissionA.csv"), ("test", "submissionB.csv")]:
            x = read(root / f"Solution/{part}_set/{part}_set.csv")
            pred = model.predict(x)
            assert len(pred) == len(x) and set(pred) <= {-1,1}
            z.writestr(name, "".join(f"{i}\n" for i in pred))
            print(name, len(pred), "rows")
