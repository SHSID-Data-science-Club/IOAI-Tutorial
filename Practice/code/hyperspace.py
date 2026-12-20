"""2024 Lost in Hyperspace. Only use the trusted original contest files."""
from pathlib import Path
import csv
import hashlib
import pickle
import sys
import numpy as np
from sklearn.linear_model import LinearRegression

def load(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected dataset. Refusing to unpickle.")
    return pickle.loads(data)

def features(x):
    # 125 voxels x 6 channels. Keep four summaries per channel, three axis profiles and
    # a channel cross-product matrix per sample, ignoring location within a slice.
    vox = x.reshape(len(x),125,6)
    parts = [f(vox,axis=1) for f in (np.mean,np.std,np.min,np.max)]
    for axes in [(1,2),(1,3),(2,3)]:
        parts.append(x.mean(axis=axes).reshape(len(x),30))
    parts.append((vox.transpose(0,2,1) @ vox).reshape(len(x),36)/125)
    out = np.hstack(parts)
    assert out.shape[1] == 150
    return out

if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = load(root/"training_set/ml_data_onsite_start.pickle",
                "2d3cc496b41ebab61eaea434ee48ae77c4712b800fb273ea257e8e72a63412fc")
    final = load(root/"Solution/test_set/ml_data_onsite_final_test.pickle",
                 "0337332a93b0a102e242277b220e72643c59ebb724f2626438e76746106d634c")
    X, y = data["X"], data["y"]
    x = features(X["train"])
    models = [LinearRegression().fit(x, y["train"][:,i]) for i in range(3)]
    def predict(a):
        v = features(a)
        return np.column_stack([model.predict(v) for model in models])
    rmse = np.mean((predict(X["val"]) - y["val"])**2,axis=0)**0.5
    print("RMSE",rmse,"weighted",np.mean(rmse * [100/15,100/8,1]))
    for rows, name in [(X["live_test"],"predictions.csv"),(final["X"]["final_test"],"final_predictions.csv")]:
        with open(name,"w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ID","y1","y2","y3"])
            for i,row in enumerate(predict(rows)):
                writer.writerow([i,*row])
