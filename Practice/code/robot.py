"""IOAI 2026 Robot Chasing. Train on labelled snapshots and write test actions."""
import sys
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

def features(obs):
    cells = np.asarray(obs["image"])
    row, col = np.argwhere(cells[:, :, 0] == 10)[0]
    tokens = obs["mission"].lower().split()
    colors = "red green blue purple yellow grey".split()
    kinds = {"key": 5, "ball": 6, "box": 7}
    objects = [(kinds[t], colors.index(tokens[i-1])) for i,t in enumerate(tokens)
               if t in kinds and tokens[i-1] in colors]
    carrying = obs["carrying"] is not None
    # The relevant landmark changes once the robot holds the package.
    obj = objects[-1 if carrying else 0] if objects else (-1,-1)
    hits = np.argwhere((cells == obj).all(axis=2))
    dr, dc = min((tuple(h - [row, col]) for h in hits),
                 key=lambda d: abs(d[0])+abs(d[1]), default=(0,0))
    out = [row, col, dr, dc, abs(dr), abs(dc), abs(dr)+abs(dc), abs(dr)>abs(dc),
           len(hits), carrying, len(objects), tokens[0] in ("take","collect","grab","pick")]
    out.extend(obs["robot_id"] == r for r in range(6))
    for d, (dy, dx) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
        cell = cells[row+dy, col+dx]
        out.extend([obs["direction"] == d, cell[0] == 1, cell[0] == 2,
                    tuple(cell) == obj, dy*dr+dx*dc > 0])
    return out

def predict(train, labels, test):
    assert len(train) == len(labels)
    model = ExtraTreesClassifier(n_estimators=120, random_state=6, n_jobs=2)
    model.fit([features(x) for x in train], labels)
    return model.predict([features(x) for x in test]).astype(int).tolist()

def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))

if __name__ == "__main__":
    train, labels, test = map(read, sys.argv[1:4])
    actions = predict(train, labels, test)
    assert len(actions) == len(test) and all(0 <= a <= 5 for a in actions)
    Path("predictions.json").write_text(json.dumps(actions))
    if len(sys.argv) == 5:
        truth = np.array(read(sys.argv[4]))
        assert truth.shape == (len(actions),)
        print("accuracy", np.mean(actions == truth), "constant", np.mean(np.argmax(np.bincount(labels)) == truth))
