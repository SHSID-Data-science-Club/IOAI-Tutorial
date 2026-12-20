"""IOAI 2025 GAITE. Learn a lexicon, then choose a segmentation by dynamic programming."""
from collections import Counter
from math import log
from pathlib import Path
from zipfile import ZipFile
import json
import sys

def spans(word, labels):
    assert len(word) == len(labels)
    start = 0
    for i, bit in enumerate(labels, 1):
        if bit or i == len(word):
            yield start, i
            start = i

def fit(training):
    count = Counter(word[a:b].lower() for word, labels in training.items()
                    for a, b in spans(word, labels))
    total = sum(count.values())
    return {s: log(n/total) for s,n in count.items()}

def split(word, scores):
    # Allow unseen stems. A known short fragment should not always beat a long unknown.
    best = [0.0]
    parent = []
    for end in range(1,len(word)+1):
        options = []
        for start in range(max(0,end-24),end):
            piece = word[start:end].lower()
            cost = scores.get(piece, -10.0-1.75*len(piece))
            options.append((best[start]+cost,start))
        value,prev = max(options)
        best.append(value)
        parent.append(prev)
    labels = [0]*len(word)
    end = len(word)
    while end:
        labels[end-1] = 1
        end = parent[end-1]
    return labels

def f1(word, pred, truth):
    a, b = set(spans(word,pred)), set(spans(word,truth))
    return 2*len(a & b)/(len(a)+len(b))

if __name__ == "__main__":
    root = Path(sys.argv[1])
    def read(name):
        return json.loads((root/name).read_text(encoding="utf8"))
    training = read("train.json")
    held = dict(list(training.items())[::20])
    scores = fit({w:y for w,y in training.items() if w not in held})
    print("held out",len(held),"mean span F1",
          sum(f1(w,split(w,scores),y) for w,y in held.items())/len(held))
    scores = fit(training)
    with ZipFile("submission.zip","w") as z:
        for part in ("val","test"):
            pred = {w:split(w,scores) for w in read(part+".json")}
            assert all(len(w)==len(y) and y[-1]==1 for w,y in pred.items())
            z.writestr("submission"+part+".json",json.dumps(pred))
            print(part,len(pred),"words")
