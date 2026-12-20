"""IOAI 2026 Potato. Public-data simulator and stateful proposal rule."""
import json
import sys
from pathlib import Path
import numpy as np

def similarities(x):
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x @ x.T

class Player:
    def __init__(self, sim):
        self.s = sim
        self.log_weight = np.zeros(len(sim))
        self.used = np.zeros(len(sim), dtype=bool)

    def propose(self, first, second, verdict):
        # The public and private spaces disagree. A hard cut could lose the answer forever.
        margin = self.s[first] - self.s[second]
        evidence = {"first": margin, "second": -margin, "same": -np.abs(margin)}[verdict]
        self.log_weight -= np.logaddexp(0, -28 * evidence)
        score = self.log_weight.copy()
        score[self.used] = -np.inf
        pool = np.argsort(-score)[:min(64, (~self.used).sum())]
        p = np.exp(score - score[pool[0]])
        p /= p.sum()
        winner = second if verdict == "second" else first
        # Early turns: choose a challenger whose victory would split the mass in half.
        q = (self.s[pool] > self.s[winner]) @ p
        bonus = 0.12 if self.used.sum() < 8 else 0.0
        guess = pool[np.argmax(p[pool] + bonus * 4 * q * (1 - q))]
        self.used[guess] = True
        return int(guess)

def play(sim, judge, target, lamp, potato):
    player = Player(sim)
    a, b = lamp, potato
    for turn in range(1, 31):
        diff = judge[a, target] - judge[b, target]
        result = "first" if diff > 0 else "second" if diff < 0 else "same"
        guess = player.propose(a, b, result)
        if guess == target:
            return 1 - 0.02 * max(0, turn - 10)
        a, b = (b if result == "second" else a), guess
    return 0.0

if __name__ == "__main__":
    path = Path(sys.argv[1])
    vocab = json.loads((path / "vocabulary.json").read_text(encoding="utf8"))
    words = json.loads((path / "test_public.json").read_text(encoding="utf8"))
    X = np.load(path / "public_embeddings.npy", allow_pickle=False)
    assert X.shape[0] == len(vocab) == len(set(vocab))
    s = similarities(X)
    for label, judge in [("same space", s), ("half dimensions", similarities(X[:, ::2]))]:
        scores = [play(s, judge, vocab.index(t), vocab.index("lamp"), vocab.index("potato"))
                  for t in words]
        print(label, len(scores), "games, wins", np.count_nonzero(scores),
              "score", round(100 * np.mean(scores), 2))
