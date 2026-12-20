# Singapore NOAI 2025 · Three NumPy problems

Open [Section 2](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section_2_Questions.ipynb). Try each problem using Python and NumPy. These independent solutions use small examples that make mistakes visible. The [organizers’ solutions](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section2Solutions.ipynb) are useful for comparing approaches.

## Regression

Imagine two rows with one feature each, 1 and 2. Their targets are 3 and 6. Your weight starts at zero. Which direction should the first update go? How far, with a learning rate of 0.1?

<details><summary>Calculate one step before writing a loop</summary>

Predictions are both zero, so the residuals (prediction minus target) are −3 and −6. The mean of their products with the features is −7.5. Subtracting 0.1 times this gradient gives **0.75**. Getting 1.5 is a clue that you differentiated the full mean squared error. The task uses half that loss. Getting −0.75 suggests a sign error.

</details>

```python
import numpy as np

def linear_regression_gradient_descent(X, y, alpha, iterations):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    assert X.shape[0] == y.size
    w = np.zeros(X.shape[1])
    for _ in range(iterations):
        residual = X @ w - y
        w -= alpha * (X.T @ residual) / y.size
    return np.round(w, 4)

X = np.array([[1], [2]])
y = np.array([3, 6])
assert linear_regression_gradient_descent(X, y, 0.1, 1)[0] == 0.75
assert linear_regression_gradient_descent(X, y[:, None], 0.1, 50)[0] == 3.0
```

The official input already includes a constant column. Adding another changes the coefficients even if the predictions barely change. Try removing `reshape(-1)` and running the second test. What is the shape of `residual` now?

**Next** · Use the [gradient notebook](math.md) to check the derivative numerically. Then open [Singapore 2026 Q1](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_1_v20022026.ipynb). Which quantity does the next tree try to predict?

## Clustering

Two centers start in exactly the same place. You assign ties to the lower index. What should happen to the empty group? Write down your policy before looking at the code.

<details><summary>A test with three points and two coincident centers</summary>

With points 0, 2 and 10 and both centers on 0, the first update moves center 0 to 4. Center 1 stays at 0. On the second assignment the point at 2 is tied. The tie rule sends it to center 0, which moves to 6. Changing the order of ties can change intermediate results.

</details>

```python
import numpy as np

def euclidean_distance(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - b))

def k_means_clustering(points, k, initial_centroids, max_iterations):
    x = np.asarray(points, dtype=float)
    centers = np.array(initial_centroids, dtype=float)
    assert centers.shape == (k, x.shape[1])
    for _ in range(max_iterations):
        groups = [[] for _ in range(k)]
        for p in x:
            winner = min(range(k), key=lambda j: euclidean_distance(p, centers[j]))
            groups[winner].append(p)
        updated = centers.copy()
        for i, group in enumerate(groups):
            if group:
                updated[i] = np.mean(group, axis=0)
        stable = np.allclose(centers, updated, atol=1e-10, rtol=0)
        centers = updated
        if stable:
            break
    return [tuple(row) for row in centers.round(4).tolist()]

points = [(0,), (2,), (10,)]
assert k_means_clustering(points, 2, [(0,), (0,)], 1) == [(4,), (0,)]
assert k_means_clustering(points, 2, [(0,), (0,)], 2) == [(6,), (0,)]
```

Run the official example with one iteration. Moving a center immediately after each point arrives can change the assignment of later points. This implementation makes all assignments before moving any center.

**Next** · [Antique](fieldwork.md) asks what happens when you also have to give the clusters names. [AICC Deceptive Points](https://www.kaggle.com/competitions/deceptive-points-aicc-round-0) gives you another tabular problem to inspect.

## Retrieval

You have a query with no words in your document vocabulary. Sorting similarities still returns a first document. Would you put it in your answer?

This **extractive baseline** uses word counts weighted by smoothed inverse document frequency. It selects at most two positively scoring passages and quotes them in order. The official example gives a synthesized response. Extraction lets you check the evidence before attempting that last step.

```python
import re
from collections import Counter
import numpy as np

def retrieve(documents, query):
    def words(text):
        return Counter(re.findall(r"\w+", text.casefold()))
    docs = [words(d) for d in documents]
    vocab = sorted({term for d in docs for term in d})
    if not vocab:
        return [], "No matching evidence."
    counts = np.array([[d[t] for t in vocab] for d in docs])
    idf = 1 + np.log((1 + len(docs)) / (1 + (counts > 0).sum(axis=0)))
    matrix = counts * idf
    q = words(query)
    vector = np.array([q[t] for t in vocab]) * idf
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    scores = np.divide(matrix @ vector, denom,
                       out=np.zeros(len(docs)), where=denom > 0)
    order = np.argsort(-scores, kind="stable")
    chosen = [documents[i] for i in order[:2] if scores[i] > 0]
    return chosen, " ".join(chosen) or "No matching evidence."

documents = ["Trees split rows.", "A forest combines trees.", "Cats sleep."]
query = "trees"
top_documents, response = retrieve(documents, query)
assert top_documents == documents[:2]
assert retrieve(documents, "glaciers")[0] == []
print(response)
```

For the contest cell, keep the provided `documents` and `query` and call `top_documents, response = retrieve(documents, query)`. Inspect the returned evidence. Which words in the example response would you need to supply from outside those documents?

**Next** · Try the same word vectors on [China NOAI 2024 news classification](https://github.com/jaredliw/ioai-tsp-2025/tree/main/noai-china-2024/news-text-classification). Build your vocabulary on training documents only. Compare word counts to character n-grams before changing the classifier.
