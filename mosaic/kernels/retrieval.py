"""Online active learning for semantic retrieval: Algorithm 2 of UQE (Dai et al., 2024).

The settings are UQE's defaults: epsilon_t = 0; the surrogate g is a linear logistic
regression (scikit-learn) on the embeddings, trained once at least one positive and one
negative have been observed and refit after every minibatch. UQE does not state the
minibatch size; the default here is 16, the moving-average window of its online-learning
recall curves.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


async def retrieve(
    embeddings: np.ndarray, oracle_batch, budget: int, batch_size: int = 16, seed: int = 0
):
    """Run the online-learning loop until `budget` rows are labeled.

    Each step sends the unlabeled rows with the highest surrogate scores to the oracle. The
    scores are uniform random numbers until both labels have been observed, and the
    probabilities predicted by the refitted surrogate from then on. A row without a verdict
    (None) is labeled 0.

    Args:
        embeddings: One embedding per table row.
        oracle_batch: Async callable that takes a list of row indices and returns one 0/1
            verdict per index (None for a row without a verdict).
        budget: Number of rows sent to the oracle, capped at the number of rows.
        batch_size: Number of rows per step.
        seed: Seed of the initial random scores.

    Returns:
        A tuple (positive_idx, labeled, history): the indices of the rows labeled 1, the dict
        from labeled row index to 0/1, and one (batch_indices, batch_labels) pair per step,
        from which the recall curves of online learning are drawn.
    """
    n = len(embeddings)
    budget = min(budget, n)
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.0, 1.0, size=n)  # initial surrogate scores ~ U(0,1)
    labeled: dict = {}
    history = []
    model = None
    while len(labeled) < budget:
        take = min(batch_size, budget - len(labeled))
        unlabeled = np.setdiff1d(
            np.arange(n), np.fromiter(labeled, dtype=int, count=len(labeled)), assume_unique=False
        )
        batch = unlabeled[np.argsort(-g[unlabeled])[:take]]
        labels = await oracle_batch(batch.tolist())
        for i, y in zip(batch.tolist(), labels):
            labeled[i] = 0 if y is None else int(y)
        history.append((batch.tolist(), list(labels)))
        ys = np.array(list(labeled.values()))
        if ys.min() == 0 and ys.max() == 1:
            xs = embeddings[np.array(list(labeled.keys()))]
            model = LogisticRegression(max_iter=1000)
            model.fit(xs, ys)
            g = model.predict_proba(embeddings)[:, 1]
    positives = np.array([i for i, y in labeled.items() if y == 1], dtype=int)
    return positives, labeled, history


def f1_score_retrieval(positives: np.ndarray, gt_mask: np.ndarray, budget: int = None) -> float:
    """Return the F1 of the retrieved rows, the retrieval metric that UQE reports.

    Under LIMIT B at most B positives can be returned, so recall = TP / min(B, #positives).
    This is the only reading under which the values that UQE reports (e.g. 0.978 on IMDB
    with 25k positives and B=256) are arithmetically possible.

    Args:
        positives: Indices of the retrieved rows.
        gt_mask: Ground-truth mask over all rows, true for the positives.
        budget: The LIMIT B; with None, recall is taken over all positives.
    """
    if len(positives) == 0:
        return 0.0
    tp = gt_mask[positives].sum()
    if tp == 0:
        return 0.0
    denom = gt_mask.sum() if budget is None else min(budget, gt_mask.sum())
    precision = tp / len(positives)
    recall = tp / denom
    return float(2 * precision * recall / (precision + recall))
