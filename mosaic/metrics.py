"""Evaluation metrics: relative error of a count and earth mover's distance (EMD) for group-by.

The EMD follows the group-by evaluation of UQE (Dai et al., 2024): the ground distance between
a predicted and a true group name is 1 - cosine similarity of their text embeddings; the
masses are the normalized counts. The retrieval F1 is
`mosaic.kernels.retrieval.f1_score_retrieval`.
"""

import numpy as np
import ot


def relative_error(predicted: float, true: float) -> float:
    """Return |predicted - true| / true; `true` must be nonzero."""
    return abs(predicted - true) / true


def emd_groups(pred: list, gt: list, embed_fn) -> float:
    """Return the earth mover's distance between predicted and true group counts.

    The masses are the counts, normalized to sum to 1 on each side (negative counts are
    clipped to 0). The ground distance between two group names is 1 - cosine similarity of
    their embeddings.

    Args:
        pred: Predicted groups as (name, count) pairs.
        gt: True groups as (name, count) pairs.
        embed_fn: Maps a list of names to an array with one embedding per row. It is called
            once, with the predicted names followed by the true names.
    """
    names = [p[0] for p in pred] + [g[0] for g in gt]
    vecs = embed_fn(names)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    pv, gv = vecs[: len(pred)], vecs[len(pred) :]
    cost = 1.0 - pv @ gv.T
    a = np.array([max(p[1], 0.0) for p in pred], dtype=np.float64)
    b = np.array([max(g[1], 0.0) for g in gt], dtype=np.float64)
    a, b = a / a.sum(), b / b.sum()
    return float(ot.emd2(a, b, cost))
