"""Stratified sampling for unbiased aggregation: Algorithm 1 of UQE (Dai et al., 2024).

The rows are clustered on their embeddings, a sample S is drawn from the clusters in
proportion to their sizes, and the oracle f is evaluated on S only. The mean of f over the
table is estimated with self-normalized weights:

    E[f] ~= sum_{i in S} (w_i / sum_j w_j) * f(T_i),
    where w_i = |C_c(i)| / #{j in S : c(j) = c(i)}.

Here c(i) is the cluster of row i and C_c is the set of rows of cluster c, so w_i is the size
of the row's cluster over the number of rows sampled from it. COUNT(*) = N * E[f].
"""

import numpy as np


def cluster_embeddings(embeddings: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Cluster the embeddings into `k` groups with faiss k-means, as in UQE.

    Returns:
        The cluster id of every row.
    """
    import faiss

    x = np.ascontiguousarray(embeddings, dtype=np.float32)
    km = faiss.Kmeans(x.shape[1], k, niter=25, seed=seed, verbose=False)
    km.train(x)
    _, assign = km.index.search(x, 1)
    return assign.ravel()


def stratified_sample(clusters: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a proportional-allocation stratified sample of `budget` row indices.

    Each cluster gets the integer part of its share of the budget, and the rows left over go
    to the clusters with the largest fractional parts (the largest-remainder method). Within
    a cluster the rows are drawn without replacement.

    Args:
        clusters: Cluster id of every row.
        budget: Sample size, capped at the number of rows.
        rng: Generator that draws the rows.
    """
    n = len(clusters)
    budget = min(budget, n)
    ids = np.arange(n)
    chosen = []
    uniq, counts = np.unique(clusters, return_counts=True)
    quotas = counts / n * budget
    alloc = np.floor(quotas).astype(int)
    remainder = budget - alloc.sum()
    if remainder > 0:
        order = np.argsort(-(quotas - alloc))
        alloc[order[:remainder]] += 1
    for k, a in zip(uniq, alloc):
        members = ids[clusters == k]
        a = min(a, len(members))
        if a > 0:
            chosen.append(rng.choice(members, size=a, replace=False))
    return np.concatenate(chosen)


def estimate_mean(sample_idx: np.ndarray, f_values: np.ndarray, clusters: np.ndarray) -> float:
    """Return the self-normalized estimate of the mean of f (see the module docstring).

    Args:
        sample_idx: Indices of the sampled rows.
        f_values: Value of f for each sampled row, aligned with `sample_idx`.
        clusters: Cluster id of every row of the table.
    """
    sample_clusters = clusters[sample_idx]
    _, full_counts = np.unique(clusters, return_counts=True)
    cluster_size = dict(zip(*np.unique(clusters, return_counts=True)))
    in_sample = dict(zip(*np.unique(sample_clusters, return_counts=True)))
    w = np.array([cluster_size[c] / in_sample[c] for c in sample_clusters], dtype=np.float64)
    return float(np.sum(w * f_values) / np.sum(w))


async def aggregate_count(
    embeddings: np.ndarray,
    oracle_batch,
    budget: int,
    n_strata: int,
    seed: int = 0,
    clusters: np.ndarray = None,
):
    """Run the full kernel: stratify, sample `budget` rows, query the oracle, estimate COUNT.

    Sampled rows for which the oracle returns no verdict are left out of the estimate.

    Args:
        embeddings: One embedding per table row.
        oracle_batch: Async callable that takes a list of row indices and returns one 0/1
            verdict per index (None for a row without a verdict).
        budget: Number of rows sent to the oracle.
        n_strata: Number of clusters, used when `clusters` is not given.
        seed: Seed of the sampling generator; the clustering always uses seed 0.
        clusters: Precomputed cluster id of every row, so that one clustering can be reused.

    Returns:
        A tuple (estimated_count, sample_idx, f_values): the estimated number of rows with
        f = 1, the sampled row indices, and the verdicts as floats (NaN where there is none).
    """
    n = len(embeddings)
    if clusters is None:
        clusters = cluster_embeddings(embeddings, n_strata, seed=0)
    rng = np.random.default_rng(seed)
    sample_idx = stratified_sample(clusters, budget, rng)
    f_values = np.array(await oracle_batch(sample_idx.tolist()), dtype=np.float64)
    valid = ~np.isnan(f_values)
    est = estimate_mean(sample_idx[valid], f_values[valid], clusters)
    return est * n, sample_idx, f_values
