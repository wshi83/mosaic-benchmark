"""UDF baseline of UQE (Dai et al., 2024): the LLM as a user-defined function in a plain SQL engine.

It uses the same per-row oracle prompts and budget as UQE, with uniform sampling and no online
learning, so the difference to UQE is UQE's sampling and search.
"""

import numpy as np


async def udf_aggregate_count(n_rows: int, oracle_batch, budget: int, seed: int = 0):
    """Estimate a count from a uniform sample of `budget` rows, each judged by the oracle.

    Returns:
        A tuple (estimated_count, sample): the mean verdict times `n_rows`, with the rows
        without a verdict left out of the mean, and the sampled row indices.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_rows, size=min(budget, n_rows), replace=False)
    f = np.array(await oracle_batch(sample.tolist()), dtype=np.float64)
    f = f[~np.isnan(f)]
    return float(f.mean() * n_rows), sample


async def udf_retrieve(n_rows: int, oracle_batch, budget: int, seed: int = 0):
    """Judge a uniform sample of `budget` rows with the oracle and return the positives.

    Returns:
        A tuple (positives, sample): the sampled row indices with verdict 1, and all sampled
        row indices.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_rows, size=min(budget, n_rows), replace=False)
    f = await oracle_batch(sample.tolist())
    positives = np.array([i for i, y in zip(sample.tolist(), f) if y == 1], dtype=int)
    return positives, sample
