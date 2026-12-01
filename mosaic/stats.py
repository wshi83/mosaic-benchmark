"""Bootstrap intervals, coverage, and significance tests.

Bootstrap confidence intervals for the stratified estimator (resampling within strata, which
preserves the design) and the coverage of those intervals against exact ground truth; the
Wilson interval for a proportion; paired bootstrap and permutation tests; the Holm-Bonferroni
and Benjamini-Hochberg corrections; and the confusion statistics of an oracle against the
hidden labels.
"""

import numpy as np
from scipy import stats as _sps

from mosaic.kernels.aggregation import estimate_mean


def stratified_bootstrap_ci(
    sample_idx,
    f_values,
    clusters,
    n_total: int,
    n_boot: int = 1000,
    levels=(0.90, 0.95),
    seed: int = 0,
    cluster_size=None,
):
    """Return bootstrap intervals for the estimated count N * E[f] of a stratified sample.

    The rows are resampled with replacement within each stratum, a bootstrap that respects
    the sampling design, and every resample is scored with the self-normalized stratified
    estimator of `mosaic.kernels.aggregation.estimate_mean`. The intervals are percentile
    intervals.

    Args:
        sample_idx: Row indices of the sample.
        f_values: Oracle value of each sampled row, aligned with `sample_idx`.
        clusters: Stratum id of every row of the table.
        n_total: Number of rows N of the table.
        n_boot: Number of bootstrap resamples.
        levels: Confidence levels of the returned intervals.
        seed: Seed of the resampling.
        cluster_size: Optional precomputed {cluster_id: population size}. Passing it avoids
            np.unique over the full `clusters` array on every call, which matters for large
            datasets.

    Returns:
        A dict {level: (lo, hi)}.
    """
    rng = np.random.default_rng(seed)
    sample_idx = np.asarray(sample_idx)
    f_values = np.asarray(f_values, dtype=np.float64)
    sc = clusters[sample_idx]
    if cluster_size is None:
        cluster_size = dict(zip(*np.unique(clusters, return_counts=True)))
    # Group the sample positions by stratum once.
    strata = np.unique(sc)
    by_stratum = {s: np.where(sc == s)[0] for s in strata}
    # The self-normalized stratified estimator on each resample, vectorized via stratum sizes.
    boots = np.empty(n_boot)
    for b in range(n_boot):
        wsum = 0.0
        fsum = 0.0
        for s, pos in by_stratum.items():
            k = len(pos)
            take = pos[rng.integers(0, k, size=k)]
            w = cluster_size[s] / k  # per-row weight within stratum
            fsum += w * f_values[take].sum()
            wsum += w * k
        boots[b] = (fsum / wsum) * n_total
    out = {}
    for lv in levels:
        a = (1 - lv) / 2
        out[lv] = (float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a)))
    return out


def coverage_experiment(
    gt_mask, clusters, budget: int, n_runs: int = 200, levels=(0.90, 0.95), seed0: int = 0
):
    """Measure the coverage of the bootstrap intervals with the gold labels as the oracle.

    The check costs no model calls. Every run draws a stratified sample of `budget` rows,
    estimates the count, and tests whether each bootstrap interval (400 resamples) contains
    the true count.

    Args:
        gt_mask: Gold label of every row, as a boolean array.
        clusters: Stratum id of every row.
        budget: Number of rows sampled in each run.
        n_runs: Number of runs; run r uses the seed `seed0 + r`.
        levels: Confidence levels of the intervals.
        seed0: Seed of the first run.

    Returns:
        A pair: the dict {level: empirical coverage} and the mean relative error of the count
        estimates.
    """
    from mosaic.kernels.aggregation import stratified_sample

    n = len(gt_mask)
    truth = float(gt_mask.sum())
    cluster_size = dict(zip(*np.unique(clusters, return_counts=True)))  # once, for all runs
    hits = {lv: 0 for lv in levels}
    errs = []
    for r in range(n_runs):
        rng = np.random.default_rng(seed0 + r)
        s = stratified_sample(clusters, budget, rng)
        f = gt_mask[s].astype(np.float64)
        est = estimate_mean(s, f, clusters) * n
        errs.append(abs(est - truth) / truth)
        cis = stratified_bootstrap_ci(
            s, f, clusters, n, n_boot=400, levels=levels, seed=seed0 + r, cluster_size=cluster_size
        )
        for lv, (lo, hi) in cis.items():
            hits[lv] += int(lo <= truth <= hi)
    return ({lv: h / n_runs for lv, h in hits.items()}, float(np.mean(errs)))


# Significance tests and multiple-comparison corrections.


def wilson_ci(hits: int, n: int, level: float = 0.95):
    """Return the Wilson score interval for a proportion of `hits` successes in `n` trials.

    It is used for coverage proportions, where it is better than the normal interval at the
    extremes.

    Returns:
        The bounds (lo, hi), clipped to [0, 1]; (0.0, 1.0) when n is 0.
    """
    if n == 0:
        return (0.0, 1.0)
    z = _sps.norm.ppf(1 - (1 - level) / 2)
    p = hits / n
    d = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (float(max(0, center - half)), float(min(1, center + half)))


def paired_bootstrap_test(a, b, n_boot: int = 10000, seed: int = 0):
    """Run a two-sided paired bootstrap test on mean(a) - mean(b) over matched conditions.

    Args:
        a: Metric of the first method, one value per condition.
        b: Metric of the second method on the same conditions, in the same order.
        n_boot: Number of bootstrap resamples of the paired differences.
        seed: Seed of the resampling.

    Returns:
        A dict with the observed difference `diff`, the bounds `ci_lo` and `ci_hi` of its 95%
        percentile bootstrap interval, the p-value `p` and the number of pairs `n`.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    obs = d.mean()
    # The p-value is the fraction of recentered bootstrap means as extreme as the observed one.
    centered = boots - obs
    p = (np.sum(np.abs(centered) >= abs(obs)) + 1) / (n_boot + 1)
    return {
        "diff": float(obs),
        "ci_lo": float(np.quantile(boots, 0.025)),
        "ci_hi": float(np.quantile(boots, 0.975)),
        "p": float(p),
        "n": n,
    }


def paired_permutation_test(a, b, n_perm: int = 10000, seed: int = 0):
    """Run a paired sign-flip permutation test on mean(a) - mean(b).

    Args:
        a: Metric of the first method, one value per condition.
        b: Metric of the second method on the same conditions, in the same order.
        n_perm: Number of random sign flips of the paired differences.
        seed: Seed of the sign flips.

    Returns:
        A dict with the observed difference `diff`, the two-sided p-value `p` and the number
        of pairs `n`.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    obs = d.mean()
    cnt = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(d))
        if abs((signs * d).mean()) >= abs(obs):
            cnt += 1
    return {"diff": float(obs), "p": float((cnt + 1) / (n_perm + 1)), "n": len(d)}


def holm_bonferroni(pvals, alpha: float = 0.05):
    """Apply the Holm-Bonferroni correction, which controls the family-wise error rate at alpha.

    Returns:
        A list of (index, p-value, reject) tuples in the order of `pvals`.
    """
    idx = np.argsort(pvals)
    m = len(pvals)
    out = [None] * m
    reject = True
    for rank, i in enumerate(idx):
        thresh = alpha / (m - rank)
        reject = reject and (pvals[i] <= thresh)
        out[i] = (i, float(pvals[i]), bool(reject))
    return out


def benjamini_hochberg(pvals, q: float = 0.05):
    """Apply the Benjamini-Hochberg procedure, which controls the false discovery rate at q.

    Returns:
        A boolean array, aligned with `pvals`, that is True for every rejected hypothesis.
    """
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    thresh = q * (np.arange(1, m + 1)) / m
    passed = p[order] <= thresh
    k = np.where(passed)[0]
    cutoff = p[order][k.max()] if len(k) else -1
    return p <= cutoff


def confusion_vs_labels(oracle_pred, gold):
    """Return the confusion statistics of an oracle against the hidden labels of one condition.

    The sensitivity, the specificity and the signed bias (FP - FN) / N are the mechanism
    behind oracle bias. Rows with the oracle label None (an unparseable reply) are left out.

    Args:
        oracle_pred: Oracle label of each row: 0, 1 or None.
        gold: Hidden label of each row.

    Returns:
        A dict with `sensitivity`, `specificity`, `signed_bias`, the counts `fp`, `fn`, `tp`
        and `tn`, and the number of rows with a valid oracle label `n`.
    """
    o = np.asarray(oracle_pred)
    g = np.asarray(gold).astype(bool)
    valid = o != None  # noqa: E711  (None = unparseable)
    o = o[valid].astype(int)
    g = g[valid]
    tp = int((o[g] == 1).sum())
    fn = int((o[g] == 0).sum())
    fp = int((o[~g] == 1).sum())
    tn = int((o[~g] == 0).sum())
    n = tp + fn + fp + tn
    return {
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "signed_bias": (fp - fn) / max(n, 1),
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": tn,
        "n": n,
    }
