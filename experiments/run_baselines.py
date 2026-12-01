"""Comparison of count estimators at a gold anchor.

PPI++ and the WSR betting interval are compared with prior-correction and doubly-robust
estimators from the quantification literature:
  (a) adjusted count, i.e. classify-and-count with prior correction (Forman, 2008);
  (b) EM prior correction (Saerens, Latinne and Decaestecker, 2002);
  (c) BBSE, black-box shift estimation (Lipton et al., 2018);
  (d) AIPW, the doubly-robust count for a binary oracle;
  (e) the exact label-only interval: the anchor is a simple random sample of n rows
      without replacement from the N-row pool, so its positive count is
      k ~ Hypergeom(N, K, n), and the 95% interval for K is the set of K that a two-sided
      exact test (alpha/2 per tail) does not reject;
and with the naive oracle-only and classical anchor-only estimators.

The library estimators (naive_oracle, classical, ppi, ppi_pp, wsr_count_ci) are imported
from mosaic.ppi; the five estimators above are implemented here.

For every estimator the script records coverage of the true count and mean interval width
at anchor sizes {50, 100}, on the 61 cells (results/oracle_sweep) and on the
native-prevalence pools (results/largepool), and writes one record per cell to
results/baselines.jsonl. It also checks that AIPW with a binary oracle and a uniform anchor
equals ppi(lam=1): it reports the largest absolute difference of the point estimates.

The cells are evaluated in parallel processes (--workers, 32 by default), and the
intervals of the three prior-correction estimators use --nboot bootstrap resamples (400 by
default).

Usage:
    python -m experiments.run_baselines [--anchors 50 100] [--reps 1000]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy import stats as sps

from mosaic import config
from mosaic.ppi import classical, naive_oracle, ppi, ppi_pp, wsr_count_ci

SWEEP = config.RESULTS_DIR / "oracle_sweep"
LARGEPOOL = config.RESULTS_DIR / "largepool"
OUT = config.RESULTS_DIR / "baselines.jsonl"

# The native-prevalence (rare-event) pools; each file holds {row_id, gold, oracle} per row.
LARGEPOOL_CONDS = [
    "civil_comments_toxic",
    "inat_bird",
    "speech_number",
    "amazon_dissatisfied",
    "goemotions_gratitude",
]


# The estimators implemented here. Each returns {count, lo, hi, N} and takes the oracle
# labels of the whole pool (f_pool, length N), the oracle labels of the anchor rows
# (f_anchor), the gold labels of the anchor rows (y_anchor) and N; the label-only interval
# takes y_anchor and N alone. The intervals of the three prior-correction estimators come
# from a bootstrap that resamples the anchor rows.


def _anchor_confusion(f_a, y_a):
    """Estimate the oracle's TPR and FPR on the anchor (f and gold y both in {0, 1}).

    Returns:
        (TPR, FPR, number of gold positives, number of gold negatives).
    """
    f_a = np.asarray(f_a, int)
    y_a = np.asarray(y_a, int)
    pos = y_a == 1
    neg = y_a == 0
    npos, nneg = int(pos.sum()), int(neg.sum())
    tpr = float(f_a[pos].mean()) if npos else 0.0  # P(f=1 | y=1)
    fpr = float(f_a[neg].mean()) if nneg else 0.0  # P(f=1 | y=0)
    return tpr, fpr, npos, nneg


def _adjusted_count_point(p_oracle, tpr, fpr):
    """Apply the adjusted-count correction p = (p_oracle - FPR) / (TPR - FPR), clipped to [0, 1].

    Returns:
        The corrected rate and the denominator TPR - FPR.
    """
    denom = tpr - fpr
    if abs(denom) < 1e-9:
        return float(np.clip(p_oracle, 0.0, 1.0)), denom
    return float(np.clip((p_oracle - fpr) / denom, 0.0, 1.0)), denom


def adjusted_count(f_pool, f_anchor, y_anchor, N, level=0.95, nboot=400, seed=0):
    """Estimate the count by classify-and-count with prior correction (the adjusted count).

    The point estimate is the analytic correction. The interval comes from a bootstrap that
    resamples the anchor rows (preserving the {TP, FN, FP, TN} structure) and recomputes
    p_hat each time. The pool's oracle rate is treated as known (a census). The result also
    carries the denominator TPR - FPR, which signals instability when it is near zero.
    """
    f_pool = np.asarray(f_pool, int)
    f_a = np.asarray(f_anchor, int)
    y_a = np.asarray(y_anchor, int)
    p_oracle = float(f_pool.mean())
    tpr, fpr, _, _ = _anchor_confusion(f_a, y_a)
    p_hat, denom = _adjusted_count_point(p_oracle, tpr, fpr)
    n = len(f_a)
    rng = np.random.default_rng(seed)
    boots = np.empty(nboot)
    for b in range(nboot):
        idx = rng.integers(0, n, n)  # nonparametric anchor bootstrap
        t, f_, _, _ = _anchor_confusion(f_a[idx], y_a[idx])
        boots[b] = _adjusted_count_point(p_oracle, t, f_)[0]
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, a) * N, np.quantile(boots, 1 - a) * N
    return {
        "count": p_hat * N,
        "lo": float(max(lo, 0)),
        "hi": float(min(hi, N)),
        "N": N,
        "denom": denom,
    }


def saerens_em(f_pool, f_anchor, y_anchor, N, level=0.95, nboot=400, seed=0, iters=60, tol=1e-8):
    """Estimate the count by the Saerens-Latinne-Decaestecker EM prior correction.

    The binary oracle emits a hard label f in {0, 1}; its class-conditional likelihoods are
    the anchor confusion P(f|y), one vector per class: [P(f=0|y=0) = 1-FPR,
    P(f=1|y=0) = FPR] for y=0 and [P(f=0|y=1) = 1-TPR, P(f=1|y=1) = TPR] for y=1. Starting
    from the anchor prior P(y=1), the EM fixed point that re-weights the source posteriors
    to the pool's observed distribution of f is iterated until the prior converges. The
    bootstrap interval resamples the anchor (re-estimating both the likelihood matrix and
    the starting prior) and re-runs EM.
    """
    f_pool = np.asarray(f_pool, int)
    f_a = np.asarray(f_anchor, int)
    y_a = np.asarray(y_anchor, int)
    # Observed pool distribution of the hard oracle label f in {0, 1}.
    obs = np.array([float((f_pool == 0).mean()), float((f_pool == 1).mean())])

    def _em(fa, ya):
        tpr, fpr, npos, nneg = _anchor_confusion(fa, ya)
        # P(f | y), with columns y=0, y=1 and rows f=0, f=1.
        L = np.array([[1 - fpr, 1 - tpr], [fpr, tpr]])
        prior_src = np.array([1 - float(ya.mean()), float(ya.mean())])  # source P(y)
        if prior_src[1] in (0.0, 1.0):
            prior_src = np.clip(prior_src, 1e-6, 1 - 1e-6)
        prior = prior_src.copy()
        for _ in range(iters):
            # Source posterior P(y|f) for each observed f.
            post_src = L * prior_src[None, :]
            post_src = post_src / np.clip(post_src.sum(1, keepdims=True), 1e-12, None)
            # Adapt the posterior to the current prior (the Saerens-Latinne-Decaestecker
            # re-weighting).
            w = prior / np.clip(prior_src, 1e-12, None)
            post = post_src * w[None, :]
            post = post / np.clip(post.sum(1, keepdims=True), 1e-12, None)
            # E-step over the pool's observed distribution of f, which gives the next prior.
            new_prior = (obs[:, None] * post).sum(0)
            new_prior = new_prior / new_prior.sum()
            if np.abs(new_prior - prior).max() < tol:
                prior = new_prior
                break
            prior = new_prior
        return float(np.clip(prior[1], 0.0, 1.0))

    p_hat = _em(f_a, y_a)
    n = len(f_a)
    rng = np.random.default_rng(seed)
    boots = np.empty(nboot)
    for b in range(nboot):
        idx = rng.integers(0, n, n)
        boots[b] = _em(f_a[idx], y_a[idx])
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, a) * N, np.quantile(boots, 1 - a) * N
    return {"count": p_hat * N, "lo": float(max(lo, 0)), "hi": float(min(hi, N)), "N": N}


def bbse(f_pool, f_anchor, y_anchor, N, level=0.95, nboot=400, seed=0):
    """Estimate the count by black-box shift estimation (BBSE) for the binary oracle.

    The anchor confusion matrix C (C[i,j] = P(f=i | y=j) * P(y=j) on the anchor, i.e. the
    joint) is inverted and applied to the pool's observed distribution mu_f of f to recover
    the pool's label prior: w = C_anchor^{-1} mu_f_pool gives the importance weights, and the
    pool prior is P_anchor(y) * w. For the 2x2 hard-label case this is algebraically the same
    correction as the adjusted count but obtained by matrix inversion, and it inherits the
    same instability when the confusion matrix is nearly singular (det -> 0, i.e.
    TPR - FPR -> 0). The bootstrap interval resamples the anchor. If C is singular, the
    estimate falls back to the source prior.
    """
    f_pool = np.asarray(f_pool, int)
    f_a = np.asarray(f_anchor, int)
    y_a = np.asarray(y_anchor, int)
    mu_f = np.array([float((f_pool == 0).mean()), float((f_pool == 1).mean())])

    def _bbse(fa, ya):
        # Joint confusion C[i,j] = (1/n) sum 1[f=i, y=j].
        C = np.zeros((2, 2))
        for i in (0, 1):
            for j in (0, 1):
                C[i, j] = float(((fa == i) & (ya == j)).mean())
        src_prior = np.array([float((ya == 0).mean()), float((ya == 1).mean())])
        det = np.linalg.det(C)
        if abs(det) < 1e-9:
            return float(np.clip(src_prior[1], 0.0, 1.0))
        w = np.linalg.solve(C, mu_f)  # importance weights P_pool(y)/P_anchor(y)
        target = src_prior * w  # recovered pool prior (unnormalized)
        target = np.clip(target, 0.0, None)
        s = target.sum()
        if s <= 0:
            return float(np.clip(src_prior[1], 0.0, 1.0))
        return float(np.clip((target / s)[1], 0.0, 1.0))

    p_hat = _bbse(f_a, y_a)
    n = len(f_a)
    rng = np.random.default_rng(seed)
    boots = np.empty(nboot)
    for b in range(nboot):
        idx = rng.integers(0, n, n)
        boots[b] = _bbse(f_a[idx], y_a[idx])
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, a) * N, np.quantile(boots, 1 - a) * N
    return {"count": p_hat * N, "lo": float(max(lo, 0)), "hi": float(min(hi, N)), "N": N}


def aipw_count(f_pool, f_anchor, y_anchor, N, level=0.95):
    """Estimate the count by AIPW (doubly robust) for the binary oracle with a uniform anchor.

    Census model. The doubly-robust score for the pool mean theta = E[y] with outcome model
    mu(x) = f(x) (the oracle) and inclusion-into-anchor probability pi = n/N (uniform) is
        psi_i = f(x_i) + (R_i / pi) (y_i - f(x_i)),
    where R_i = 1[i in anchor]. The plug-in estimator averages psi over the pool. Because the
    oracle labels the whole pool, (1/N) sum f = mean(f_pool) is exact, and
    (1/N) sum (R/pi)(y - f) is the mean of (y - f) over the anchor. Hence
        theta_AIPW = mean(f_pool) + mean_anchor(y - f) = mean(f_pool) - (mean_a(f) - mean_a(y)),
    which is exactly PPI with lam=1. The variance is the anchor variance of the rectifier
    (y - f) with the finite-population correction, identical to ppi(lam=1). The estimate is
    therefore computed through the influence-function form, and eval_cell() checks
    numerically that it equals ppi(lam=1).
    """
    f_pool = np.asarray(f_pool, float)
    f_a = np.asarray(f_anchor, float)
    y_a = np.asarray(y_anchor, float)
    n = len(f_a)
    theta = float(np.mean(f_pool) + np.mean(y_a - f_a))
    theta = min(max(theta, 0.0), 1.0)
    g = y_a - f_a  # rectifier (lam=1)
    var_g = np.var(g, ddof=1) if n > 1 else 0.25
    var_g = max(var_g, 0.5 / max(n, 1))  # same continuity floor as ppi()
    fpc = max(1.0 - n / N, 0.0)
    var = fpc * var_g / n  # same census FPC variance as ppi()
    q = sps.t.ppf(1 - (1 - level) / 2, df=max(n - 1, 1))
    se = np.sqrt(var)
    lo, hi = (theta - q * se) * N, (theta + q * se) * N
    return {"count": theta * N, "lo": float(max(lo, 0)), "hi": float(min(hi, N)), "N": N}


@lru_cache(maxsize=None)
def _hyper_bounds(k, n, N, level):
    """Return the exact two-sided hypergeometric confidence set for the pool's positive count K.

    Given k positives in an anchor of n rows that is a simple random sample without
    replacement from N rows, the set (alpha/2 per tail) is
        {K : P(X >= k | K) > alpha/2  and  P(X <= k | K) > alpha/2},  X ~ Hypergeom(N, K, n).
    P(X >= k | K) is increasing and P(X <= k | K) decreasing in K, so the set is an integer
    interval [K_lo, K_hi]. The function is memoized: the interval depends on the anchor only
    through k, and k <= n, so each (n, N) needs at most n + 1 evaluations.
    """
    a = (1 - level) / 2
    K = np.arange(N + 1)
    # SciPy convention: hypergeom(M=pool size, n=number of successes in the pool, N=number of
    # draws).
    upper_tail = sps.hypergeom.sf(k - 1, N, K, n)  # P(X >= k | K)
    lower_tail = sps.hypergeom.cdf(k, N, K, n)  # P(X <= k | K)
    ok = np.flatnonzero((upper_tail > a) & (lower_tail > a))
    return int(ok[0]), int(ok[-1])


def hyper_count(y_anchor, N, level=0.95):
    """Return the exact finite-sample count interval from the anchor labels alone (no oracle).

    The anchor is a uniform sample without replacement from the N-row pool, so its positive
    count is exactly hypergeometric; the interval inverts the exact test (in the manner of
    Clopper-Pearson, alpha/2 per tail) over K in 0..N. It is valid at every fixed n but not
    anytime-valid: unlike WSR it is not a confidence sequence and cannot be monitored as the
    anchor grows.
    """
    y = np.asarray(y_anchor, int)
    n, k = len(y), int(y.sum())
    lo, hi = _hyper_bounds(k, n, N, level)
    return {"count": k / n * N, "lo": float(lo), "hi": float(hi), "N": N}


# Evaluation.

EST_ORDER = ["naive", "classical", "hyper", "adjcount", "saerens", "bbse", "aipw", "ppipp", "wsr"]


def eval_cell(f_pool, gold, N, truth, anchors, reps, nboot, anchor_seed0=1000):
    """Measure coverage and mean width of every estimator at every anchor size for one cell.

    Returns:
        Three values: {anchor: {estimator: {coverage, mean_width}}}; the largest
        abs(AIPW point - ppi(lam=1) point) over the draws (the identity check); and the
        smallest denominator TPR - FPR that the adjusted count met (the instability flag).
    """
    res = {a: {e: {"hits": 0, "widths": []} for e in EST_ORDER} for a in anchors}
    aipw_ppi_maxdiff = 0.0
    adj_denoms = []
    # The naive estimator ignores the anchor, so it is deterministic: it is evaluated once
    # and its result is repeated for every draw.
    nv = naive_oracle(f_pool, N)
    naive_hit = int(nv["lo"] <= truth <= nv["hi"])
    naive_width = nv["hi"] - nv["lo"]
    for a in anchors:
        for r in range(reps):
            rng = np.random.default_rng(anchor_seed0 + r)
            idx = rng.choice(N, min(a, N), replace=False)
            fa, ya = f_pool[idx], gold[idx]
            ests = {
                "naive": nv,
                "classical": classical(ya, N),
                "hyper": hyper_count(ya, N),
                "adjcount": adjusted_count(f_pool, fa, ya, N, nboot=nboot, seed=anchor_seed0 + r),
                "saerens": saerens_em(f_pool, fa, ya, N, nboot=nboot, seed=anchor_seed0 + r),
                "bbse": bbse(f_pool, fa, ya, N, nboot=nboot, seed=anchor_seed0 + r),
                "aipw": aipw_count(f_pool, fa, ya, N),
                "ppipp": ppi_pp(f_pool, fa, ya, N),
                "wsr": wsr_count_ci(f_pool, fa, ya, N),
            }
            adj_denoms.append(ests["adjcount"]["denom"])
            # Identity check: the AIPW point estimate against that of ppi(lam=1).
            ppi1 = ppi(f_pool, fa, ya, N, lam=1.0)
            aipw_ppi_maxdiff = max(aipw_ppi_maxdiff, abs(ests["aipw"]["count"] - ppi1["count"]))
            for e in EST_ORDER:
                rr = ests[e]
                res[a][e]["hits"] += int(rr["lo"] <= truth <= rr["hi"])
                res[a][e]["widths"].append(rr["hi"] - rr["lo"])
    # Replace the naive entries with the single deterministic evaluation, which does not
    # depend on the anchor.
    for a in anchors:
        res[a]["naive"]["hits"] = naive_hit * reps
        res[a]["naive"]["widths"] = [naive_width] * reps
    out = {}
    for a in anchors:
        out[a] = {}
        for e in EST_ORDER:
            h = res[a][e]["hits"]
            out[a][e] = {"coverage": h / reps, "mean_width": float(np.mean(res[a][e]["widths"]))}
    return out, aipw_ppi_maxdiff, float(np.min(adj_denoms)) if adj_denoms else None


def load_balanced():
    """Yield (cond, model, f_pool as int, gold, N, truth) for the 61 main-suite cells."""
    for path in sorted(SWEEP.glob("*.jsonl")):
        if path.name.endswith(".pool.json"):
            continue
        cond = path.stem
        rows = [json.loads(l) for l in open(path)]
        gold = np.array([r["gold"] for r in rows])
        models = sorted({m for r in rows for m in r["labels"]})
        N, truth = len(gold), int(gold.sum())
        for m in models:
            f = np.array([r["labels"].get(m) for r in rows], dtype=object)
            valid = np.array([x is not None for x in f])
            if valid.sum() < 0.8 * N:
                continue
            ff = np.where(valid, f, 0).astype(int)
            yield cond, m, ff, gold, N, truth


def load_largepool():
    """Yield (cond, 'gpt-5.4-nano', f_pool as int, gold, N, truth) for the rare-event subset."""
    for cond in LARGEPOOL_CONDS:
        path = LARGEPOOL / f"{cond}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path)]
        gold = np.array([r["gold"] for r in rows])
        f = np.array([r["oracle"] for r in rows], dtype=object)
        valid = np.array([x is not None for x in f])
        N = len(gold)
        if valid.sum() < 0.8 * N:
            continue
        ff = np.where(valid, f, 0).astype(int)
        truth = int(gold.sum())
        yield cond, "gpt-5.4-nano", ff, gold, N, truth


def _worker(job):
    """Evaluate one cell in a worker process and return its result record.

    Args:
        job: The tuple (block, cond, model, ff, gold, N, truth, anchors, reps, nboot).
    """
    (block, cond, model, ff, gold, N, truth, anchors, reps, nboot) = job
    out, maxdiff, min_denom = eval_cell(ff, gold, N, truth, anchors, reps, nboot)
    return {
        "block": block,
        "condition": cond,
        "model": model,
        "N": N,
        "truth": truth,
        "prevalence": truth / N,
        "aipw_ppi_maxdiff": maxdiff,
        "adjcount_min_denom": min_denom,
        "anchors": {str(a): out[a] for a in anchors},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--nboot", type=int, default=400)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()

    jobs = []
    for block, loader in [("balanced", load_balanced), ("largepool", load_largepool)]:
        for cond, model, ff, gold, N, truth in loader():
            jobs.append(
                (block, cond, model, ff, gold, N, truth, args.anchors, args.reps, args.nboot)
            )
    print(
        f"dispatching {len(jobs)} cells over {args.workers} workers "
        f"(reps={args.reps}, nboot={args.nboot})",
        flush=True,
    )

    global_maxdiff = 0.0
    a0 = args.anchors[-1]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(_worker, jobs):
            records.append(rec)
            global_maxdiff = max(global_maxdiff, rec["aipw_ppi_maxdiff"])
            out0 = rec["anchors"][str(a0)]
            line = " ".join(f"{e}={out0[e]['coverage']:.2f}" for e in EST_ORDER)
            md = rec["adjcount_min_denom"]
            print(
                f"  [{rec['block']:9s}] {rec['condition']:24s} {rec['model']:16s} "
                f"prev={rec['prevalence']:.1%} @{a0} {line} | denom={md:.3f} "
                f"aipw|ppi diff={rec['aipw_ppi_maxdiff']:.2e}",
                flush=True,
            )

    # Write in a deterministic order: block, condition, model.
    records.sort(key=lambda r: (r["block"] != "balanced", r["condition"], r["model"]))
    with open(OUT, "w") as fo:
        for rec in records:
            fo.write(json.dumps(rec) + "\n")

    print(f"\nGLOBAL AIPW vs ppi(lam=1) max abs point diff: {global_maxdiff:.3e}", flush=True)
    print(f"done -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
