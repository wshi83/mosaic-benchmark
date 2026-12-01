"""Prediction-powered inference for counts computed with an LLM oracle.

Setting: a pool of N rows; an oracle f(x) in {0, 1} that labels any row cheaply and may be
biased; a small gold anchor of n rows with true labels y. The functions estimate the true
count of positives with confidence intervals that stay valid when the oracle is biased.

Estimators from the literature:

- naive_oracle: the oracle-only mean times N (biased).
- classical: the mean of the anchor labels times N (unbiased, high variance).
- ppi: PPI (Angelopoulos et al., 2023, arXiv:2301.09633).
- ppi_pp: PPI++ (Angelopoulos et al., 2023, arXiv:2311.01453).
- strat_ppi: stratified PPI (Fisch et al., NeurIPS 2024, arXiv:2406.04291), a rectifier per
  stratum.

Estimators introduced by MOSAIC:

- groupby_joint_band: simultaneous intervals over the vector of per-group counts, with mass
  conservation (the counts sum to N).
- retrieval_ppi: PPI-corrected precision@B of a retrieved set.

Variants and finite-sample intervals:

- ppi_sampled_pool: two-phase PPI++ for an oracle that labels only a subsample of the pool.
- empirical_bernstein_mean_ci: the empirical-Bernstein interval of Maurer and Pontil (2009).
- wsr_count_ci, groupby_wsr_band: anytime-valid intervals built on the betting confidence
  sequences of Waudby-Smith and Ramdas (2021).

The finite-population variances are the classical results for sampling without replacement
(Cochran, 1977), and asymptotic normality rests on the finite-population central limit theorem
(Hajek, 1960).

Everything is NumPy and SciPy only and is tested offline with simulated oracles.
"""

import numpy as np
from scipy import stats as sps

# Scalar estimators: each estimates the true mean theta = (1/N) sum_i y_i, and the count is
# N * theta. The inputs are f_pool, the oracle labels on the full pool (length N; cheap,
# biased), f_anchor, the oracle labels on the anchor rows (length n), and y_anchor, the gold
# labels on the anchor rows (length n).


def _z(level):
    return sps.norm.ppf(1 - (1 - level) / 2)


def naive_oracle(f_pool, N, level=0.95):
    """Estimate the count from the oracle labels alone.

    The estimate is theta_hat = mean(f_pool), with a normal interval. It is biased when the
    oracle is, and the interval ignores the oracle's error.

    Args:
        f_pool: Oracle labels (0 or 1) of the pool rows.
        N: Number of rows in the pool.
        level: Confidence level of the interval.

    Returns:
        A dict with the estimate `count`, the interval bounds `lo` and `hi` (clipped to
        [0, N]) and `N`.
    """
    p = float(np.mean(f_pool))
    se = np.sqrt(p * (1 - p) / len(f_pool))
    z = _z(level)
    return _pack(p * N, (p - z * se) * N, (p + z * se) * N, N)


def classical(y_anchor, N, level=0.95):
    """Estimate the count from the gold anchor labels alone.

    The anchor is a without-replacement sample of the N-row pool, so the estimator carries the
    same finite-population correction (1 - n/N) as the census PPI estimator. This makes the
    PPI++/classical variance ratio exactly 1 - rho^2, where rho is the correlation between the
    oracle labels and the gold labels. The interval uses a t quantile with n - 1 degrees of
    freedom.

    Args:
        y_anchor: Gold labels (0 or 1) of the n anchor rows.
        N: Number of rows in the pool.
        level: Confidence level of the interval.

    Returns:
        A dict with the estimate `count`, the interval bounds `lo` and `hi` (clipped to
        [0, N]) and `N`.
    """
    y = np.asarray(y_anchor, float)
    n = len(y)
    p = float(np.mean(y))
    s2 = p * (1 - p) if n > 1 else 0.25
    s2 = max(s2, 0.5 / max(n, 1))  # same continuity floor as ppi()
    fpc = max(1.0 - n / N, 0.0)
    se = np.sqrt(fpc * s2 / n)
    q = sps.t.ppf(1 - (1 - level) / 2, df=max(n - 1, 1))
    return _pack(p * N, (p - q * se) * N, (p + q * se) * N, N)


def ppi(f_pool, f_anchor, y_anchor, N, level=0.95, lam=1.0, finite_pop=True):
    """Estimate a count in a finite pool with PPI or PPI++ and return its interval.

    The tuned form (PPI++) is

        theta(lam) = lam * mean(f_pool) + (mean(y_anchor) - lam * mean(f_anchor)).

    With lam = 1 it is plain PPI: mean(f_pool) - (mean(f_anchor) - mean(y_anchor)), the
    oracle's pool mean minus the rectifier (the bias estimated on the gold anchor). A tuned lam
    (`ppi_pp`) minimizes the variance, and lam = 0 collapses to the classical
    anchor-labels-only estimator.

    Variance with finite_pop=True (the census model of the benchmark): the oracle labels the
    entire N-row pool, so its pool sum has zero sampling variance, and the only randomness is
    the without-replacement gold anchor A. Writing g_i = y_i - lam * f_i,
    theta = lam * mean(f_pool) + mean_A(g), so

        Var(theta) = (1 - n/N) * Var_pool(g) / n          (FPC, rectifier only),

    estimated by the anchor sample variance of g. Compared with the form for two independent
    samples, this drops the pool term lam^2 * Var(f_pool) / N, which is spurious here, and
    adds the finite-population correction. The estimator is design-unbiased with this
    variance (the classical results of Cochran for sampling without replacement) and
    asymptotically normal by the finite-population central limit theorem of Hajek. A
    continuity floor of 0.5/n on the sample variance of g prevents degenerate zero-width
    intervals when the anchor rectifier is constant; `wsr_count_ci` provides the anytime-valid
    interval for small n.

    Args:
        f_pool: Oracle labels of all N pool rows.
        f_anchor: Oracle labels of the n anchor rows.
        y_anchor: Gold labels of the n anchor rows.
        N: Number of rows in the pool.
        level: Confidence level of the interval.
        lam: Weight of the oracle term: 1 for PPI, 0 for the classical estimator.
        finite_pop: If True, use the census variance above with a t quantile (n - 1 degrees
            of freedom). If False, use the two-sample PPI++ variance,
            lam^2 * Var(f_pool) / N + Var_A(g) / n, with a normal quantile.

    Returns:
        A dict with the estimate `count`, the interval bounds `lo` and `hi` (clipped to
        [0, N]) and `N`.
    """
    f_pool = np.asarray(f_pool, float)
    f_a = np.asarray(f_anchor, float)
    y_a = np.asarray(y_anchor, float)
    Nn, n = len(f_pool), len(f_a)
    theta = lam * np.mean(f_pool) + (np.mean(y_a) - lam * np.mean(f_a))
    theta = min(max(theta, 0.0), 1.0)
    g = y_a - lam * f_a
    var_g = np.var(g, ddof=1) if n > 1 else 0.25
    var_g = max(var_g, 0.5 / max(n, 1))  # continuity floor: rescues zero-variance anchors
    if finite_pop:
        fpc = max(1.0 - n / Nn, 0.0)
        var = fpc * var_g / n
        q = sps.t.ppf(1 - (1 - level) / 2, df=max(n - 1, 1))  # estimated var -> t quantile
    else:
        var = lam**2 * np.var(f_pool, ddof=1) / Nn + var_g / n
        q = _z(level)
    se = np.sqrt(var)
    return _pack(theta * N, (theta - q * se) * N, (theta + q * se) * N, N)


def ppi_pp(f_pool, f_anchor, y_anchor, N, level=0.95):
    """Estimate a count with PPI++: PPI with the lambda that minimizes the variance.

    The weight lambda is estimated on the anchor as the regression coefficient
    Cov(f_anchor, y_anchor) / Var(f_anchor), clipped to [0, 1]. It is 1 when the anchor has
    fewer than two rows or constant oracle labels. The estimate and the interval are those of
    `ppi` with this lambda and the census variance.

    Args:
        f_pool: Oracle labels of all N pool rows.
        f_anchor: Oracle labels of the n anchor rows.
        y_anchor: Gold labels of the n anchor rows.
        N: Number of rows in the pool.
        level: Confidence level of the interval.

    Returns:
        The dict of `ppi`, with the tuned weight added as `lambda`.
    """
    f_a = np.asarray(f_anchor, float)
    y_a = np.asarray(y_anchor, float)
    n = len(f_a)
    if n > 1 and np.var(f_a, ddof=1) > 0:
        # Variance-minimizing lambda of the census model: theta = lam * mean(f_pool) +
        # mean_A(y - lam * f) has a variance proportional to Var(y - lam * f), so the minimizer
        # is the regression coefficient lam* = Cov(f_a, y_a) / Var(f_a), clipped to [0, 1].
        cov = np.cov(f_a, y_a, ddof=1)[0, 1]
        lam = float(np.clip(cov / (np.var(f_a, ddof=1) + 1e-12), 0.0, 1.0))
    else:
        lam = 1.0
    out = ppi(f_pool, f_anchor, y_anchor, N, level=level, lam=lam)
    out["lambda"] = lam
    return out


def ppi_sampled_pool(f_sub, f_anchor, y_anchor, N, level=0.95):
    """Estimate a count with two-phase (double-sampling) PPI++.

    This is the deployment-scale variant: the oracle labels only an m-row subsample of the
    N-row pool, drawn without replacement, which removes the dominant cost term of the census,
    and the n-row gold anchor is drawn without replacement inside those m rows.

    The estimator is theta(lam) = lam * mean(f_sub) + (mean(y_A) - lam * mean(f_A)), with lam
    tuned as in `ppi_pp`. Conditional on the oracle subsample,
    E[theta | subsample] = mean_m(y), so the exact two-phase variance is

        Var(theta) = (1/m - 1/N) * S_y^2 + (1/n - 1/m) * S_g^2,   g = y - lam * f,

    the classical variance of the regression estimator under double sampling (Cochran). At
    m = N it recovers the census interval of `ppi_pp` exactly. Both pool variances are
    estimated on the anchor, the only place where y is observed, with the same continuity
    floor and t quantile as `ppi`.

    Args:
        f_sub: Oracle labels of the m subsampled rows.
        f_anchor: Oracle labels of the n anchor rows, which lie inside the subsample.
        y_anchor: Gold labels of the n anchor rows.
        N: Number of rows in the pool.
        level: Confidence level of the interval.

    Returns:
        A dict with the estimate `count`, the interval bounds `lo` and `hi` (clipped to
        [0, N]), `N`, the tuned weight `lambda` and the subsample size `m`.
    """
    f_s = np.asarray(f_sub, float)
    f_a = np.asarray(f_anchor, float)
    y_a = np.asarray(y_anchor, float)
    m, n = len(f_s), len(f_a)
    if n > 1 and np.var(f_a, ddof=1) > 0:
        cov = np.cov(f_a, y_a, ddof=1)[0, 1]
        lam = float(np.clip(cov / (np.var(f_a, ddof=1) + 1e-12), 0.0, 1.0))
    else:
        lam = 1.0
    theta = lam * np.mean(f_s) + (np.mean(y_a) - lam * np.mean(f_a))
    theta = min(max(theta, 0.0), 1.0)
    g = y_a - lam * f_a
    var_g = max(np.var(g, ddof=1) if n > 1 else 0.25, 0.5 / max(n, 1))
    var_y = max(np.var(y_a, ddof=1) if n > 1 else 0.25, 0.5 / max(n, 1))
    var = max(1.0 / m - 1.0 / N, 0.0) * var_y + max(1.0 / n - 1.0 / m, 0.0) * var_g
    q = sps.t.ppf(1 - (1 - level) / 2, df=max(n - 1, 1))
    se = np.sqrt(var)
    out = _pack(theta * N, (theta - q * se) * N, (theta + q * se) * N, N)
    out["lambda"] = lam
    out["m"] = m
    return out


def empirical_bernstein_mean_ci(x, level=0.95):
    """Return the Maurer-Pontil empirical-Bernstein interval for the mean of x in [0, 1].

    The interval is valid at every fixed n. It is used as the optional worst-case floor of
    `wsr_count_ci` and is nearly vacuous at tiny n.

    Args:
        x: Observations in [0, 1].
        level: Confidence level of the interval.

    Returns:
        The bounds (lo, hi), clipped to [0, 1]; (0, 1) when x has fewer than two values.
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return 0.0, 1.0
    a = np.log(2.0 / (1.0 - level))
    v = np.var(x, ddof=1)
    half = np.sqrt(2.0 * v * a / n) + 7.0 * a / (3.0 * (n - 1))
    m = float(np.mean(x))
    return max(m - half, 0.0), min(m + half, 1.0)


def _wsr_mean_ci(x, level=0.95, grid=600, N_pop=None):
    """Return the Waudby-Smith-Ramdas anytime-valid betting interval for the mean of x in [0, 1].

    The bets are the predictable plug-in empirical-Bernstein bets
    lambda_t = sqrt(2 ln(2/alpha) / (n * sigma2_{t-1})), truncated to (0, 3/4] to keep the
    capital positive (|x - m| <= 1). A candidate mean m is in the interval iff the hedged
    capital never reaches 1/alpha (Ville's inequality). The hedged capital is the average of
    the two one-sided betting martingales and is itself a nonnegative martingale with initial
    value 1; this is the level-(1 - alpha) hedged-capital construction of Waudby-Smith and
    Ramdas.

    When N_pop is given, x is a without-replacement sample from a population of N_pop rows,
    and the bets are placed against the conditional mean under H0,
    m_t = (N_pop * m - sum_{i<t} x_i) / (N_pop - t + 1), as in their construction for sampling
    without replacement. The confidence sequence is then exactly valid for the
    finite-population mean, and any m whose conditional mean leaves [0, 1] is rejected as
    infeasible.

    Args:
        x: Observations in [0, 1].
        level: Confidence level 1 - alpha.
        grid: Number of candidate means, equally spaced on [0, 1].
        N_pop: Size of the population from which x is drawn without replacement. With None,
            the bets are placed against the fixed mean m.

    Returns:
        The bounds (lo, hi) for the mean, widened by one grid step per side because the grid
        certifies only its own points; (0, 1) when x has fewer than two values.
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return 0.0, 1.0
    alpha = 1.0 - level
    t = np.arange(1, n + 1)
    # Predictable (shifted) running mean and variance with (1/2, 1/4) priors.
    muhat = (0.5 + np.cumsum(x)) / (t + 1.0)
    mu_prev = np.concatenate([[0.5], muhat[:-1]])
    sq = (0.25 + np.cumsum((x - mu_prev) ** 2)) / (t + 1.0)
    sig_prev = np.concatenate([[0.25], sq[:-1]])
    lam = np.sqrt(2.0 * np.log(2.0 / alpha) / (n * np.clip(sig_prev, 1e-8, None)))
    lam = np.clip(lam, 1e-6, 0.75)  # <1 keeps hedged capital 1+/-lam*(x-m) positive
    log_thresh = np.log(1.0 / alpha)
    csx_prev = np.concatenate([[0.0], np.cumsum(x)[:-1]])  # sum of first t-1 draws
    ms = np.linspace(0.0, 1.0, grid)
    step = 1.0 / (grid - 1)
    # Vectorized over the whole candidate grid: (grid, n) arrays.
    if N_pop is not None:
        mt = (N_pop * ms[:, None] - csx_prev[None, :]) / (N_pop - (t - 1))[None, :]
        feasible = ((mt >= 0.0) & (mt <= 1.0)).all(axis=1)  # else H0 impossible given prefix
        mt = np.clip(mt, 0.0, 1.0)  # clipped values only used where feasible
    else:
        mt = np.broadcast_to(ms[:, None], (grid, n))
        feasible = np.ones(grid, dtype=bool)
    r = lam[None, :] * (x[None, :] - mt)
    # The hedged capital is the average of the two one-sided capitals, tested against 1/alpha.
    lkp = np.cumsum(np.log1p(r), axis=1)
    lkm = np.cumsum(np.log1p(-r), axis=1)
    hedged_max = (np.logaddexp(lkp, lkm) - np.log(2.0)).max(axis=1)
    keep = feasible & (hedged_max < log_thresh)
    if not keep.any():
        return 0.0, 1.0
    sel = ms[keep]
    return max(float(sel.min()) - step, 0.0), min(float(sel.max()) + step, 1.0)


def wsr_count_ci(f_pool, f_anchor, y_anchor, N, level=0.95, with_eb_floor=False):
    """Return an anytime-valid, finite-sample-valid interval for the true count sum_pool(y).

    Census model: the oracle labels the whole N-row pool, so the count sum_pool(f) is known,
    and the gold anchor is a without-replacement subsample. The estimand is the pool mean of
    the rectifier d = f - y. The bets are placed on u = (d + 1)/2 in [0, 1] with the
    without-replacement betting confidence sequence (`_wsr_mean_ci` with N_pop=N), and the
    result is mapped back: the count interval is sum_pool(f) - N * [d_lo, d_hi], with the two
    bounds swapped by the sign. The interval is valid at any n, unlike the asymptotically
    normal interval of `ppi`, which under-covers when n is small.

    Args:
        f_pool: Oracle labels of all N pool rows.
        f_anchor: Oracle labels of the n anchor rows.
        y_anchor: Gold labels of the n anchor rows.
        N: Number of rows in the pool.
        level: Confidence level 1 - alpha of the interval.
        with_eb_floor: If True, intersect the betting interval with a fixed-n Maurer-Pontil
            empirical-Bernstein interval, each computed at level 1 - alpha/2. The result is
            valid at a fixed n but is no longer an anytime-valid confidence sequence, so leave
            it off wherever anytime validity is claimed.

    Returns:
        A dict with the point estimate `count` (clipped to [0, N]), the interval bounds `lo`
        (at least 0) and `hi` (at most N), and `N`.
    """
    f_pool = np.asarray(f_pool, float)
    d = np.asarray(f_anchor, float) - np.asarray(y_anchor, float)  # in {-1,0,1}
    u = (d + 1.0) / 2.0
    if with_eb_floor:
        split = 1.0 - (1.0 - level) / 2.0
        u_lo, u_hi = _wsr_mean_ci(u, level=split, N_pop=N)
        e_lo, e_hi = empirical_bernstein_mean_ci(u, level=split)
        u_lo, u_hi = max(u_lo, e_lo), min(u_hi, e_hi)
    else:
        u_lo, u_hi = _wsr_mean_ci(u, level=level, N_pop=N)
    d_lo, d_hi = 2.0 * u_lo - 1.0, 2.0 * u_hi - 1.0
    sum_f = float(np.sum(f_pool))
    lo = sum_f - N * d_hi
    hi = sum_f - N * d_lo
    point = sum_f - N * float(np.mean(d))
    return {"count": min(max(point, 0.0), N), "lo": max(lo, 0.0), "hi": min(hi, N), "N": N}


def strat_ppi(f_pool, strata_pool, f_anchor, y_anchor, strata_anchor, N, level=0.95):
    """Estimate a count with stratified PPI: per-stratum rectifiers combined by population weight.

    The estimator handles an oracle bias that differs across strata, and it accepts the
    k-means strata of the aggregation kernel as they are. A stratum with fewer than two anchor
    rows gets no correction. The interval is normal, with a pool term and a rectifier term per
    stratum.

    Args:
        f_pool: Oracle labels of the pool rows.
        strata_pool: Stratum id of each pool row.
        f_anchor: Oracle labels of the anchor rows.
        y_anchor: Gold labels of the anchor rows.
        strata_anchor: Stratum id of each anchor row.
        N: Number of rows in the pool.
        level: Confidence level of the interval.

    Returns:
        A dict with the estimate `count`, the interval bounds `lo` and `hi` (clipped to
        [0, N]) and `N`.
    """
    f_pool = np.asarray(f_pool, float)
    sp = np.asarray(strata_pool)
    f_a = np.asarray(f_anchor, float)
    y_a = np.asarray(y_anchor, float)
    sa = np.asarray(strata_anchor)
    strata = np.unique(sp)
    theta, var = 0.0, 0.0
    for s in strata:
        w = np.mean(sp == s)  # population weight of stratum
        fp_s = f_pool[sp == s]
        m_fa = sa == s
        if m_fa.sum() >= 2:
            rect = np.mean(f_a[m_fa]) - np.mean(y_a[m_fa])
            v_rect = np.var(f_a[m_fa] - y_a[m_fa], ddof=1) / m_fa.sum()
        else:  # fewer than two anchor rows in the stratum: no correction
            rect, v_rect = 0.0, 0.25 / max(m_fa.sum(), 1)
        th_s = np.mean(fp_s) - rect if len(fp_s) else 0.0
        v_pool = np.var(fp_s, ddof=1) / len(fp_s) if len(fp_s) > 1 else 0.0
        theta += w * th_s
        var += (w**2) * (v_pool + v_rect)
    theta = min(max(theta, 0.0), 1.0)
    se = np.sqrt(var)
    z = _z(level)
    return _pack(theta * N, (theta - z * se) * N, (theta + z * se) * N, N)


# Group-by: joint confidence bands over a vector of counts.


def groupby_joint_band(
    assign_pool,
    assign_anchor,
    gold_anchor,
    n_groups,
    N,
    level=0.95,
    method="maxstat",
    mass_conserve=True,
    nsim=2000,
    seed=0,
):
    """Return simultaneous intervals for the per-group counts that are valid under oracle bias.

    For each group g the one-vs-rest PPI estimator (lam = 1) is

        theta_g = mean(1[assign_pool = g]) - (mean(1[assign_anchor = g]) - mean(1[gold = g])).

    The estimators stack into a jointly asymptotically normal vector with covariance

        Sigma = Sigma_pool / N_p + Sigma_rect / n   (the two terms are independent),

    where N_p and n are the numbers of pool and anchor rows, Sigma_pool is the multinomial
    covariance of the oracle one-vs-rest indicators on the pool, and Sigma_rect is that of the
    per-group rectifiers on the anchor. Sigma_pool has non-positive off-diagonals (a row in
    group g is not in g'), but Sigma_rect can have positive ones. The Bonferroni split is
    valid either way, and the max-statistic critical value is capped at the Bonferroni value.

    Args:
        assign_pool: Oracle group of each pool row, an integer in [0, n_groups).
        assign_anchor: Oracle group of each anchor row.
        gold_anchor: True group of each anchor row.
        n_groups: Number of groups G.
        N: Number of rows in the pool.
        level: Family-wise confidence level 1 - alpha.
        method: Rule for the critical value. "bonferroni" uses z_{1-alpha/(2G)} (union bound;
            over-covers). "maxstat" uses the (1 - alpha) quantile of max_g |Z_g| / se_g for
            Z ~ N(0, Sigma); it accounts for the correlation across groups and gives the same
            family-wise coverage with a strictly smaller critical value (tighter intervals).
            "marginal" uses z_{1-alpha/2} for every group, with no multiplicity correction.
        mass_conserve: If True, intersect the band with the hyperplane {sum_g c_g = N}. The
            true count vector lies exactly on this hyperplane, so the intersection retains the
            truth and can only tighten each interval. The constrained interval for g is
            [max(lo_g, N - sum_{g' != g} hi_{g'}), min(hi_g, N - sum_{g' != g} lo_{g'})].
        nsim: Number of Gaussian draws that estimate the max-statistic quantile.
        seed: Seed of those draws.

    Returns:
        A dict with the per-group arrays `counts` (point estimates), `lo`, `hi`, `width` and
        `se` (standard errors of the counts), the critical value `q`, and `method`, `level`
        and `n_groups`.

    Raises:
        ValueError: If `method` is none of the three names.
    """
    assign_pool = np.asarray(assign_pool)
    assign_anchor = np.asarray(assign_anchor)
    gold = np.asarray(gold_anchor)
    Np = len(assign_pool)
    na = len(assign_anchor)
    G = n_groups

    # One-vs-rest indicator matrices: pool (Np x G), anchor rectifier (na x G).
    Fp = (assign_pool[:, None] == np.arange(G)).astype(float)
    Fa = (assign_anchor[:, None] == np.arange(G)).astype(float)
    Ya = (gold[:, None] == np.arange(G)).astype(float)
    D = Fa - Ya  # per-group rectifier residual

    theta = np.clip(Fp.mean(0) - D.mean(0), 0, 1)  # PPI point estimate (proportion)
    cov_pool = np.cov(Fp, rowvar=False, ddof=1) / Np if Np > 1 else np.zeros((G, G))
    cov_rect = np.cov(D, rowvar=False, ddof=1) / na if na > 1 else np.eye(G) * 0.25 / max(na, 1)
    Sigma = np.atleast_2d(cov_pool) + np.atleast_2d(cov_rect)
    se = np.sqrt(np.clip(np.diag(Sigma), 1e-12, None))

    if method == "marginal":
        q = _z(level)  # per-group level, no multiplicity correction
    elif method == "bonferroni":
        q = _z(1 - (1 - level) / G)
    elif method == "maxstat":
        # Gaussian-multiplier simulation of the joint max-|t| statistic.
        d = np.diag(1.0 / se)
        R = d @ Sigma @ d  # correlation matrix
        R = (R + R.T) / 2 + 1e-9 * np.eye(G)
        L = np.linalg.cholesky(R)
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((nsim, G)) @ L.T  # ~ N(0, R)
        M = np.max(np.abs(Z), axis=1)
        # Cap at the Bonferroni value: q^max <= q^Bonf holds in population, and the cap enforces
        # it in every run. This removes Monte Carlo overshoot in the near-independent regime,
        # where the true gap is below the standard error of the simulation.
        q = min(float(np.quantile(M, level)), _z(1 - (1 - level) / G))
    else:
        raise ValueError(f"unknown method {method!r}")

    centers = theta * N
    los = np.maximum((theta - q * se) * N, 0)
    his = np.minimum((theta + q * se) * N, N)

    if mass_conserve:
        # Intersect the hyper-rectangle band with {sum = N}: the truth is on it, so this
        # preserves coverage and only tightens.
        sum_hi, sum_lo = his.sum(), los.sum()
        clo = np.maximum(los, N - (sum_hi - his))
        chi = np.minimum(his, N - (sum_lo - los))
        los, his = np.minimum(clo, chi), np.maximum(clo, chi)
        los = np.maximum(los, 0)
        his = np.minimum(his, N)

    return {
        "counts": centers,
        "lo": los,
        "hi": his,
        "width": his - los,
        "q": q if method != "bonferroni" else float(q),
        "method": method,
        "se": se * N,
        "level": level,
        "n_groups": G,
    }


def groupby_wsr_band(
    assign_pool, assign_anchor, gold_anchor, n_groups, N, level=0.95, mass_conserve=True
):
    """Return an anytime-valid band for the per-group counts from per-group betting intervals.

    Each group gets the anytime-valid count interval of `wsr_count_ci` at the Bonferroni-split
    level 1 - (1 - level)/G, and the band is then intersected with the mass-conservation
    hyperplane.

    The band of `groupby_joint_band` is Gaussian and valid only asymptotically in the
    per-group anchor count, so it under-covers when groups are numerous and anchors sparse.
    This band is valid at any per-group anchor count by Ville's inequality, at a width
    premium: it is the safe fallback in the sparse regime.

    Args:
        assign_pool: Oracle group of each pool row, an integer in [0, n_groups).
        assign_anchor: Oracle group of each anchor row.
        gold_anchor: True group of each anchor row.
        n_groups: Number of groups G.
        N: Number of rows in the pool.
        level: Family-wise confidence level.
        mass_conserve: If True, intersect the band with the hyperplane {sum_g c_g = N}, as in
            `groupby_joint_band`.

    Returns:
        A dict with the per-group arrays `counts` (point estimates), `lo`, `hi` and `width`,
        and `level` and `n_groups`.
    """
    assign_pool = np.asarray(assign_pool)
    assign_anchor = np.asarray(assign_anchor)
    gold = np.asarray(gold_anchor)
    G = n_groups
    per = 1 - (1 - level) / G
    centers = np.zeros(G)
    los = np.zeros(G)
    his = np.zeros(G)
    for g in range(G):
        fp = (assign_pool == g).astype(int)
        fa = (assign_anchor == g).astype(int)
        ya = (gold == g).astype(int)
        r = wsr_count_ci(fp, fa, ya, N, level=per)
        centers[g], los[g], his[g] = r["count"], r["lo"], r["hi"]
    if mass_conserve:
        sum_hi, sum_lo = his.sum(), los.sum()
        clo = np.maximum(los, N - (sum_hi - his))
        chi = np.minimum(his, N - (sum_lo - los))
        los, his = np.minimum(clo, chi), np.maximum(clo, chi)
        los = np.maximum(los, 0)
        his = np.minimum(his, N)
    return {
        "counts": centers,
        "lo": los,
        "hi": his,
        "width": his - los,
        "level": level,
        "n_groups": G,
    }


# Retrieval: precision@B as a PPI-corrected proportion.


def retrieval_ppi(
    retrieved_oracle,
    retrieved_gold_anchor,
    anchor_in_retrieved,
    B,
    n_positives_est=None,
    level=0.95,
):
    """Estimate precision@B of a retrieved set with PPI and return its interval.

    The oracle's judgments over the retrieved rows are corrected with a gold anchor, a subset
    of the retrieved rows. The interval is normal, with the variance of the oracle's precision
    plus the variance of the rectifier.

    Args:
        retrieved_oracle: Oracle labels (0 or 1) of the B retrieved rows.
        retrieved_gold_anchor: Gold labels of the anchor rows.
        anchor_in_retrieved: Positions, within the retrieved rows, of the rows that have a gold
            label.
        B: Number of retrieved rows. The computation does not use it.
        n_positives_est: Not used.
        level: Confidence level of the interval.

    Returns:
        A dict with the estimate `precision` and the interval bounds `lo` and `hi`, clipped to
        [0, 1].
    """
    fo = np.asarray(retrieved_oracle, float)
    idx = np.asarray(anchor_in_retrieved, int)
    ya = np.asarray(retrieved_gold_anchor, float)
    rect = (np.mean(fo[idx]) - np.mean(ya)) if len(idx) else 0.0
    prec = float(np.clip(np.mean(fo) - rect, 0, 1))
    v = np.var(fo, ddof=1) / len(fo) + (
        np.var(fo[idx] - ya, ddof=1) / len(idx) if len(idx) > 1 else 0.25 / max(len(idx), 1)
    )
    se = np.sqrt(v)
    z = _z(level)
    return {"precision": prec, "lo": max(prec - z * se, 0), "hi": min(prec + z * se, 1)}


def _pack(count, lo, hi, N):
    return {"count": float(count), "lo": float(max(lo, 0)), "hi": float(min(hi, N)), "N": N}
