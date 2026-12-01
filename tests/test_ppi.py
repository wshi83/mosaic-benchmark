"""Tests of the estimators with simulated oracles (no API calls).

The tests check that
- a biased oracle makes the interval of the naive estimator under-cover;
- PPI, PPI++ and stratified PPI recover near-nominal coverage with a small anchor;
- the joint band for group-by covers all groups at once where per-group naive intervals
  do not.
"""

import numpy as np

from mosaic.ppi import (
    classical,
    groupby_joint_band,
    naive_oracle,
    ppi,
    ppi_pp,
    strat_ppi,
    wsr_count_ci,
)


def biased_oracle(y, fp_rate, fn_rate, rng):
    """Flip labels asymmetrically, which gives a systematic (directional) oracle bias."""
    f = y.copy().astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    f[neg[rng.random(len(neg)) < fp_rate]] = 1  # false positives
    f[pos[rng.random(len(pos)) < fn_rate]] = 0  # false negatives
    return f


def _coverage(method_fn, N=20000, prevalence=0.2, fp=0.15, fn=0.05, anchor=100, reps=300, seed0=0):
    """Return the coverage of the true count and the mean interval width over `reps` simulations."""
    hits, widths = 0, []
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        y = (rng.random(N) < prevalence).astype(int)
        truth = y.sum()
        f = biased_oracle(y, fp, fn, rng)
        a = rng.choice(N, anchor, replace=False)
        out = method_fn(f, y, a)
        hits += int(out["lo"] <= truth <= out["hi"])
        widths.append(out["hi"] - out["lo"])
    return hits / reps, float(np.mean(widths))


def test_naive_undercovers_under_bias():
    cov, _ = _coverage(lambda f, y, a: naive_oracle(f, len(f)))
    assert cov < 0.5  # biased oracle -> naive CI badly undercovers


def test_ppi_restores_coverage():
    cov, _ = _coverage(lambda f, y, a: ppi(f, f[a], y[a], len(f)))
    assert cov >= 0.88  # anchor-set rectifier restores ~nominal coverage


def test_ppipp_restores_coverage_tighter_than_classical():
    cov_ppi, w_ppi = _coverage(lambda f, y, a: ppi_pp(f, f[a], y[a], len(f)))
    cov_cl, w_cl = _coverage(lambda f, y, a: classical(y[a], len(f)))
    assert cov_ppi >= 0.88 and cov_cl >= 0.88  # both valid
    assert w_ppi < w_cl  # PPI++ tighter than labels-only


def test_fpc_variance_tighter_than_two_sample():
    """Check that the census FPC variance is valid and tighter than the two-sample variance.

    The pool is finite, with a non-negligible n/N, where the census FPC variance is strictly
    tighter than the two-sample PPI variance, which over-covers.
    """
    cn, wn = _coverage(
        lambda f, y, a: ppi(f, f[a], y[a], len(f), finite_pop=True), N=600, anchor=150, reps=400
    )
    co, wo = _coverage(
        lambda f, y, a: ppi(f, f[a], y[a], len(f), finite_pop=False), N=600, anchor=150, reps=400
    )
    assert cn >= 0.88  # FPC interval is valid (near nominal)
    assert wn < wo  # and tighter than the two-sample interval


def test_wsr_anytime_valid_at_small_anchor():
    """Check that the betting CI is finite-sample valid (>= nominal) even at a tiny anchor."""
    cov, _ = _coverage(
        lambda f, y, a: wsr_count_ci(f, f[a], y[a], len(f)), N=600, anchor=25, reps=400
    )
    assert cov >= 0.93  # anytime-valid: covers at >= nominal even at n=25


def test_ppi_unbiased_point_estimate():
    N = 30000
    ests = []
    for r in range(200):
        rr = np.random.default_rng(r)
        y = (rr.random(N) < 0.15).astype(int)
        f = biased_oracle(y, 0.2, 0.05, rr)  # heavily biased oracle
        a = rr.choice(N, 100, replace=False)
        ests.append(ppi(f, f[a], y[a], N)["count"])
        truth = y.sum()
    # The mean PPI estimate is within 5% of the truth despite an oracle with ~20% false positives.
    assert abs(np.mean(ests) - truth) / truth < 0.05


def test_strat_ppi_handles_heterogeneous_bias():
    """Check that stratified PPI keeps its coverage when the oracle bias differs by stratum."""
    N, K = 20000, 5
    hits = 0
    for r in range(200):
        rng = np.random.default_rng(r)
        strata = rng.integers(0, K, N)
        y = (rng.random(N) < 0.2).astype(int)
        truth = y.sum()
        f = y.copy()
        for s in range(K):  # stratum-specific FP rate
            m = strata == s
            neg = np.where(m & (y == 0))[0]
            f[neg[rng.random(len(neg)) < 0.05 + 0.06 * s]] = 1
        a = rng.choice(N, 150, replace=False)
        out = strat_ppi(f, strata, f[a], y[a], strata[a], N)
        hits += int(out["lo"] <= truth <= out["hi"])
    assert hits / 200 >= 0.85


def test_groupby_joint_band_simultaneous_coverage():
    """Check the family-wise coverage of the joint band.

    The true count vector falls inside all group intervals simultaneously at about the nominal
    rate.
    """
    N, G = 15000, 4
    all_in = 0
    for r in range(200):
        rng = np.random.default_rng(r)
        gold = rng.integers(0, G, N)
        # The oracle confuses adjacent groups.
        ass = gold.copy()
        flip = rng.random(N) < 0.15
        ass[flip] = (gold[flip] + 1) % G
        a = rng.choice(N, 200, replace=False)
        band = groupby_joint_band(ass, ass[a], gold[a], G, N, mass_conserve=False)
        true_counts = np.bincount(gold, minlength=G)
        inside = np.all((band["lo"] <= true_counts) & (true_counts <= band["hi"]))
        all_in += int(inside)
    # The band should give simultaneous coverage of at least the nominal 95%.
    assert all_in / 200 >= 0.90


def test_groupby_maxstat_no_wider_than_bonferroni():
    """Check that the max-statistic band is never wider than the Bonferroni band."""
    N, G = 8000, 6
    rng = np.random.default_rng(3)
    gold = rng.integers(0, G, N)
    ass = gold.copy()
    flip = rng.random(N) < 0.2
    ass[flip] = (gold[flip] + 1) % G
    a = rng.choice(N, 300, replace=False)
    bonf = groupby_joint_band(ass, ass[a], gold[a], G, N, method="bonferroni")
    mx = groupby_joint_band(ass, ass[a], gold[a], G, N, method="maxstat", seed=0)
    assert mx["width"].mean() <= bonf["width"].mean() + 1e-9


def test_groupby_mass_conservation_preserves_coverage():
    """Check that intersecting with {sum = N} keeps the truth inside and only tightens."""
    N, G = 6000, 5
    hits_mc = hits_no = 0
    for r in range(200):
        rng = np.random.default_rng(r)
        gold = rng.integers(0, G, N)
        ass = gold.copy()
        flip = rng.random(N) < 0.18
        ass[flip] = (gold[flip] + 2) % G
        a = rng.choice(N, 250, replace=False)
        tc = np.bincount(gold, minlength=G)
        b_no = groupby_joint_band(ass, ass[a], gold[a], G, N, mass_conserve=False, seed=r)
        b_mc = groupby_joint_band(ass, ass[a], gold[a], G, N, mass_conserve=True, seed=r)
        hits_no += int(np.all((b_no["lo"] <= tc) & (tc <= b_no["hi"])))
        hits_mc += int(np.all((b_mc["lo"] <= tc) & (tc <= b_mc["hi"])))
        # The mass-conserved band is never wider than the unconstrained one.
        assert np.all(b_mc["width"] <= b_no["width"] + 1e-9)
    # The projection preserves the coverage (it does not reduce it).
    assert hits_mc >= hits_no - 2


def test_sampled_pool_census_limit_and_coverage():
    """Check the census limit and the coverage of ppi_sampled_pool.

    At m = N it recovers the census PPI++ interval exactly; at m < N the two-phase variance
    keeps nominal coverage.
    """
    from mosaic.ppi import ppi_pp, ppi_sampled_pool

    rng = np.random.default_rng(3)
    N = 600
    gold = rng.binomial(1, 0.3, N)
    f = np.where(rng.random(N) < 0.85, gold, 1 - gold)
    a = rng.choice(N, 100, replace=False)
    census = ppi_pp(f, f[a], gold[a], N)
    full = ppi_sampled_pool(f, f[a], gold[a], N)
    assert abs(census["lo"] - full["lo"]) < 1e-9 and abs(census["hi"] - full["hi"]) < 1e-9
    truth = gold.sum()
    hits = 0
    for r in range(300):
        g = np.random.default_rng(r)
        sub = g.choice(N, 150, replace=False)  # oracle labels only m = N/4 rows
        anch = sub[g.choice(150, 50, replace=False)]  # gold anchor nested in the subsample
        e = ppi_sampled_pool(f[sub], f[anch], gold[anch], N)
        hits += int(e["lo"] <= truth <= e["hi"])
    assert hits / 300 >= 0.90
