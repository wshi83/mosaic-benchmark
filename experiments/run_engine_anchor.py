"""UQE with the gold anchor nested in its budgeted sample.

The anchor studies label whole pools with the oracle, while an engine spends a budget B of
oracle calls. This script combines the two: it runs the aggregation kernel of UQE (Dai et
al., 2024) in mosaic/kernels/aggregation.py (K=10 k-means strata, proportional stratified
sample of B rows, self-normalized stratified estimator, design-respecting bootstrap interval)
on each of the five native-prevalence pools, and then draws the gold anchor inside the
engine's B sampled rows. This is the two-phase design of mosaic.ppi.ppi_sampled_pool (oracle
labels on a subsample, the gold anchor nested in it) with the engine's sample as phase 1.

No oracle calls are needed. results/largepool/<cond>.jsonl holds a full oracle census of each
pool (gpt-5.4-nano on text/image, gpt-audio-mini on audio; one deterministic cached verdict
per (row, prompt)) plus the hidden gold label. Running the engine on the pool is therefore
the same as sampling rows and reading their cached verdicts; no oracle client is imported and
sockets are disabled for the whole run. Embeddings come from
embeddings/ext/<dataset>/shard_*.npy, indexed by the row_id stored in the pool file (row_id =
row of data/processed/ext/<dataset>.parquet = row of the concatenated shards, as in
experiments/runner.Bench); strata are faiss k-means (K=10, seed 0, one thread) on the pool
rows' embeddings, i.e. the engine is run with the pool as its table.

Settings: pools x B in {128, 256, 512} (skipping B >= N/2) x anchor n in {50, 100} (n < B),
1000 replicates per setting, replicate r uses seed 1000+r. Per replicate:
  (a) Engine only.
      uqe_boot     the engine as run: rng = default_rng(seed); S =
                   stratified_sample(clusters, B, rng); declined verdicts dropped (as
                   aggregate_count does); estimate_mean(...)*N; 95% interval =
                   mosaic.stats.stratified_bootstrap_ci(n_boot=500, seed=seed), the call
                   that run_text.py and run_media.py make for the engine's interval.
      uqe_clt      analytic stratified normal interval on the same sample,
                   N_h^2 (1 - m_h/N_h) s_{f,h}^2 / m_h summed, z quantile (reference).
      udf_clt      the UDF engine (mosaic/baselines/udf.py: default_rng(seed).choice(N, B))
                   with a Wald interval with finite-population correction (reference; the
                   UDF engine itself emits a point only).
  (b) Engine with a nested anchor (declined verdicts scored 0, the census-study convention).
      strat2p      stratified two-phase difference estimator. Anchor: within each stratum h
                   the engine's m_h sampled rows are permuted (continuing the engine's rng)
                   and the first n_h are gold-labeled, n_h by largest-remainder allocation
                   proportional to m_h with n_h >= 1 per stratum (so the n=50 anchor is a
                   prefix of the n=100 anchor whenever the allocation is monotone; recorded).
                     c_hat = sum_h N_h [ fbar_{S_h} + (ybar_{A_h} - fbar_{A_h}) ]
                     V_hat = sum_h N_h^2 [ (1/m_h - 1/N_h) s_{y,h}^2 + (1/n_h - 1/m_h) s_{D,h}^2 ]
                   D = y - f; s^2 are anchor sample variances (ddof 1). Pooling rule: a
                   stratum with n_h < 2 takes the pooled within-stratum variance
                   sum_{n_h>=2} (n_h-1) s_h^2 / sum_{n_h>=2} (n_h-1). Floor: each s^2 is
                   floored at 0.5/n, the continuity floor of mosaic.ppi.ppi()/ppi_sampled_pool
                   translated to strata (under proportional allocation it adds the same
                   total floor N^2 * 0.5/n^2 as the unstratified estimator). Interval
                   c_hat +/- t_{n-H, .975} sqrt(V_hat), clipped to [0, N].
      strat2p_raw  the same without the continuity floor (a sensitivity check: written to
                   the results file, not shown in the table).
      uqe_ppisp    the engine's stratified sample and the same stratified anchor, fed to the
                   unstratified two-phase estimator mosaic.ppi.ppi_sampled_pool.
      udf_ppisp    the UDF engine (uniform B) with a uniform anchor nested in it (the first n
                   of the engine's uniformly ordered draw) and ppi_sampled_pool: the
                   sampled-pool estimator at m = B (cf. run_sampledpool.py, m/N >= 10%).
  (c) Reference: census PPI++ (mosaic.ppi.ppi_pp on the full oracle census) with a uniform
      n-row anchor default_rng(seed).choice(N, n), the analyze() convention of
      run_largepool.py at seeds 1000+r, and, on the same anchors, census vanilla PPI
      (mosaic.ppi.ppi, lam=1), which separates the effect of strat2p's fixed lam=1 from that of
      stratification.
Metrics per variant: gold-count coverage (with a Wilson 95% interval), mean width (rows), mean
relative error |c_hat - c*|/c*, the empirical SD of the point estimate over replicates (compare
with width / (2 * 1.96)), and the miss split (interval entirely above / below c*). Dollars:
B x the mean per-call cost of the pool's census calls, read from the cost log
(results/ledger.sqlite, tag largepool/<cond>, uncached calls) and written into the output.

Outputs:
  results/engine_anchor.jsonl       records of kind pool, engine (pool x B), anchor
                                    (pool x B x n) and summary
  outputs/tables/engine_anchor.tex  coverage of the engine's interval and of strat2p and
                                    udf_ppisp by pool and budget, the width of strat2p
                                    relative to census PPI++, and the oracle spend; written
                                    only by a run over all five pools with the default --out

Usage:
    python -m experiments.run_engine_anchor [--reps 1000] [--workers 5] [--conds ...] [--out FILE]
    python -m experiments.run_engine_anchor --table-only   # rebuild the .tex from the jsonl
"""

import argparse
import json
import socket
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats as sps

from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.conditions_media import MEDIA_CONDITIONS
from mosaic.kernels.aggregation import cluster_embeddings, estimate_mean, stratified_sample
from mosaic.ppi import ppi, ppi_pp, ppi_sampled_pool
from mosaic.stats import stratified_bootstrap_ci, wilson_ci

LARGEPOOL = config.RESULTS_DIR / "largepool"
OUT = config.RESULTS_DIR / "engine_anchor.jsonl"
TAB = config.TABLES_DIR / "engine_anchor.tex"

# The five native-prevalence pools, in the order of reanalyze_largepool.CONDS.
CONDS = [
    "civil_comments/toxic",
    "amazon/dissatisfied",
    "goemotions/gratitude",
    "inat/bird",
    "speech/number",
]
BUDGETS = (128, 256, 512)
ANCHORS = (50, 100)
SEED0 = 1000
N_BOOT = 500  # engine bootstrap size of run_text.py and run_media.py
UNDER = 0.93  # flag threshold for under-coverage
Z95 = float(sps.norm.ppf(0.975))


def _no_network():
    """Make every socket connection raise: nothing in this script may open a socket."""

    def refuse(*a, **k):
        raise RuntimeError("network disabled in run_engine_anchor")

    socket.socket.connect = refuse
    socket.create_connection = refuse


def _dataset(cond):
    c = TEXT_CONDITIONS.get(cond) or MEDIA_CONDITIONS[cond]
    return c["dataset"], c.get("modality", "text")


def _pool_embeddings(dataset, row_ids):
    """Gather the pool rows' embeddings from the dataset's shards (memory-mapped)."""
    shards = sorted((config.EMB_DIR / dataset).glob("shard_*.npy"))
    mm = [np.load(s, mmap_mode="r") for s in shards]
    off = np.cumsum([0] + [m.shape[0] for m in mm])
    sh = np.searchsorted(off, row_ids, side="right") - 1
    return np.stack([mm[s][i - off[s]] for s, i in zip(sh, row_ids)]).astype(np.float32)


def _cost_per_call(cond):
    """Return the mean USD per uncached census call of this pool (read-only ledger query)."""
    path = config.LEDGER_DB
    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        usd, k = con.execute(
            "SELECT SUM(cost_usd), COUNT(*) FROM calls WHERE tag = ? AND cached = 0",
            (f"largepool/{cond}",),
        ).fetchone()
    finally:
        con.close()
    return (usd / k) if k else None


def _alloc(m_h, n):
    """Allocate n anchor rows in proportion to m_h (largest remainder, >= 1 per stratum)."""
    q = m_h / m_h.sum() * n
    a = np.minimum(np.maximum(np.floor(q).astype(int), 1), m_h)
    while a.sum() < n:
        room = np.where(a < m_h, q - a, -np.inf)
        a[int(np.argmax(room))] += 1
    while a.sum() > n:
        over = np.where(a > 1, a - q, -np.inf)
        a[int(np.argmax(over))] -= 1
    return a


def _pooled(s2, nh):
    """Return the per-stratum variances, with the pooled variance for strata with n_h < 2."""
    ok = nh >= 2
    pooled = float(np.sum((nh[ok] - 1) * s2[ok]) / np.sum(nh[ok] - 1))
    return np.where(ok, s2, pooled)


def strat_two_phase(f, y, Nh, S_by_h, A_by_h, n, N, floor=True, level=0.95):
    """Estimate the count with the stratified two-phase difference estimator.

    The estimator, its variance, the pooling rule and the floor are defined in the module
    docstring.

    Args:
        f: Oracle labels of the pool, with declined verdicts scored 0.
        y: Gold labels of the pool.
        Nh: Stratum sizes N_h.
        S_by_h: Row indices of the engine's sample, one array per stratum.
        A_by_h: Row indices of the anchor, one array per stratum (a subset of the sample).
        n: Total anchor size.
        N: Pool size.
        floor: Whether to floor each variance at 0.5/n.
        level: Confidence level of the interval.

    Returns:
        (count, lo, hi), each clipped to [0, N].
    """
    H = len(Nh)
    mh = np.array([len(s) for s in S_by_h], float)
    nh = np.array([len(a) for a in A_by_h], float)
    fbar_S = np.array([f[s].mean() for s in S_by_h])
    Dbar_A = np.array([(y[a] - f[a]).mean() for a in A_by_h])
    s2y = np.array([y[a].var(ddof=1) if len(a) > 1 else 0.0 for a in A_by_h])
    s2d = np.array([(y[a] - f[a]).var(ddof=1) if len(a) > 1 else 0.0 for a in A_by_h])
    s2y, s2d = _pooled(s2y, nh), _pooled(s2d, nh)
    if floor:
        s2y, s2d = np.maximum(s2y, 0.5 / n), np.maximum(s2d, 0.5 / n)
    c = float(np.sum(Nh * (fbar_S + Dbar_A)))
    var = float(np.sum(Nh**2 * ((1 / mh - 1 / Nh) * s2y + (1 / nh - 1 / mh) * s2d)))
    q = float(sps.t.ppf(1 - (1 - level) / 2, df=max(n - H, 1)))
    half = q * np.sqrt(max(var, 0.0))
    c = min(max(c, 0.0), N)
    return c, max(c - half, 0.0), min(c + half, N)


def _metrics(est, lo, hi, truth):
    est, lo, hi = map(np.asarray, (est, lo, hi))
    hits = int(np.sum((lo <= truth) & (truth <= hi)))
    R = len(est)
    return {
        "cov": hits / R,
        "cov_wilson95": list(wilson_ci(hits, R)),
        "width": float(np.mean(hi - lo)),
        "rel_err": float(np.mean(np.abs(est - truth)) / truth),
        "mean_est": float(np.mean(est)),
        "sd_est": float(np.std(est, ddof=1)),
        "miss_above": float(np.mean(lo > truth)),
        "miss_below": float(np.mean(hi < truth)),
    }


class _Arm:
    def __init__(self):
        self.e, self.lo, self.hi = [], [], []

    def add(self, e, lo, hi):
        self.e.append(e)
        self.lo.append(lo)
        self.hi.append(hi)

    def metrics(self, truth):
        return _metrics(self.e, self.lo, self.hi, truth)


def run_pool(cond, reps):
    import faiss

    faiss.omp_set_num_threads(1)  # deterministic k-means
    _no_network()
    rows = [
        json.loads(l)
        for l in (LARGEPOOL / f"{cond.replace('/', '_')}.jsonl").read_text().splitlines()
    ]
    ids = np.array([r["row_id"] for r in rows])
    y = np.array([r["gold"] for r in rows], float)
    f_nan = np.array([np.nan if r["oracle"] is None else r["oracle"] for r in rows], float)
    f0 = np.nan_to_num(f_nan, nan=0.0)  # census convention: decline -> 0
    N, truth = len(rows), int(y.sum())
    dataset, modality = _dataset(cond)
    clusters = cluster_embeddings(_pool_embeddings(dataset, ids), config.N_STRATA, seed=0)
    H = int(clusters.max()) + 1
    Nh = np.bincount(clusters, minlength=H).astype(float)
    cluster_size = {h: int(Nh[h]) for h in range(H)}
    members = [np.where(clusters == h)[0] for h in range(H)]
    cpc = _cost_per_call(cond)
    valid = ~np.isnan(f_nan)
    recs = [
        {
            "kind": "pool",
            "condition": cond,
            "dataset": dataset,
            "modality": modality,
            "N": N,
            "truth": truth,
            "prevalence": truth / N,
            "oracle_bias": float(f0.mean() - y.mean()),
            "oracle_bias_returned": float(np.mean(f_nan[valid]) - y[valid].mean()),
            "n_declined": int((~valid).sum()),
            "K": H,
            "stratum_sizes": Nh.astype(int).tolist(),
            "stratum_prevalence": [float(y[m].mean()) for m in members],
            "cost_per_call_usd": cpc,
            "census_cost_usd": (cpc * N if cpc else None),
            "reps": reps,
            "seed0": SEED0,
        }
    ]

    # (c) Census PPI++ and census PPI (lam=1) on shared anchors, independent of B.
    census, census1 = {}, {}
    for n in ANCHORS:
        arm, arm1 = _Arm(), _Arm()
        for r in range(reps):
            a = np.random.default_rng(SEED0 + r).choice(N, n, replace=False)
            p = ppi_pp(f0, f0[a], y[a], N)
            arm.add(p["count"], p["lo"], p["hi"])
            p = ppi(f0, f0[a], y[a], N, lam=1.0)
            arm1.add(p["count"], p["lo"], p["hi"])
        census[n], census1[n] = arm.metrics(truth), arm1.metrics(truth)
    recs[0]["census_ppipp"] = {str(n): census[n] for n in ANCHORS}
    recs[0]["census_ppi1"] = {str(n): census1[n] for n in ANCHORS}

    for B in BUDGETS:
        if B >= N / 2:
            continue
        ns = [n for n in ANCHORS if n < B]
        eng = {k: _Arm() for k in ("uqe_boot", "uqe_clt", "udf_clt")}
        anc = {
            n: {k: _Arm() for k in ("strat2p", "strat2p_raw", "uqe_ppisp", "udf_ppisp")} for n in ns
        }
        mh_alloc = nh_alloc = None
        for r in range(reps):
            seed = SEED0 + r
            # (a) The engine, exactly as aggregate_count and run_text.py run it.
            rng = np.random.default_rng(seed)
            S = stratified_sample(clusters, B, rng)
            fS = f_nan[S]
            ok = ~np.isnan(fS)
            est = estimate_mean(S[ok], fS[ok], clusters) * N
            lo, hi = stratified_bootstrap_ci(
                S[ok], fS[ok], clusters, N, n_boot=N_BOOT, seed=seed, cluster_size=cluster_size
            )[0.95]
            eng["uqe_boot"].add(est, lo, hi)
            S_by_h = [S[clusters[S] == h] for h in range(H)]
            mh = np.array([len(s) for s in S_by_h])
            assert (mh > 0).all(), f"{cond} B={B}: a stratum got no engine sample"
            v = 0.0
            for s in S_by_h:
                fs = f_nan[s][~np.isnan(f_nan[s])]
                Nh_s = cluster_size[int(clusters[s[0]])]
                if len(fs) > 1:
                    v += Nh_s**2 * (1 - len(fs) / Nh_s) * fs.var(ddof=1) / len(fs)
            half = Z95 * np.sqrt(v)
            eng["uqe_clt"].add(est, max(est - half, 0.0), min(est + half, N))
            # (b) Nested stratified anchor: permute each stratum's sample; a prefix is the anchor.
            perm = [s[rng.permutation(len(s))] for s in S_by_h]
            if mh_alloc is None:
                mh_alloc = mh.tolist()
                nh_alloc = {n: _alloc(mh, n).tolist() for n in ns}
            for n in ns:
                A_by_h = [p[:k] for p, k in zip(perm, nh_alloc[n])]
                for key, fl in (("strat2p", True), ("strat2p_raw", False)):
                    anc[n][key].add(*strat_two_phase(f0, y, Nh, S_by_h, A_by_h, n, N, floor=fl))
                A = np.concatenate(A_by_h)
                p = ppi_sampled_pool(f0[S], f0[A], y[A], N)
                anc[n]["uqe_ppisp"].add(p["count"], p["lo"], p["hi"])
            # The uniform UDF engine, its Wald interval, and the nested uniform anchor.
            Su = np.random.default_rng(seed).choice(N, size=B, replace=False)
            fu = f_nan[Su][~np.isnan(f_nan[Su])]
            pu = fu.mean()
            half = Z95 * N * np.sqrt((1 - len(fu) / N) * fu.var(ddof=1) / len(fu))
            eng["udf_clt"].add(pu * N, max(pu * N - half, 0.0), min(pu * N + half, N))
            for n in ns:
                A = Su[:n]
                p = ppi_sampled_pool(f0[Su], f0[A], y[A], N)
                anc[n]["udf_ppisp"].add(p["count"], p["lo"], p["hi"])
        recs.append(
            {
                "kind": "engine",
                "condition": cond,
                "N": N,
                "truth": truth,
                "B": B,
                "m_h": mh_alloc,
                "cost_usd": (cpc * B if cpc else None),
                "reps": reps,
                **{k: a.metrics(truth) for k, a in eng.items()},
            }
        )
        nested = all(a <= b for a, b in zip(nh_alloc[50], nh_alloc[100])) if len(ns) == 2 else None
        for n in ns:
            ms = {k: a.metrics(truth) for k, a in anc[n].items()}
            cw = census[n]["width"]
            recs.append(
                {
                    "kind": "anchor",
                    "condition": cond,
                    "N": N,
                    "truth": truth,
                    "B": B,
                    "n": n,
                    "n_h": nh_alloc[n],
                    "n_h_lt2": int(np.sum(np.array(nh_alloc[n]) < 2)),
                    "anchor_nested_50_in_100": nested,
                    "reps": reps,
                    "cost_usd": (cpc * B if cpc else None),
                    "census_ppipp": census[n],
                    "census_ppi1": census1[n],
                    **ms,
                    "width_ratio": {k: m["width"] / cw for k, m in ms.items()},
                    "width_ratio_vs_ppi1": {
                        k: m["width"] / census1[n]["width"] for k, m in ms.items()
                    },
                }
            )
        print(
            f"{cond} B={B}: engine cov {recs[-len(ns) - 1]['uqe_boot']['cov']:.1%} | "
            + " ".join(
                f"n={r['n']} strat2p {r['strat2p']['cov']:.1%} "
                f"({r['width_ratio']['strat2p']:.2f}x) udf {r['udf_ppisp']['cov']:.1%}"
                for r in recs[-len(ns) :]
            ),
            flush=True,
        )
    return recs


def summarize(recs):
    eng = [r for r in recs if r["kind"] == "engine"]
    anc = [r for r in recs if r["kind"] == "anchor"]

    def rng_mean(vals):
        return {
            "min": float(min(vals)),
            "max": float(max(vals)),
            "mean": float(np.mean(vals)),
            "k": len(vals),
        }

    out = {"kind": "summary", "engine_settings": len(eng), "anchor_settings": len(anc)}
    for k in ("uqe_boot", "uqe_clt", "udf_clt"):
        out[f"engine_{k}_cov"] = rng_mean([r[k]["cov"] for r in eng])
        out[f"engine_{k}_rel_err"] = rng_mean([r[k]["rel_err"] for r in eng])
    for k in ("strat2p", "strat2p_raw", "uqe_ppisp", "udf_ppisp"):
        out[f"{k}_cov"] = rng_mean([r[k]["cov"] for r in anc])
        out[f"{k}_width_ratio"] = rng_mean([r["width_ratio"][k] for r in anc])
        out[f"{k}_rel_err"] = rng_mean([r[k]["rel_err"] for r in anc])
        out[f"{k}_under93"] = [
            {"condition": r["condition"], "B": r["B"], "n": r["n"], "cov": r[k]["cov"]}
            for r in anc
            if r[k]["cov"] < UNDER
        ]
    pools = [r for r in recs if r["kind"] == "pool"]
    for key in ("census_ppipp", "census_ppi1"):  # over the (pool, n) pairs
        covs = [(p["condition"], int(n), m["cov"]) for p in pools for n, m in p[key].items()]
        out[f"{key}_cov"] = rng_mean([c for _, _, c in covs])
        out[f"{key}_under93"] = [list(c) for c in covs if c[2] < UNDER]
    out["strat2p_width_ratio_vs_ppi1"] = rng_mean(
        [r["width_ratio_vs_ppi1"]["strat2p"] for r in anc]
    )
    for n in ANCHORS:
        sel = [r for r in anc if r["n"] == n]
        out[f"by_n{n}"] = {
            k: {
                "cov_mean": float(np.mean([r[k]["cov"] for r in sel])),
                "width_ratio_mean": float(np.mean([r["width_ratio"][k] for r in sel])),
            }
            for k in ("strat2p", "uqe_ppisp", "udf_ppisp")
        }
    for B in BUDGETS:
        sel = [r for r in anc if r["B"] == B]
        if sel:
            out[f"by_B{B}"] = {
                k: {
                    "cov_mean": float(np.mean([r[k]["cov"] for r in sel])),
                    "width_ratio_mean": float(np.mean([r["width_ratio"][k] for r in sel])),
                }
                for k in ("strat2p", "uqe_ppisp", "udf_ppisp")
            }
    return out


def _tex_cond(c):
    return c.replace("_", "\\_")


def _usd(x):
    return "--" if x is None else (f"{x:.3f}" if x < 0.1 else f"{x:.2f}")


def write_table(recs):
    pools = {r["condition"]: r for r in recs if r["kind"] == "pool"}
    eng = {(r["condition"], r["B"]): r for r in recs if r["kind"] == "engine"}
    anc = {(r["condition"], r["B"], r["n"]): r for r in recs if r["kind"] == "anchor"}
    summ = next(r for r in recs if r["kind"] == "summary")
    reps = next(iter(pools.values()))["reps"]

    def pct(x):
        return f"{100 * x:.1f}"

    e_cov, s_cov = summ["engine_uqe_boot_cov"], summ["strat2p_cov"]
    s_w, u_cov = summ["strat2p_width_ratio"], summ["udf_ppisp_cov"]
    c_cov = summ["census_ppipp_cov"]
    lines = [
        "% Generated by experiments/run_engine_anchor.py; do not edit by hand.",
        "\\begin{table}[t]\\centering\\small\\renewcommand\\arraystretch{0.92}",
        "\\caption{\\textbf{Nesting the gold anchor inside the engine's own budgeted sample lifts "
        f"coverage from {100 * e_cov['min']:.0f}--{100 * e_cov['max']:.0f}\\% "
        f"to {100 * s_cov['min']:.0f}--{100 * s_cov['max']:.0f}\\% in every setting.}} "
        "Each native-prevalence pool (Table~\\ref{tab:largepool}) is the engine's table: "
        "\\uqe{} clusters the rows into $K{=}10$ k-means strata, samples $B$ rows by "
        "proportional allocation, and reads their cached census verdicts "
        f"({reps} replicates per setting, \\textdollar0 to rerun). eng.\\ is the coverage of "
        "the engine interval. The $n$ gold labels are "
        "drawn inside the same $B$ rows (stratified, proportional) and fed to the stratified "
        "two-phase difference estimator (strat.: $\\lambda{=}1$, per-stratum variance floored at "
        "$0.5/n$, $t$ interval); UDF samples $B$ rows uniformly and uses this "
        "work's unstratified two-phase estimator "
        f"({100 * u_cov['min']:.0f}--{100 * u_cov['max']:.0f}\\%). eng., strat., and UDF give "
        "gold-count coverage (\\%), $\\times$cen.\\ the strat.\\ mean width over the census PPI++ width "
        f"at the same $n$ ({s_w['min']:.2f}--{s_w['max']:.2f}$\\times$, mean {s_w['mean']:.2f}"
        "$\\times$), and \\textdollar\\ the oracle spend per query (census: all $N$ rows). "
        "Coverage below $93\\%$ is in italics. The $N$ rows give the census baselines at the "
        f"same $n$: PPI++ itself covers only {100 * c_cov['min']:.1f}--{100 * c_cov['max']:.1f}\\% "
        "on these pools, so part of strat.'s margin comes from its fixed $\\lambda{=}1$.}",
        "\\label{tab:engine_anchor}",
        "\\adjustbox{max width=\\columnwidth}{",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "\\multirow{2.5}{*}{\\textbf{Cond.}} & \\multirow{2.5}{*}{$\\boldsymbol B$} & "
        "\\multirow{2.5}{*}{\\textbf{\\textdollar}} & \\multirow{2.5}{*}{\\textbf{eng.}} & "
        "\\multicolumn{3}{c}{anchor $n{=}50$} & \\multicolumn{3}{c}{anchor $n{=}100$} \\\\",
        "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
        " & & & & strat. & $\\times$cen. & UDF & strat. & $\\times$cen. & UDF \\\\",
        "\\midrule",
    ]

    def cov_cell(x):
        s = pct(x)
        return f"\\textit{{{s}}}" if x < UNDER else s

    first_pool = True
    for cond in CONDS:
        if cond not in pools:
            continue
        if not first_pool:
            lines.append("\\addlinespace[1pt]")
        first_pool = False
        p = pools[cond]
        first = True
        for B in BUDGETS:
            if (cond, B) not in eng:
                continue
            e = eng[(cond, B)]
            label = f"{_tex_cond(cond)} ({100 * p['prevalence']:.1f}\\%)" if first else ""
            cells = [label, str(B), _usd(e["cost_usd"]), cov_cell(e["uqe_boot"]["cov"])]
            for n in ANCHORS:
                a = anc.get((cond, B, n))
                if a is None:
                    cells += ["--", "--", "--"]
                else:
                    cells += [
                        cov_cell(a["strat2p"]["cov"]),
                        f"{a['width_ratio']['strat2p']:.2f}",
                        cov_cell(a["udf_ppisp"]["cov"]),
                    ]
            lines.append(" & ".join(cells) + " \\\\")
            first = False
        cp, c1 = p["census_ppipp"], p["census_ppi1"]
        lines.append(
            f" & $N$ & {_usd(p['census_cost_usd'])} & "
            f"\\multicolumn{{7}}{{l}}{{census, $n{{=}}50/100$: PPI++ "
            f"{pct(cp['50']['cov'])}/{pct(cp['100']['cov'])}, PPI ($\\lambda{{=}}1$) "
            f"{pct(c1['50']['cov'])}/{pct(c1['100']['cov'])}}} \\\\"
        )
    b50, b100 = summ["by_n50"], summ["by_n100"]
    lines += [
        "\\midrule",
        f"\\textbf{{mean}} & & & {pct(summ['engine_uqe_boot_cov']['mean'])} & "
        f"{pct(b50['strat2p']['cov_mean'])} & {b50['strat2p']['width_ratio_mean']:.2f} & "
        f"{pct(b50['udf_ppisp']['cov_mean'])} & {pct(b100['strat2p']['cov_mean'])} & "
        f"{b100['strat2p']['width_ratio_mean']:.2f} & {pct(b100['udf_ppisp']['cov_mean'])} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    TAB.write_text("\n".join(lines) + "\n")
    print(f"wrote {TAB}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=len(CONDS))
    ap.add_argument("--conds", nargs="*", default=CONDS)
    ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    _no_network()
    if args.table_only:
        write_table([json.loads(l) for l in open(args.out)])
        return
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        per_pool = list(ex.map(run_pool, args.conds, [args.reps] * len(args.conds)))
    recs = [r for pr in per_pool for r in pr]
    summ = summarize(recs)
    recs.append(summ)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.out} ({len(recs)} records)")
    for k in (
        "engine_uqe_boot_cov",
        "engine_uqe_clt_cov",
        "engine_udf_clt_cov",
        "strat2p_cov",
        "strat2p_raw_cov",
        "uqe_ppisp_cov",
        "udf_ppisp_cov",
        "census_ppipp_cov",
        "census_ppi1_cov",
        "strat2p_width_ratio",
        "strat2p_width_ratio_vs_ppi1",
        "udf_ppisp_width_ratio",
    ):
        print(f"  {k}: {summ[k]}")
    if args.out == str(OUT) and set(args.conds) == set(CONDS):
        write_table(recs)


if __name__ == "__main__":
    main()
