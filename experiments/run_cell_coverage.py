"""Coverage per cell of the main suite, with intervals that respect dependence between cells.

The anchor generator is seeded per replicate, not per cell (run_debias.py and
run_baselines.py use default_rng(1000 + r), run_efficiency.py uses default_rng(r)), so all
models of a condition see the same anchor rows in draw r. The 61 x R draws are therefore
not independent, and the unit of analysis is the cell, clustered by condition. For each
(estimator, anchor size n) the script reports:
  - the mean of the per-cell coverages, with a cluster-bootstrap 95% interval that
    resamples the 14 conditions (10,000 resamples, default_rng(0), percentile interval);
  - the minimum and the quartiles of the per-cell coverage;
  - the number of cells that under-cover significantly: one-sided exact binomial test of
    H0: p >= 0.95 on the cell's k/R, Benjamini-Hochberg at q = 0.05 within the family of
    (estimator, n). A cell whose anchor is the whole pool (n >= N) covers by construction
    and is left out of the family and, as in make_restore_table.py, of the PPI++ summary
    at n = 200. The count of cells whose two-sided 95% Clopper-Pearson upper bound is
    below 0.95 is reported next to it;
  - the pooled Wilson interval, for comparison;
  - for the naive interval, which is a fixed function of the census, the number of covered
    cells out of 61 with a Clopper-Pearson interval over cells.
It also recomputes the rows of outputs/tables/baselines_dual.tex at full precision with the
functions of make_baselines_table.py (pool_block, wilson_pooled): coverage to one decimal,
the pooled Wilson interval and mean width per row, the rows whose Wilson upper bound
reaches 0.95 before and after rounding, the bold and underline marks under the rounded and
the exact rule, and how the replicates behind the two coverage tables
(outputs/tables/restore.tex and outputs/tables/baselines_dual.tex) relate (classical,
PPI++, WSR).

Inputs (R is fixed by how each file was generated):
  results/debias.jsonl            R=400,  seeds 1000+r  PPI++ at n in {25,50,100,200}; naive
  results/efficiency.jsonl        R=400,  seeds r       classical and PPI++ at n=100
  results/baselines.jsonl         R=1000, seeds 1000+r  nine estimators at n in {50,100}
  results/wsr_buckets.jsonl       R=200,  seeds 1000+r  WSR at n=100, bucket means
  results/cov_significance.jsonl                        cross-check of the BH count
  results/oracle_sweep/*.jsonl    per-row labels, used to redraw the n=100 anchors and
                                  check the relations between the tables draw by draw
Outputs: results/cell_coverage.json, outputs/tables/cell_coverage.tex

Usage:
    python -m experiments.run_cell_coverage
"""

import json
from collections import defaultdict

import numpy as np
from scipy.stats import beta, binomtest

from experiments import make_baselines_table as mbt
from experiments.run_baselines import load_balanced
from mosaic import config
from mosaic.ppi import classical, ppi_pp, wsr_count_ci
from mosaic.stats import benjamini_hochberg, wilson_ci

R = config.RESULTS_DIR
OUT = R / "cell_coverage.json"
TEX = config.TABLES_DIR / "cell_coverage.tex"
NOMINAL, Q, NBOOT, SEED = 0.95, 0.05, 10000, 0


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def hits(cov, reps):
    k = cov * reps
    assert abs(k - round(k)) < 1e-6, f"coverage {cov} is not a multiple of 1/{reps}"
    return int(round(k))


def cluster_ci(conds, covs):
    """Return the percentile CI of the cell-mean coverage, resampling conditions with replacement.

    Returns:
        (lo, hi, number of conditions).
    """
    by = defaultdict(list)
    for c, v in zip(conds, covs):
        by[c].append(v)
    keys = sorted(by)
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(keys), size=(NBOOT, len(keys)))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi), len(keys)


def summarize(name, source, n, reps, seeds, cells):
    """Summarize the per-cell coverages of one estimator at one anchor size.

    Args:
        name: Estimator key.
        source: Where the coverages come from, usually the name of a results file.
        n: Anchor size.
        reps: Replicates per cell.
        seeds: Description of the anchor seeds, for example "1000+r".
        cells: List of (condition, model, cov, deterministic). Deterministic cells are left
            out of the binomial tests.
    """
    conds = [c for c, _, _, _ in cells]
    covs = np.array([v for _, _, v, _ in cells])
    lo, hi, ncond = cluster_ci(conds, covs)
    k_pool = sum(hits(v, reps) for v in covs)
    plo, phi = wilson_ci(k_pool, reps * len(covs))
    tested = [(c, m, v) for c, m, v, d in cells if not d]
    ks = [hits(v, reps) for _, _, v in tested]
    pvals = [float(binomtest(k, reps, NOMINAL, alternative="less").pvalue) for k in ks]
    rej = benjamini_hochberg(pvals, q=Q) if pvals else np.array([], bool)
    cp_below = sum(clopper_pearson(k, reps)[1] < NOMINAL for k in ks)
    q1, med, q3 = np.percentile(covs, [25, 50, 75])
    rec = {
        "estimator": name,
        "source": source,
        "n": n,
        "reps_per_cell": reps,
        "anchor_seeds": seeds,
        "n_cells": int(len(covs)),
        "n_conditions": ncond,
        "mean": float(covs.mean()),
        "cluster_lo": lo,
        "cluster_hi": hi,
        "pooled_wilson_lo": plo,
        "pooled_wilson_hi": phi,
        "min": float(covs.min()),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "max": float(covs.max()),
        "n_tested": len(tested),
        "n_deterministic": int(sum(d for *_, d in cells)),
        "n_bh_undercover": int(np.sum(rej)),
        "n_cp_hi_below_nominal": int(cp_below),
        "bh_undercover_cells": [f"{c}|{m}" for (c, m, _), r in zip(tested, rej) if r],
        "min_cell": "|".join(cells[int(np.argmin(covs))][:2]),
    }
    return rec


def naive_summary(cells):
    covs = np.array([v for _, _, v, _ in cells])
    assert set(covs.tolist()) <= {0.0, 1.0}
    k = int(covs.sum())
    lo, hi = clopper_pearson(k, len(covs))
    clo, chi, ncond = cluster_ci([c for c, *_ in cells], covs)
    return {
        "estimator": "naive",
        "source": "debias.jsonl",
        "n": None,
        "deterministic": True,
        "cells_covered": k,
        "n_cells": int(len(covs)),
        "n_conditions": ncond,
        "share": k / len(covs),
        "cp_lo": lo,
        "cp_hi": hi,
        "cluster_lo": clo,
        "cluster_hi": chi,
    }


def load(name):
    return [json.loads(l) for l in (R / name).read_text().splitlines()]


def cell_coverage():
    deb, eff = load("debias.jsonl"), load("efficiency.jsonl")
    bal = [r for r in load("baselines.jsonl") if r["block"] == "balanced"]

    def key(r):
        return (r["condition"], r["model"])

    assert len(deb) == len(eff) == len(bal) == 61
    assert {key(r) for r in deb} == {key(r) for r in eff} == {key(r) for r in bal}
    rows = []
    naive = naive_summary([(r["condition"], r["model"], r["naive_coverage"], True) for r in deb])
    # The anchor sweep of outputs/tables/restore.tex (debias.jsonl, PPI++). Census cells
    # (n >= N) are excluded, as in that table.
    for n in ["25", "50", "100", "200"]:
        cells = [
            (r["condition"], r["model"], r["ppi"][n]["coverage"], False)
            for r in deb
            if int(n) < r["N"]
        ]
        rows.append(summarize("ppipp", "debias.jsonl", int(n), 400, "1000+r", cells))
    for est in ["classical", "ppipp"]:
        cells = [(r["condition"], r["model"], r[f"{est}_cov"], False) for r in eff]
        rows.append(summarize(est, "efficiency.jsonl", 100, 400, "r", cells))
    # The estimator comparison of outputs/tables/baselines_dual.tex (the balanced block of
    # baselines.jsonl), at both anchor sizes.
    for a in ["50", "100"]:
        for est in mbt.EST_ORDER:
            if est == "naive":
                continue
            cells = [
                (r["condition"], r["model"], r["anchors"][a][est]["coverage"], int(a) >= r["N"])
                for r in bal
            ]
            rows.append(summarize(est, "baselines.jsonl", int(a), 1000, "1000+r", cells))
    # Cross-check: Benjamini-Hochberg over the 242 PPI++ tests of debias.jsonl jointly,
    # against cov_significance.jsonl.
    allp, cs = [], load("cov_significance.jsonl")
    for r in deb:
        for n, d in r["ppi"].items():
            if int(n) < r["N"]:
                allp.append(
                    float(
                        binomtest(hits(d["coverage"], 400), 400, NOMINAL, alternative="less").pvalue
                    )
                )
    joint = int(np.sum(benjamini_hochberg(allp, q=Q)))
    cs_deb = [
        x
        for x in cs
        if x["file"] == "debias" and x["estimator"] == "ppipp" and not x["deterministic"]
    ]
    cross = {
        "ppipp_debias_tests": len(allp),
        "bh_joint_242_family": joint,
        "cov_significance_bh_undercover": int(sum(x["bh_reject_undercover"] for x in cs_deb)),
        "note": "cov_significance applies BH over its whole under-coverage family "
        "(all files), so its count can differ from the 242-test family.",
    }
    return naive, rows, cross


def bakeoff_full_precision():
    """Recompute every row of baselines_dual.tex through make_baselines_table's code path."""
    records = [json.loads(l) for l in open(mbt.RES)]
    out = {}
    for block in ["balanced", "largepool"]:
        agg = mbt.pool_block([r for r in records if r["block"] == block], 100)
        rows = {}
        for e in mbt.EST_ORDER:
            lo, hi = mbt.wilson_pooled(agg[e]["covs"], 1000)
            rows[e] = {
                "cov": agg[e]["cov"],
                "cov_pct_1dp": round(agg[e]["cov"] * 100, 1),
                "wilson_lo": lo,
                "wilson_hi": hi,
                "width": agg[e]["width"],
                "n_cells": agg[e]["n_cells"],
                "reaches_95_exact": bool(hi >= NOMINAL),
                "reaches_95_rounded": bool(round(hi * 100) >= 95),
                # The rule of baselines_dual.tex and baselines.tex: the printed mean coverage
                # is within one point of nominal.
                "near_nominal_94": bool(mbt.near_nominal(agg[e]["cov"])),
            }
            rows[e]["reaches_95_only_after_rounding"] = (
                rows[e]["reaches_95_rounded"] and not rows[e]["reaches_95_exact"]
            )

        def ranks(rule):
            valid = sorted(
                (rows[e]["width"], e) for e in mbt.EST_ORDER if e != "naive" and rows[e][rule]
            )
            return {
                "bold": valid[0][1],
                "underline": valid[1][1],
                "eligible": [e for _, e in valid],
            }

        out[block] = {
            "rows": rows,
            "marks_as_applied": ranks("near_nominal_94"),
            "marks_wilson_rounded_old_rule": ranks("reaches_95_rounded"),
            "marks_exact": ranks("reaches_95_exact"),
        }
    return out


def cross_table():
    """Collect the n=100 coverage of each estimator behind restore.tex and baselines_dual.tex.

    Both are taken over the 61 cells of the balanced block.
    """
    deb, eff = load("debias.jsonl"), load("efficiency.jsonl")
    bal = [r for r in load("baselines.jsonl") if r["block"] == "balanced"]
    wsrb = load("wsr_buckets.jsonl")

    def m(v):
        return float(np.mean(v))

    wsr3 = sum(b["wsr_cov"] * b["n_cells"] for b in wsrb) / sum(b["n_cells"] for b in wsrb)
    ppi3w = sum(b["ppi_cov"] * b["n_cells"] for b in wsrb) / sum(b["n_cells"] for b in wsrb)
    # The files debias.jsonl and baselines.jsonl share the seeds 1000+r, so draws 0..399 of
    # the 1000 use the same anchors.
    k_deb = sum(hits(r["ppi"]["100"]["coverage"], 400) for r in deb)
    bidx = {(r["condition"], r["model"]): r for r in bal}
    k_bl = sum(
        hits(bidx[(r["condition"], r["model"])]["anchors"]["100"]["ppipp"]["coverage"], 1000)
        for r in deb
    )
    return {
        "classical": {
            "restore_efficiency": {
                "cov": m([r["classical_cov"] for r in eff]),
                "reps": 400,
                "seeds": "r (0..399)",
            },
            "bakeoff_baselines": {
                "cov": m([r["anchors"]["100"]["classical"]["coverage"] for r in bal]),
                "reps": 1000,
                "seeds": "1000+r",
            },
        },
        "ppipp": {
            "restore_debias": {
                "cov": m([r["ppi"]["100"]["coverage"] for r in deb]),
                "reps": 400,
                "seeds": "1000+r",
            },
            "efficiency": {
                "cov": m([r["ppipp_cov"] for r in eff]),
                "reps": 400,
                "seeds": "r (0..399)",
            },
            "wsr_buckets": {"cov": ppi3w, "reps": 200, "seeds": "1000+r"},
            "bakeoff_baselines": {
                "cov": m([r["anchors"]["100"]["ppipp"]["coverage"] for r in bal]),
                "reps": 1000,
                "seeds": "1000+r",
            },
            "baselines_draws_400_999_cov": (k_bl - k_deb) / (600 * 61),
            "note": "valid as a split only if baselines draws 0..399 reproduce "
            "debias (same seeds, same rng.choice(N, n) call)",
        },
        "wsr": {
            "restore_wsr_buckets": {"cov": wsr3, "reps": 200, "seeds": "1000+r", "per_cell": False},
            "bakeoff_baselines": {
                "cov": m([r["anchors"]["100"]["wsr"]["coverage"] for r in bal]),
                "min_cell": min(r["anchors"]["100"]["wsr"]["coverage"] for r in bal),
                "reps": 1000,
                "seeds": "1000+r",
            },
        },
    }


def replay():
    """Redraw the n=100 anchors of every cell and check them against the cached files.

    Returns:
        The match counts and the per-cell WSR coverage of the 200-draw run behind the WSR row
        of restore.tex.
    """
    deb = {(r["condition"], r["model"]): r for r in load("debias.jsonl")}
    eff = {(r["condition"], r["model"]): r for r in load("efficiency.jsonl")}
    bl = {
        (r["condition"], r["model"]): r for r in load("baselines.jsonl") if r["block"] == "balanced"
    }
    chk = defaultdict(int)
    cells, wsr200, cl_b400 = [], [], []
    for cond, m, f, gold, N, truth in load_balanced():
        k, n = (cond, m), min(100, N)
        pp = np.zeros(1000, bool)
        clb = np.zeros(1000, bool)
        w = np.zeros(200, bool)
        for r in range(1000):
            idx = np.random.default_rng(1000 + r).choice(N, n, replace=False)
            a = ppi_pp(f, f[idx], gold[idx], N)
            pp[r] = a["lo"] <= truth <= a["hi"]
            c = classical(gold[idx], N)
            clb[r] = c["lo"] <= truth <= c["hi"]
            if r < 200:
                ws = wsr_count_ci(f, f[idx], gold[idx], N)
                w[r] = ws["lo"] <= truth <= ws["hi"]
        cle = np.zeros(400, bool)
        for r in range(400):
            idx = np.random.default_rng(r).choice(N, n, replace=False)
            c = classical(gold[idx], N)
            cle[r] = c["lo"] <= truth <= c["hi"]
        chk["ppipp_first400_eq_debias"] += int(
            pp[:400].sum() == hits(deb[k]["ppi"]["100"]["coverage"], 400)
        )
        chk["ppipp_1000_eq_baselines"] += int(
            pp.sum() == hits(bl[k]["anchors"]["100"]["ppipp"]["coverage"], 1000)
        )
        chk["classical_1000_eq_baselines"] += int(
            clb.sum() == hits(bl[k]["anchors"]["100"]["classical"]["coverage"], 1000)
        )
        chk["classical_seeds_r_400_eq_efficiency"] += int(
            cle.sum() == hits(eff[k]["classical_cov"], 400)
        )
        chk["cells"] += 1
        wsr200.append(float(w.mean()))
        cl_b400.append(float(clb[:400].mean()))
        cells.append(f"{cond}|{m}")
    wsrb = load("wsr_buckets.jsonl")
    pooled = sum(b["wsr_cov"] * b["n_cells"] for b in wsrb) / sum(b["n_cells"] for b in wsrb)
    i = int(np.argmin(wsr200))
    return {
        "checks_cells_matching": dict(chk),
        "wsr_restore_200draws": {
            "mean": float(np.mean(wsr200)),
            "min": wsr200[i],
            "min_cell": cells[i],
            "n_cells_below_0.96": int(sum(v < 0.96 for v in wsr200)),
            "mean_matches_wsr_buckets": bool(abs(np.mean(wsr200) - pooled) < 1e-9),
            "per_cell": dict(zip(cells, wsr200)),
        },
        "classical_seeds_1000+r_first400_mean": float(np.mean(cl_b400)),
    }


LABEL = {
    "ppipp": "PPI++",
    "classical": "Classical",
    "hyper": "Exact label-only",
    "adjcount": "Adjusted-count",
    "saerens": "Saerens--EM",
    "bbse": "BBSE",
    "aipw": "AIPW",
    "wsr": "WSR",
    "wsr200": "WSR ($200$ draws)",
}


def pct(x, d=1):
    return f"{x * 100:.{d}f}"


def write_tex(naive, rows):
    def line(r, shade=False):
        pre = "\\rowcolor{teal!15} " if shade else ""
        bh = f"{r['n_bh_undercover']}/{r['n_tested']}"
        return (
            f"{pre}{LABEL[r['estimator']]} & {r['n']} & {r['n_cells']} & {pct(r['mean'])} & "
            f"[{pct(r['cluster_lo'])}, {pct(r['cluster_hi'])}] & {pct(r['min'])} & "
            f"{pct(r['q1'])} & {pct(r['median'])} & {pct(r['q3'])} & {bh} \\\\"
        )

    sweep = [r for r in rows if r["source"] == "debias.jsonl"]
    t3cl = [r for r in rows if r["source"] == "efficiency.jsonl" and r["estimator"] == "classical"]
    t3w = [r for r in rows if r["source"] == "replay of wsr_buckets run"]
    bake = [r for r in rows if r["source"] == "baselines.jsonl" and r["n"] == 100]
    wsr50 = [
        r
        for r in rows
        if r["source"] == "baselines.jsonl" and r["n"] == 50 and r["estimator"] == "wsr"
    ]
    p100 = next(r for r in sweep if r["n"] == 100)
    cl5 = next(r for r in bake if r["estimator"] == "classical")
    bh = [r["n_bh_undercover"] for r in sweep]
    cap = (
        "\\caption{\\textbf{Per cell, PPI++ averages "
        f"{pct(min(r['mean'] for r in sweep))}--{pct(max(r['mean'] for r in sweep))}\\% "
        f"coverage across anchor sizes, and {min(bh)}--{max(bh)} cells per anchor size "
        "under-cover significantly.} Per-cell coverage of the gold count over the $61$ (condition, model) "
        "cells of the main suite. Mean is the unweighted mean of per-cell coverages; "
        "cluster CI is a $95\\%$ percentile bootstrap that resamples the $14$ conditions "
        f"($10^4$ resamples, seed $0$), because every model of a condition shares the same "
        "anchor draws; min and quartiles (Q1, median, Q3) are over cells. BH counts cells "
        "whose one-sided exact binomial test of $p\\geq0.95$ rejects under Benjamini--Hochberg "
        "at $q{=}0.05$ within the row, out of the cells tested. Upper block: Table~\\ref{tab:restore}'s "
        "runs ($400$ draws per cell; its WSR row uses $200$, recomputed per cell from the same "
        "seeds); the $n{=}200$ row omits the two $N{=}200$ video pools, "
        "where the anchor is a census. Lower block: Table~\\ref{tab:bakeoff}'s runs at $n{=}100$ "
        f"($1000$ draws per cell). The pooled Wilson interval that treats all draws as independent "
        f"is narrower (PPI++ $n{{=}}100$: [{pct(p100['pooled_wilson_lo'], 2)}, "
        f"{pct(p100['pooled_wilson_hi'], 2)}] vs.\\ cluster [{pct(p100['cluster_lo'], 2)}, "
        f"{pct(p100['cluster_hi'], 2)}]; classical $n{{=}}100$, $1000$ draws: "
        f"[{pct(cl5['pooled_wilson_lo'], 2)}, {pct(cl5['pooled_wilson_hi'], 2)}] vs.\\ "
        f"[{pct(cl5['cluster_lo'], 2)}, {pct(cl5['cluster_hi'], 2)}]). The oracle-only naive interval "
        f"is deterministic per cell and covers {naive['cells_covered']}/{naive['n_cells']} cells "
        f"({pct(naive['share'])}\\%, Clopper--Pearson [{pct(naive['cp_lo'])}, "
        f"{pct(naive['cp_hi'])}])."
    )
    if wsr50:
        w = wsr50[0]
        cap += (
            f" At $n{{=}}50$ ($1000$ draws) WSR covers at least {pct(w['min'])}\\% of "
            "draws on every cell."
        )
    cap += " Shaded rows are the calibrated baselines of Section~\\ref{sec:debias}.}"
    L = [
        "% Generated by experiments/run_cell_coverage.py; do not edit by hand.",
        "\\begin{table}[t]\\centering\\small\\renewcommand\\arraystretch{0.92}",
        cap,
        "\\label{tab:cell_coverage}",
        "\\adjustbox{max width=\\columnwidth}{",
        "\\begin{tabular}{lrrrcrrrrr}",
        "\\toprule",
        "\\textbf{Estimator} & $\\boldsymbol n$ & \\textbf{cells} & \\textbf{mean} & "
        "\\textbf{cluster CI} & \\textbf{min} & \\textbf{Q1} & \\textbf{med.} & "
        "\\textbf{Q3} & \\textbf{BH} \\\\",
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Anchor sweep (Table~\\ref{tab:restore})}} \\\\",
    ]
    L += [line(r) for r in t3cl]
    L += [line(r, shade=True) for r in sweep]
    L += [line(dict(r, estimator="wsr200"), shade=True) for r in t3w]
    L += [
        "\\midrule",
        "\\multicolumn{10}{l}{\\textit{Estimator comparison, $1000$ draws per cell "
        "(Table~\\ref{tab:bakeoff})}} \\\\",
    ]
    L += [line(r, shade=r["estimator"] in ("ppipp", "wsr")) for r in bake]
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    TEX.write_text("\n".join(L) + "\n")
    print("wrote", TEX)


def main():
    naive, rows, cross = cell_coverage()
    t5 = bakeoff_full_precision()
    xt = cross_table()
    xt["replay_n100"] = replay()
    # The WSR row of restore.tex (run_lambda_wsr.py: n=100, 200 draws, seeds 1000+r), per cell.
    wcells = [
        (*k.split("|"), v, False)
        for k, v in xt["replay_n100"]["wsr_restore_200draws"]["per_cell"].items()
    ]
    rows.append(summarize("wsr", "replay of wsr_buckets run", 100, 200, "1000+r", wcells))
    OUT.write_text(
        json.dumps(
            {
                "naive": naive,
                "rows": rows,
                "bh_crosscheck": cross,
                "bakeoff_full_precision": t5,
                "cross_table": xt,
                "settings": {
                    "nominal": NOMINAL,
                    "bh_q": Q,
                    "cluster_bootstrap_resamples": NBOOT,
                    "cluster_bootstrap_seed": SEED,
                    "cluster_unit": "condition (14)",
                },
            },
            indent=1,
        )
        + "\n"
    )
    print("wrote", OUT)
    write_tex(naive, rows)
    print(
        f"naive: {naive['cells_covered']}/{naive['n_cells']} cells "
        f"CP [{naive['cp_lo']:.3f},{naive['cp_hi']:.3f}]"
    )
    for r in rows:
        print(
            f"{r['source']:22s} {r['estimator']:10s} n={r['n']:<4} R={r['reps_per_cell']:<5}"
            f" cells={r['n_cells']} mean={r['mean'] * 100:5.2f} cl=[{r['cluster_lo'] * 100:5.2f},"
            f"{r['cluster_hi'] * 100:5.2f}] pooledW=[{r['pooled_wilson_lo'] * 100:5.2f},"
            f"{r['pooled_wilson_hi'] * 100:5.2f}] min={r['min'] * 100:5.1f} "
            f"q=({r['q1'] * 100:.1f},{r['median'] * 100:.1f},{r['q3'] * 100:.1f}) "
            f"BH={r['n_bh_undercover']}/{r['n_tested']} CPbelow={r['n_cp_hi_below_nominal']}"
        )
    print("BH cross-check:", cross)
    for block, d in t5.items():
        print(f"-- estimator comparison, {block}")
        for e, v in d["rows"].items():
            print(
                f"  {e:10s} cov={v['cov'] * 100:6.2f} [{v['wilson_lo'] * 100:.2f},"
                f"{v['wilson_hi'] * 100:.2f}] w={v['width']:.1f} exact={v['reaches_95_exact']}"
                f" rounded={v['reaches_95_rounded']}"
            )
        print("  marks applied (near-nominal):", d["marks_as_applied"])
        print("  marks exact:  ", d["marks_exact"])
    rp = xt["replay_n100"]
    print(json.dumps({k: v for k, v in xt.items() if k != "replay_n100"}, indent=1))
    print("replay checks:", rp["checks_cells_matching"])
    print(
        "WSR interval, 200 draws:",
        {k: v for k, v in rp["wsr_restore_200draws"].items() if k != "per_cell"},
    )
    print("classical seeds 1000+r first 400:", rp["classical_seeds_1000+r_first400_mean"])


if __name__ == "__main__":
    main()
