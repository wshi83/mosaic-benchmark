"""Engine intervals against gold-anchored intervals at matched budgets.

Engine runs are keyed on (condition, method, budget, trial) and the last record wins, as
in make_coverage_table.load_dedup: results/aggregation.jsonl logs some runs more than once.

Part 1, a +-eps band around the estimate of LOTUS (Patel et al., 2025).
  results/aggregation.jsonl has 30 LOTUS runs (estimate, true, cost_usd, budget) without an
  interval: the LOTUS baseline runs sem_filter on a uniform sample of B rows and returns a
  point estimate. Neither LOTUS nor BARGAIN (Zeighami et al., 2025) returns a count interval;
  their guarantees are recall and precision targets (BARGAIN: also accuracy) relative to the
  labels the full oracle would assign. The symmetric band [estimate (1-eps), estimate (1+eps)]
  is this script's reconstruction of an oracle-relative tolerance, and the script records the
  share of runs whose true count falls inside it. The band mixes sampling error with the
  oracle-label gap, so it is a check next to the analytic value in results/guarantee_gap.jsonl
  (the tolerance-band row of outputs/tables/restore.tex), not a measured guarantee of an
  engine.

Part 2, matched budgets.
  Engine: the uqe, uqe_b16 and uqe_b32 runs in results/aggregation.jsonl carry the engine's
  95% bootstrap interval (500 resamples) and ci95_covers, whether it covers the true
  count; these are averaged by budget and nothing is recomputed.
  Gold anchor: the pools of results/oracle_sweep and the native-prevalence pools of
  results/largepool at anchor sizes {32, 50, 100, 200} with ppi.classical, ppi.ppi_pp and
  ppi.wsr_count_ci (at least 500 replicates, seed 1000+r), recording coverage of the true
  count and mean width. On balanced pools the classical interval already covers, so the
  figure shows coverage and width on the native-prevalence pools; the results file holds both.

Outputs:
  results/engine_endtoend.jsonl          the records of both parts
  outputs/tables/guarantee_measured.tex  part 1: share of the LOTUS runs whose band holds the
                                         true count, next to the analytic value
  outputs/figures/engine_vs_mosaic.pdf   part 2: coverage of the engine's interval against its
                                         budget, and coverage and width of the anchored
                                         intervals against the anchor size

Usage:
    python -m experiments.run_engine_endtoend [--reps 1000]
    python -m experiments.run_engine_endtoend --figure-only   # redraw from the jsonl
"""

import argparse
import json
from collections import defaultdict

import numpy as np
from matplotlib.ticker import NullLocator

from experiments import figstyle as fs
from mosaic import config
from mosaic.ppi import classical, naive_oracle, ppi_pp, wsr_count_ci

AGG = config.RESULTS_DIR / "aggregation.jsonl"
SWEEP = config.RESULTS_DIR / "oracle_sweep"
LARGEPOOL = config.RESULTS_DIR / "largepool"
OUT = config.RESULTS_DIR / "engine_endtoend.jsonl"
TAB = config.TABLES_DIR / "guarantee_measured.tex"
FIG = config.FIGURES_DIR / "engine_vs_mosaic.pdf"

EPS = (0.05, 0.10)
BUDGETS = (32, 50, 100, 200)
DEFAULT_ORACLE = "gpt-5.4-nano"  # default cheap oracle (text sweep cells)
# Analytic coverage of the tolerance band at the same eps, from results/guarantee_gap.jsonl (the
# value that outputs/tables/restore.tex reports). It is written here for the table only.
ANALYTIC = {0.05: 0.06557377049180328, 0.10: 0.13114754098360656}


def load_runs():
    """Load aggregation.jsonl keyed on (condition, method, budget, trial); last record wins."""
    seen = {}
    for line in open(AGG):
        r = json.loads(line)
        seen[(r["condition"], r["method"], r.get("budget"), r.get("trial"))] = r
    return list(seen.values())


# Part 1: a +-eps band around the LOTUS point estimate.


def part1_lotus_certificate(records):
    rows = load_runs()
    lotus = [r for r in rows if r["method"] == "lotus"]
    n = len(lotus)
    relerr = [abs(r["estimate"] - r["true"]) / max(r["true"], 1) for r in lotus]
    out = {}
    print(f"\n=== PART 1: +-eps band around LOTUS ({n} cached point estimates) ===")
    print(
        f"    LOTUS point-estimate rel-err: median={np.median(relerr):.2f} "
        f"mean={np.mean(relerr):.2f}"
    )
    for eps in EPS:
        cov = sum(
            1 for r in lotus if r["estimate"] * (1 - eps) <= r["true"] <= r["estimate"] * (1 + eps)
        )
        gc = cov / n
        out[eps] = {"n_covered": cov, "gold_coverage": gc}
        rec = {
            "part": "lotus_certificate",
            "eps": eps,
            "n_runs": n,
            "n_covered": cov,
            "gold_coverage": gc,
            "analytic_coverage": ANALYTIC[eps],
            "median_lotus_relerr": float(np.median(relerr)),
            "note": "band [est*(1-eps),est*(1+eps)] reconstructed by MOSAIC as an "
            "oracle-relative tolerance; LOTUS emits a point estimate only "
            "(no CI in the cache).",
        }
        records.append(rec)
        print(
            f"    eps={eps:.0%}: gold coverage = {cov}/{n} = {gc:.1%}  "
            f"(analytic model {ANALYTIC[eps]:.0%})"
        )
    out["n"] = n
    out["median_relerr"] = float(np.median(relerr))
    return out


# Part 2a: the engine side, measured and cached (ci95_covers is averaged by budget).


def part2_engine_arm(records):
    rows = load_runs()
    eng = [
        r
        for r in rows
        if r["method"] in ("uqe", "uqe_b16", "uqe_b32") and r.get("ci95_covers") is not None
    ]
    byb = defaultdict(list)
    for r in eng:
        byb[r["budget"]].append(r["ci95_covers"])
    overall = float(np.mean([r["ci95_covers"] for r in eng]))
    print(f"\n=== part 2a: engine arm (the engine's own interval; {len(eng)} runs) ===")
    by_budget = {}
    for b in sorted(byb):
        gc = float(np.mean(byb[b]))
        by_budget[b] = {"n": len(byb[b]), "gold_coverage": gc}
        records.append(
            {
                "part": "engine_arm",
                "budget": b,
                "n": len(byb[b]),
                "gold_coverage": gc,
                "note": "engine's OWN stratified-bootstrap ci95 vs the gold count "
                "(cached, measured)",
            }
        )
        print(f"    engine B={b:5d}: gold coverage = {gc:.0%}  (n={len(byb[b])})")
    records.append({"part": "engine_arm_overall", "n": len(eng), "gold_coverage": overall})
    print(f"    engine overall gold coverage = {overall:.1%}  (n={len(eng)})")
    return by_budget, overall


# Part 2b: the MOSAIC side, a re-analysis of the oracle_sweep and largepool pools.


def _mosaic_on_cell(gold, ff, N, truth, reps):
    """Accumulate coverage hits and width fractions (width/N) per budget and method for a cell."""
    res = {b: {m: {"cov": 0, "w": 0.0} for m in ("classical", "ppipp", "wsr")} for b in BUDGETS}
    for b in BUDGETS:
        if b >= N:
            continue
        for r in range(reps):
            rng = np.random.default_rng(1000 + r)
            idx = rng.choice(N, b, replace=False)
            c = classical(gold[idx], N)
            res[b]["classical"]["cov"] += int(c["lo"] <= truth <= c["hi"])
            res[b]["classical"]["w"] += (c["hi"] - c["lo"]) / N
            p = ppi_pp(ff, ff[idx], gold[idx], N)
            res[b]["ppipp"]["cov"] += int(p["lo"] <= truth <= p["hi"])
            res[b]["ppipp"]["w"] += (p["hi"] - p["lo"]) / N
            w = wsr_count_ci(ff, ff[idx], gold[idx], N)
            res[b]["wsr"]["cov"] += int(w["lo"] <= truth <= w["hi"])
            res[b]["wsr"]["w"] += (w["hi"] - w["lo"]) / N
    return res


def _load_largepool_cells():
    cells = []
    for f in sorted(LARGEPOOL.glob("*.jsonl")):
        if "quick" in f.stem:
            continue
        rows = [json.loads(l) for l in open(f)]
        gold = np.array([r["gold"] for r in rows])
        valid = np.array([r["oracle"] is not None for r in rows])
        ff = np.array([0 if r["oracle"] is None else r["oracle"] for r in rows], int)
        N = len(gold)
        if valid.sum() < 0.8 * N:
            continue
        cells.append((f.stem, gold, ff, N, int(gold.sum())))
    return cells


def _load_sweep_cells():
    """Load the balanced diagnostic pools as (name, gold, oracle, N, truth) cells.

    A pool contributes the default oracle where it has one and every valid model otherwise.
    As in run_debias.py, a null verdict counts as 0 and a model with fewer than 80% valid
    verdicts is skipped.
    """
    cells = []
    for f in sorted(SWEEP.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        gold = np.array([r["gold"] for r in rows])
        N, truth = len(gold), int(gold.sum())
        models = sorted({m for r in rows for m in r["labels"]})
        use = [DEFAULT_ORACLE] if DEFAULT_ORACLE in models else models
        for m in use:
            f_raw = np.array([r["labels"].get(m) for r in rows], dtype=object)
            valid = np.array([x is not None for x in f_raw])
            if valid.sum() < 0.8 * N:
                continue
            ff = np.where(valid, f_raw, 0).astype(int)
            cells.append((f"{f.stem}:{m}", gold, ff, N, truth))
    return cells


def _aggregate_mosaic(cells, reps):
    """Pool coverage and width across cells, and count the cells the naive interval covers.

    The naive interval is the oracle-census interval, the engine-style floor.

    Returns:
        (summary, naive_hits, naive_cells), where summary[budget][method] holds the pooled
        coverage, the mean width fraction and the number of draws.
    """
    tot = {
        b: {m: {"cov": 0.0, "w": 0.0, "den": 0} for m in ("classical", "ppipp", "wsr")}
        for b in BUDGETS
    }
    naive_hits, naive_cells = 0, 0
    for _, gold, ff, N, truth in cells:
        nv = naive_oracle(ff, N)
        naive_hits += int(nv["lo"] <= truth <= nv["hi"])
        naive_cells += 1
        per = _mosaic_on_cell(gold, ff, N, truth, reps)
        for b in BUDGETS:
            if b >= N:
                continue
            for m in ("classical", "ppipp", "wsr"):
                tot[b][m]["cov"] += per[b][m]["cov"]
                tot[b][m]["w"] += per[b][m]["w"]
                tot[b][m]["den"] += reps
    summary = {}
    for b in BUDGETS:
        summary[b] = {}
        for m in ("classical", "ppipp", "wsr"):
            den = tot[b][m]["den"]
            if den == 0:
                continue
            summary[b][m] = {
                "coverage": tot[b][m]["cov"] / den,
                "width_frac": tot[b][m]["w"] / den,
                "draws": den,
            }
    return summary, naive_hits, naive_cells


def part2_mosaic_arm(records, reps):
    out = {}
    for pool, loader in (("largepool", _load_largepool_cells), ("oracle_sweep", _load_sweep_cells)):
        cells = loader()
        summary, nh, nc = _aggregate_mosaic(cells, reps)
        out[pool] = {"summary": summary, "naive_cov": nh, "naive_cells": nc, "n_cells": len(cells)}
        records.append(
            {
                "part": "naive_floor",
                "pool": pool,
                "n_cells_covered": nh,
                "n_cells": nc,
                "gold_coverage": nh / max(nc, 1),
                "note": "oracle-census naive CI (engine-style) vs gold count",
            }
        )
        print(f"\n=== part 2b: MOSAIC arm on {pool} ({len(cells)} cells, reps={reps}) ===")
        print(f"    naive (oracle-census) gold coverage = {nh}/{nc}")
        for b in BUDGETS:
            parts = []
            for m in ("classical", "ppipp", "wsr"):
                d = summary[b].get(m)
                if not d:
                    continue
                parts.append(f"{m}={d['coverage']:.0%}(w={d['width_frac']:.3f})")
                records.append(
                    {
                        "part": "mosaic_arm",
                        "pool": pool,
                        "budget": b,
                        "method": m,
                        "coverage": d["coverage"],
                        "width_frac": d["width_frac"],
                        "draws": d["draws"],
                    }
                )
            print(f"    B={b:4d}: " + "  ".join(parts))
    return out


# The LaTeX table (part 1) and the figure (part 2).


def write_table(p1):
    n = p1["n"]
    rows = []
    for eps in EPS:
        c = p1[eps]
        rows.append(
            f"gold coverage @ $\\epsilon{{=}}{int(eps * 100)}\\%$ & "
            f"{c['gold_coverage'] * 100:.1f}\\% ({c['n_covered']}/{n}) & "
            f"{ANALYTIC[eps] * 100:.0f}\\% \\\\"
        )
    body = "\n".join(rows)
    tex = (
        "% Generated by experiments/run_engine_endtoend.py; do not edit by hand.\n"
        "\\begin{table}[t]\n\\centering\\small\n"
        "\\caption{\\textbf{An oracle-relative tolerance band around the engine estimate rarely "
        f"holds the gold count.}} We take the ${n}$ distinct cached \\textsc{{lotus}} \\texttt{{sem\\_filter}} "
        "runs (\\texttt{method=lotus}; a uniform $B$-row sample, no cascade), which emit a "
        "\\emph{point} estimate only, and measure how often the \\emph{gold} count lands in "
        "$[\\hat c(1{-}\\epsilon),\\,\\hat c(1{+}\\epsilon)]$. Neither LOTUS nor BARGAIN "
        "emits a count interval: their guarantees are recall/precision (BARGAIN: also "
        "accuracy) targets relative to the labels the full oracle would assign, and the "
        "symmetric band is \\ours{}'s reconstruction of such an oracle-relative tolerance. "
        "Because the band also carries sampling error (median \\textsc{lotus} point-estimate "
        f"error ${p1['median_relerr'] * 100:.0f}\\%$), it is a sanity check beside the analytic "
        "coverage of the band on the oracle count (the tolerance-band row of "
        "Table~\\ref{tab:restore}), not a measured engine guarantee.}\n"
        "\\label{tab:guarantee_measured}\n"
        "\\adjustbox{max width=\\columnwidth}{\n"
        "\\begin{tabular}{lcc}\n\\toprule\n"
        f" & measured (${n}$ \\textsc{{lotus}} runs) & analytic (Table~\\ref{{tab:restore}}) \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )
    TAB.write_text(tex)
    print(f"\nwrote {TAB}")


def _log2_axis(ax, ticks):
    """Set a log-2 x axis with labeled major ticks at exactly `ticks` and no minor ticks."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


def make_figure(eng_by_budget, eng_overall, mosaic):
    """Draw outputs/figures/engine_vs_mosaic.pdf: three panels under one legend row.

    Panel (a) shows the engine's own interval against its oracle budget B; panels (b) and (c)
    show the coverage and the width of the anchor-based estimators against the anchor size n.
    B and n are different quantities, so they never share an axis.
    """
    fs.setup()
    lp = mosaic["largepool"]["summary"]
    n_hit, n_cells = mosaic["largepool"]["naive_cov"], mosaic["largepool"]["naive_cells"]
    naive_floor = n_hit / max(n_cells, 1)
    bs = list(BUDGETS)
    ebs = sorted(eng_by_budget)
    eys = [100 * eng_by_budget[b]["gold_coverage"] for b in ebs]
    meth = ("classical", "ppipp", "wsr")

    fig, (axA, axB, axC) = fs.figure(
        "full", height=2.42, ncols=3, gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]}
    )
    fs.fig_legend(fig, [fs.handle(k) for k in ("engine",) + meth], handlelength=2.4)

    # Panel (a): coverage of the engine's own interval against its oracle budget B (cached runs).
    axA.plot(ebs, eys, zorder=4, **fs.style("engine", with_label=False))
    axA.set_ylim(-5, 110)
    # The naive oracle-census floor on the native-prevalence pools does not depend on the budget;
    # it is labeled in ink.
    floor = f"{fs.ROLE['naive'][0]}: {100 * naive_floor:.0f}\\%\n({n_hit} of {n_cells} cells)"
    fs.level(axA, 100 * naive_floor, "naive", label=floor, x=0.015, ha="left", va="top")
    # The leftmost engine point aggregates only a handful of runs.
    b0 = ebs[0]
    axA.annotate(
        f"{eng_by_budget[b0]['n']} runs",
        (b0, eys[0]),
        (5, 2.5),
        ha="left",
        va="bottom",
        textcoords="offset points",
        fontsize=fs.SMALL,
        color=fs.INK2,
    )
    fs.nominal(axA, va="top")  # below the guide: the 100 gridline is above
    _log2_axis(axA, ebs)
    axA.set_xlabel("oracle budget $B$")
    axA.set_ylabel(r"gold-count coverage (\%)")
    axA.set_yticks([0, 25, 50, 75, 100])
    fs.panel_title(axA, "(a) More oracle budget, less coverage")

    # Panel (b): gold-count coverage of the anchor-based estimators against the anchor size n.
    for key in meth:
        axB.plot(
            bs,
            [100 * lp[b][key]["coverage"] for b in bs],
            zorder=3,
            **fs.style(key, with_label=False),
        )
    axB.set_ylim(84, 101.5)
    fs.nominal(axB)
    _log2_axis(axB, bs)
    axB.set_xlabel("gold anchor size $n$")
    axB.set_ylabel(r"gold-count coverage (\%)")  # zoomed to 84-101.5%
    axB.set_yticks([85, 90, 95, 100])
    axB.yaxis.get_major_ticks()[2].gridline.set_visible(False)  # the nominal guide is there
    fs.panel_title(axB, "(b) Anchored CIs cover 89--100\\%")

    # Panel (c): mean interval width (% of pool) against n for the same three estimators.
    for key in meth:
        axC.plot(
            bs,
            [100 * lp[b][key]["width_frac"] for b in bs],
            zorder=3,
            **fs.style(key, with_label=False),
        )
    _log2_axis(axC, bs)
    axC.set_xlabel("gold anchor size $n$")
    axC.set_ylabel(r"mean CI width (\% of pool)")
    axC.set_ylim(0, 55)
    for ax in (axB, axC):
        ax.set_xlim(bs[0] / 1.15, bs[-1] * 1.15)
    fs.panel_title(axC, "(c) PPI++ is tightest, WSR widest")

    fs.save(fig, FIG)
    print(f"wrote {FIG}")


def _figure_inputs():
    """Rebuild make_figure's arguments from results/engine_endtoend.jsonl.

    The records carry exactly the values the figure draws, so --figure-only recomputes nothing.
    """
    recs = [json.loads(l) for l in OUT.read_text().splitlines()]
    eng = {
        r["budget"]: {"n": r["n"], "gold_coverage": r["gold_coverage"]}
        for r in recs
        if r["part"] == "engine_arm"
    }
    (overall,) = [r["gold_coverage"] for r in recs if r["part"] == "engine_arm_overall"]
    mosaic = {
        r["pool"]: {
            "summary": {b: {} for b in BUDGETS},
            "naive_cov": r["n_cells_covered"],
            "naive_cells": r["n_cells"],
            "n_cells": r["n_cells"],
        }
        for r in recs
        if r["part"] == "naive_floor"
    }
    for r in recs:
        if r["part"] == "mosaic_arm":
            mosaic[r["pool"]]["summary"][r["budget"]][r["method"]] = {
                "coverage": r["coverage"],
                "width_frac": r["width_frac"],
                "draws": r["draws"],
            }
    return eng, overall, mosaic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument(
        "--figure-only",
        action="store_true",
        help="redraw the figure from results/engine_endtoend.jsonl only",
    )
    args = ap.parse_args()
    if args.figure_only:
        make_figure(*_figure_inputs())
        return
    if OUT.exists():
        OUT.unlink()
    records = []
    p1 = part1_lotus_certificate(records)
    eng_by_budget, eng_overall = part2_engine_arm(records)
    mosaic = part2_mosaic_arm(records, args.reps)
    with open(OUT, "w") as fo:
        for r in records:
            fo.write(json.dumps(r) + "\n")
    print(f"\nwrote {len(records)} records -> {OUT}")
    write_table(p1)
    make_figure(eng_by_budget, eng_overall, mosaic)


if __name__ == "__main__":
    main()
