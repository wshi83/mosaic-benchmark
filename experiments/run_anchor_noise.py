"""Noisy anchor labels: PPI++ and WSR with a single-rater or a majority-of-three anchor.

The main experiments use the dataset's multi-rater consensus as the anchor label (Civil
Comments: positive iff the rater fraction is at least 0.5, as pre-registered). On Civil
Comments raters split on a large share of rows (outputs/tables/human.tex). Here the anchor
is labeled by one rater or by a majority of three instead of the consensus.

Rater model. The stored `toxicity` and `threat` scores are the fraction p_i of raters who
flagged row i (the field run_human.py uses). For every replicate the script draws three
independent rater vectors u_k ~ Bernoulli(p_i) over the 600-row pool and forms three
labelings:
  (c) consensus      y_i = 1[p_i >= 0.5]               (the gold label)
  (b) majority of 3  y_i = 1[u_1 + u_2 + u_3 >= 2]
  (a) single rater   y_i = u_1
The anchor A (n in {100, 200}) is drawn uniformly without replacement as in run_debias.py
(default_rng(1000 + r)); the rater draws use a separate stream (default_rng(RATER_SEED0 +
r)) shared across oracles and anchor sizes. The target is the consensus count (300 in both
conditions). The script also records coverage of the count under the anchor's own labeling,
sum_pool(y), which is the estimand the census PPI model guarantees.

Estimators: ppi_pp and wsr_count_ci from mosaic.ppi. Unparseable oracle verdicts count as
0, as in run_debias.py. Cells: the 12 Civil Comments (condition, oracle) cells of the main
suite (toxic and threat, six oracles each).

Inputs: results/oracle_sweep/civil_comments_{toxic,threat}.jsonl and the rater fractions in
data/processed/ext/civil_comments.parquet.

Outputs: results/anchor_noise.jsonl (one record per cell, labeling and n) and
outputs/tables/anchor_noise.tex (means over the six oracles per condition).

Usage:
    python -m experiments.run_anchor_noise [--reps 400] [--anchors 100 200]
"""

import argparse
import json

import numpy as np
import pandas as pd

from mosaic import config
from mosaic.ppi import ppi_pp, wsr_count_ci
from mosaic.stats import wilson_ci

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUT = config.RESULTS_DIR / "anchor_noise.jsonl"
TBL = config.TABLES_DIR / "anchor_noise.tex"

ANCHOR_SEED0 = 1000  # run_debias.py convention for the anchor draw
RATER_SEED0 = 500_000  # separate stream for rater noise (disjoint from 1000+r)

# Sweep file stem and its (parquet, rater-fraction field): the same mapping as in run_human.py.
CELLS = {
    "civil_comments_toxic": ("civil_comments", "toxicity"),
    "civil_comments_threat": ("civil_comments", "threat"),
}
PROTOCOLS = ["consensus", "maj3", "single"]
PROTO_LABEL = {"consensus": "consensus", "maj3": "majority of 3 raters", "single": "single rater"}


def load_cell(stem, ds, field):
    rows = [json.loads(l) for l in open(SWEEP / f"{stem}.jsonl")]
    gold = np.array([r["gold"] for r in rows])
    df = pd.read_parquet(config.PROC_DIR / "ext" / f"{ds}.parquet", columns=["label"])
    labels = df["label"].tolist()
    frac = np.array([json.loads(labels[r["row_id"]])[field] for r in rows], float)
    assert ((frac >= 0.5).astype(int) == gold).all(), "gold must equal the 0.5-threshold label"
    models = sorted({m for r in rows for m in r["labels"]})
    labs = {m: np.array([r["labels"].get(m) for r in rows], dtype=object) for m in models}
    return gold, frac, labs


def rater_labels(frac, r):
    """Draw three independent single-rater label vectors over the pool for replicate r.

    Returns:
        The labels of the first rater and the majority labels of the three.
    """
    rng = np.random.default_rng(RATER_SEED0 + r)
    u = rng.random((3, len(frac))) < frac[None, :]
    single = u[0].astype(int)
    maj3 = (u.sum(0) >= 2).astype(int)
    return single, maj3


def simulate(ff, gold, frac, N, truth, anchors, reps):
    """Return coverage, width and signed bias of PPI++ and WSR for every (protocol, n)."""
    acc = {
        (p, n): {
            "ppipp": {"hit": 0, "own": 0, "w": [], "b": []},
            "wsr": {"hit": 0, "own": 0, "w": [], "b": []},
        }
        for p in PROTOCOLS
        for n in anchors
    }
    for r in range(reps):
        single, maj3 = rater_labels(frac, r)
        ys = {"consensus": gold, "maj3": maj3, "single": single}
        for n in anchors:
            idx = np.random.default_rng(ANCHOR_SEED0 + r).choice(N, min(n, N), replace=False)
            for p in PROTOCOLS:
                y = ys[p]
                own = int(y.sum())
                for est, res in (
                    ("ppipp", ppi_pp(ff, ff[idx], y[idx], N)),
                    ("wsr", wsr_count_ci(ff, ff[idx], y[idx], N)),
                ):
                    a = acc[(p, n)][est]
                    a["hit"] += int(res["lo"] <= truth <= res["hi"])
                    a["own"] += int(res["lo"] <= own <= res["hi"])
                    a["w"].append(res["hi"] - res["lo"])
                    a["b"].append(res["count"] - truth)
    out = {}
    for key, d in acc.items():
        out[key] = {}
        for est, a in d.items():
            lo, hi = wilson_ci(a["hit"], reps)
            out[key][est] = {
                "coverage": a["hit"] / reps,
                "cov_lo": lo,
                "cov_hi": hi,
                "coverage_own": a["own"] / reps,
                "mean_width": float(np.mean(a["w"])),
                "mean_bias": float(np.mean(a["b"])),
            }
    return out


def write_table(recs, anchors, reps):
    conds = [("civil_comments_toxic", "toxic"), ("civil_comments_threat", "threat")]

    def agg(cond, proto, n, est, k):
        v = [
            r[est][k]
            for r in recs
            if r["condition"] == cond and r["protocol"] == proto and r["n"] == n
        ]
        return float(np.mean(v))

    def pooled(proto, n, est, k):
        v = [r[est][k] for r in recs if r["protocol"] == proto and r["n"] == n]
        return float(np.mean(v))

    n0 = anchors[0]
    pc = {p: pooled(p, n0, "ppipp", "coverage") * 100 for p in PROTOCOLS}
    wc = {p: pooled(p, n0, "wsr", "coverage") * 100 for p in PROTOCOLS}
    own = {p: pooled(p, n0, "ppipp", "coverage_own") * 100 for p in PROTOCOLS}
    bias = {(c, p): agg(c, p, n0, "ppipp", "mean_bias") for c, _ in conds for p in PROTOCOLS}
    exp_single = {
        c: next(r["expected_single_count"] for r in recs if r["condition"] == c) for c, _ in conds
    }
    exp_maj3 = {
        c: next(r["expected_maj3_count"] for r in recs if r["condition"] == c) for c, _ in conds
    }
    truth = next(r["truth"] for r in recs)
    ncells = len({(r["condition"], r["model"]) for r in recs})
    caption = (
        r"\caption{\textbf{The PPI guarantee is tied to the anchor's labeling convention: a "
        r"single-rater anchor covers the single-rater count, not the consensus count.} "
        rf"Count-CI coverage of the registered consensus count ($\text{{rater fraction}}\ge0.5$; "
        rf"{truth} of $N{{=}}600$ in both cells), mean over the {ncells} Civil Comments "
        rf"(condition, oracle) cells, {reps} anchor replicates per cell, when the gold anchor's "
        r"labels come from (a) a single simulated rater, (b) a majority of three simulated "
        r"raters, or (c) the multi-rater consensus (current protocol); each simulated rater "
        r"flags row $i$ with probability $p_i$, the stored rater fraction. "
        rf"At $n{{=}}{n0}$ the consensus anchor gives {pc['consensus']:.0f}\% PPI++ / "
        rf"{wc['consensus']:.0f}\% WSR coverage, but a single-rater anchor drops to "
        rf"{pc['single']:.0f}\% / {wc['single']:.0f}\% and a majority-of-three anchor to "
        rf"{pc['maj3']:.0f}\% / {wc['maj3']:.0f}\%: the noisy anchor shifts the PPI++ "
        rf"point estimate by ${bias[('civil_comments_toxic', 'single')]:+.0f}$ (toxic) / "
        rf"${bias[('civil_comments_threat', 'single')]:+.0f}$ (threat) rows, because the "
        rf"expected single-rater count is {exp_single['civil_comments_toxic']:.0f} / "
        rf"{exp_single['civil_comments_threat']:.0f} and the majority-of-three count "
        rf"{exp_maj3['civil_comments_toxic']:.0f} / {exp_maj3['civil_comments_threat']:.0f} "
        rf"versus the {truth}-row threshold consensus. The estimator itself is not broken: "
        rf"the same intervals cover the anchor's \emph{{own}}-convention pool count "
        rf"$\sum_i y_i$ at {own['single']:.0f}\% (single) / {own['maj3']:.0f}\% (majority-of-3) "
        r"(``cov (own)''). bias denotes the mean PPI++ point estimate minus the consensus count, "
        r"in rows, and width the mean PPI++ interval width in rows.}"
    )
    L = [
        "% Generated by experiments/run_anchor_noise.py; do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering\small\renewcommand\arraystretch{0.92}",
        caption,
        r"\label{tab:anchor_noise}",
        r"\adjustbox{max width=\columnwidth}{",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Condition} & \textbf{Anchor label} & $n$ & \textbf{PPI++ cov} & "
        r"\textbf{WSR cov} & \textbf{width} & \textbf{bias} & \textbf{cov (own)} \\",
        r"\midrule",
    ]
    for ci, (cond, disp) in enumerate(conds):
        if ci:
            L.append(r"\midrule")
        L.append(rf"\multirow{{{len(PROTOCOLS) * len(anchors)}}}{{*}}{{{disp}}}")
        for p in PROTOCOLS:
            for ni, n in enumerate(anchors):
                lab = rf"\multirow{{{len(anchors)}}}{{*}}{{{PROTO_LABEL[p]}}}" if ni == 0 else ""
                L.append(
                    f" & {lab} & {n} & "
                    f"{agg(cond, p, n, 'ppipp', 'coverage') * 100:.0f}\\% & "
                    f"{agg(cond, p, n, 'wsr', 'coverage') * 100:.0f}\\% & "
                    f"{agg(cond, p, n, 'ppipp', 'mean_width'):.1f} & "
                    f"${agg(cond, p, n, 'ppipp', 'mean_bias'):+.1f}$ & "
                    f"{agg(cond, p, n, 'ppipp', 'coverage_own') * 100:.0f}\\% \\\\"
                )
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    TBL.write_text("\n".join(L))
    print(f"wrote {TBL}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", nargs="*", type=int, default=[100, 200])
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    recs = []
    for stem, (ds, field) in CELLS.items():
        gold, frac, labs = load_cell(stem, ds, field)
        N, truth = len(gold), int(gold.sum())
        p3 = 3 * frac**2 - 2 * frac**3  # P(majority of 3 raters flags)
        pool = {
            "expected_single_count": float(frac.sum()),
            "expected_maj3_count": float(p3.sum()),
            "frac_contested": float(((frac > 0) & (frac < 1)).mean()),
        }
        print(
            f"\n=== {stem} (N={N}, truth={truth}, E[single]={pool['expected_single_count']:.1f}, "
            f"E[maj3]={pool['expected_maj3_count']:.1f}, contested={pool['frac_contested']:.1%}) ===",
            flush=True,
        )
        for model, f in labs.items():
            valid = np.array([x is not None for x in f])
            if valid.sum() < 0.8 * N:
                continue
            ff = np.where(valid, f, 0).astype(int)
            res = simulate(ff, gold, frac, N, truth, args.anchors, args.reps)
            for p in PROTOCOLS:
                for n in args.anchors:
                    rec = {
                        "condition": stem,
                        "model": model,
                        "N": N,
                        "truth": truth,
                        "protocol": p,
                        "n": n,
                        "reps": args.reps,
                        **pool,
                        "ppipp": res[(p, n)]["ppipp"],
                        "wsr": res[(p, n)]["wsr"],
                    }
                    recs.append(rec)
                    with open(OUT, "a") as fo:
                        fo.write(json.dumps(rec) + "\n")
            n0 = args.anchors[0]
            print(
                f"  {model:18s} n={n0}: "
                + " | ".join(
                    f"{p} PPI++ {res[(p, n0)]['ppipp']['coverage']:.0%} "
                    f"(own {res[(p, n0)]['ppipp']['coverage_own']:.0%}, "
                    f"bias {res[(p, n0)]['ppipp']['mean_bias']:+.0f}) "
                    f"WSR {res[(p, n0)]['wsr']['coverage']:.0%}"
                    for p in PROTOCOLS
                ),
                flush=True,
            )
    write_table(recs, args.anchors, args.reps)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
