"""Estimators with and without a gold anchor on the oracle sweep.

Reads the sweep files results/oracle_sweep/<condition>.jsonl (gold label and one verdict per
model for every pool row) and treats each pool as the population (N = pool size, true count =
number of gold positives). For every (condition, oracle) it writes one record to
results/debias.jsonl:
  - the relative error of the naive oracle estimate and whether its interval covers the
    true count;
  - coverage, interval width and relative error of PPI++ at anchor sizes
    {25, 50, 100, 200} over 400 anchor draws (stored under the key "ppi"; draw r uses
    default_rng(1000 + r));
  - the oracle's sensitivity, specificity and signed gap against gold.
An unparseable verdict counts as negative, and an oracle with fewer than 80% parseable
verdicts on a pool is skipped. The joint band for group-by queries is evaluated in
run_groupby_band.py.

Usage:
    python -m experiments.run_debias [--anchors 25 50 100 200] [--reps 400]
"""

import argparse
import json

import numpy as np

from mosaic import config
from mosaic.ppi import naive_oracle, ppi_pp
from mosaic.stats import confusion_vs_labels, wilson_ci

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUT = config.RESULTS_DIR / "debias.jsonl"


def load_condition(path):
    rows = [json.loads(l) for l in open(path)]
    gold = np.array([r["gold"] for r in rows])
    models = sorted({m for r in rows for m in r["labels"]})
    labs = {m: np.array([r["labels"].get(m) for r in rows], dtype=object) for m in models}
    return gold, labs


def coverage_for_method(method, f_full, gold, N, truth, anchor_sizes, reps, seed0):
    """Return coverage, mean interval width and mean relative error per anchor size.

    Args:
        method: "naive" or "ppipp".
        f_full: Oracle labels of the whole pool.
        gold: Gold labels of the whole pool.
        N: Pool size.
        truth: True count of positives in the pool.
        anchor_sizes: Anchor sizes to evaluate.
        reps: Number of anchor draws per anchor size.
        seed0: Seed offset; draw r uses default_rng(seed0 + r).

    Returns:
        A dict from anchor size to its statistics. The naive estimate uses no anchor, so its
        dict has the single key None.
    """
    out = {}
    for a in anchor_sizes:
        hits, widths, errs = 0, [], []
        for r in range(reps):
            rng = np.random.default_rng(seed0 + r)
            if method == "naive":
                res = naive_oracle(f_full, N)
            else:
                idx = rng.choice(N, min(a, N), replace=False)
                res = ppi_pp(f_full, f_full[idx], gold[idx], N)
            hits += int(res["lo"] <= truth <= res["hi"])
            widths.append(res["hi"] - res["lo"])
            errs.append(abs(res["count"] - truth) / max(truth, 1))
        lo, hi = wilson_ci(hits, reps)
        out[a] = {
            "coverage": hits / reps,
            "cov_lo": lo,
            "cov_hi": hi,
            "mean_width": float(np.mean(widths)),
            "mean_rel_err": float(np.mean(errs)),
        }
        if method == "naive":  # no anchor involved, so one entry suffices
            return {None: out[a]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", nargs="*", type=int, default=[25, 50, 100, 200])
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    files = sorted(SWEEP.glob("*.jsonl"))
    for path in files:
        cond = path.stem
        gold, labs = load_condition(path)
        N, truth = len(gold), int(gold.sum())
        print(f"\n=== {cond} (N={N}, truth={truth}, prev={truth / N:.1%}) ===", flush=True)
        for model, f in labs.items():
            valid = np.array([x is not None for x in f])
            if valid.sum() < 0.8 * N:
                continue
            ff = np.where(valid, f, 0).astype(int)  # treat unparseable as 0
            conf = confusion_vs_labels(ff, gold)
            naive = coverage_for_method("naive", ff, gold, N, truth, [1], args.reps, 0)[None]
            ppi_curve = coverage_for_method(
                "ppipp", ff, gold, N, truth, args.anchors, args.reps, 1000
            )
            rec = {
                "condition": cond,
                "model": model,
                "N": N,
                "truth": truth,
                "prevalence": truth / N,
                "signed_bias": conf["signed_bias"],
                "sensitivity": conf["sensitivity"],
                "specificity": conf["specificity"],
                "naive_coverage": naive["coverage"],
                "naive_rel_err": naive["mean_rel_err"],
                "ppi": {str(a): ppi_curve[a] for a in args.anchors},
            }
            with open(OUT, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            amid = args.anchors[min(2, len(args.anchors) - 1)]
            am = ppi_curve[amid]
            print(
                f"  {model:20s} bias={conf['signed_bias']:+.2%} | "
                f"naive cov={naive['coverage']:.0%} err={naive['mean_rel_err']:.1%} "
                f"-> PPI@{amid} cov={am['coverage']:.0%} err={am['mean_rel_err']:.1%}",
                flush=True,
            )
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
