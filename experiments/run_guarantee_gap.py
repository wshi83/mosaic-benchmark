"""Coverage of the true count by an oracle-relative tolerance band.

Engines with guarantees (the LOTUS cascade, BARGAIN) certify closeness to the answer of
the full oracle with probability 1-delta. The script represents that guarantee as the
interval of counts within a relative tolerance eps of the full-oracle count, for eps = 5%
and 10%, and records how often the interval contains the true count.

Reads results/debias.jsonl, which holds the pool size, the true count and the signed gap
of the oracle (its positive rate minus the gold rate) for each cell, and writes
results/guarantee_gap.jsonl: one record per eps with the share of cells whose band covers
the true count, and one record with the mean absolute gap and the share of cells whose
absolute gap exceeds 5 points.

Usage:
    python -m experiments.run_guarantee_gap
"""

import json

import numpy as np

from mosaic import config


def main():
    db = [json.loads(l) for l in open(config.RESULTS_DIR / "debias.jsonl")]
    out = config.RESULTS_DIR / "guarantee_gap.jsonl"
    if out.exists():
        out.unlink()
    bias = [abs(r["signed_bias"]) for r in db]
    rows = []
    for eps in (0.05, 0.10):
        hits = 0
        for r in db:
            N, truth = r["N"], r["truth"]
            oc = (truth / N + r["signed_bias"]) * N  # full-oracle count
            hits += int(oc * (1 - eps) <= truth <= oc * (1 + eps))
        rows.append({"eps": eps, "gold_coverage": hits / len(db), "n_cells": len(db)})
        print(
            f"tolerance band eps={eps:.0%} around the oracle count: covers the true count "
            f"on {hits / len(db):.0%} of cells"
        )
    rows.append(
        {
            "mean_abs_oracle_bias": float(np.mean(bias)),
            "frac_cells_bias_gt_eps5": float(np.mean([b > 0.05 for b in bias])),
        }
    )
    for r in rows:
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
    print(
        f"mean |gap| = {np.mean(bias):.1%}; the gap exceeds 5% on "
        f"{np.mean([b > 0.05 for b in bias]):.0%} of cells"
    )


if __name__ == "__main__":
    main()
