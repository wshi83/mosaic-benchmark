"""Two-phase PPI with an oracle-labeled subsample.

The census estimator assumes the oracle labels all N rows of the pool, which is the
largest cost at scale (the cost figure, outputs/figures/cost_trust.pdf). The sampled-pool
variant labels a subsample of m rows drawn without replacement and nests the gold anchor
in it; mosaic.ppi.ppi_sampled_pool uses the two-phase variance
(1/m - 1/N) S_y^2 + (1/n - 1/m) S_g^2 and equals the census interval at m = N.

For every (condition, model) cell of results/oracle_sweep/ (null verdicts count as 0 and
cells with less than 80% valid verdicts are skipped, as in run_debias.py) and for the five
native-prevalence pools of results/largepool/, the script sweeps the labeled fraction m/N
in {0.1, 0.25, 0.5, 1.0} and the anchor size n in {50, 100} with --reps nested replicates
per point (1000 by default), and records coverage of the true count and mean interval
width. Writes results/sampledpool.jsonl.

Usage:
    python -m experiments.run_sampledpool [--reps 1000]
"""

import argparse
import json

import numpy as np

from mosaic import config
from mosaic.ppi import ppi_sampled_pool

SWEEP = config.RESULTS_DIR / "oracle_sweep"
LARGEPOOL = config.RESULTS_DIR / "largepool"
OUT = config.RESULTS_DIR / "sampledpool.jsonl"

M_FRACS = [0.10, 0.25, 0.50, 1.00]
ANCHORS = [50, 100]


def cells():
    """Yield (condition, model, gold labels, oracle labels) for every sweep cell and large pool."""
    for path in sorted(SWEEP.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        gold = np.array([r["gold"] for r in rows])
        models = sorted(rows[0]["labels"])
        for mdl in models:
            f = [r["labels"].get(mdl) for r in rows]
            valid = np.array([x is not None for x in f])
            if valid.sum() < 0.8 * len(rows):
                continue
            ff = np.where(valid, [0 if x is None else x for x in f], 0).astype(int)
            yield f"{path.stem}", mdl, gold, ff
    for path in sorted(LARGEPOOL.glob("*.jsonl")):
        if "quick" in path.stem:
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        gold = np.array([r["gold"] for r in rows])
        f = [r["oracle"] for r in rows]
        ff = np.where(
            np.array([x is not None for x in f]), [0 if x is None else x for x in f], 0
        ).astype(int)
        yield f"largepool/{path.stem}", "gpt-5.4-nano", gold, ff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    recs = []
    for cond, mdl, gold, ff in cells():
        N = len(gold)
        truth = int(gold.sum())
        for mf in M_FRACS:
            m = int(round(mf * N))
            for n in ANCHORS:
                if n > 0.8 * m:
                    continue
                cov = 0
                widths = []
                for r in range(args.reps):
                    rng = np.random.default_rng(1000 + r)
                    sub = rng.choice(N, m, replace=False)
                    anch = sub[rng.choice(m, n, replace=False)]
                    est = ppi_sampled_pool(ff[sub], ff[anch], gold[anch], N)
                    cov += int(est["lo"] <= truth <= est["hi"])
                    widths.append(est["hi"] - est["lo"])
                recs.append(
                    {
                        "condition": cond,
                        "model": mdl,
                        "N": N,
                        "truth": truth,
                        "m_frac": mf,
                        "m": m,
                        "n": n,
                        "reps": args.reps,
                        "cov": cov / args.reps,
                        "width": float(np.mean(widths)),
                    }
                )
        print(f"{cond} x {mdl}: done", flush=True)
    with open(OUT, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    # Print a compact summary by (m_frac, n) over all cells.
    print(f"\nwrote {OUT} ({len(recs)} records)")
    for mf in M_FRACS:
        for n in ANCHORS:
            sel = [r for r in recs if r["m_frac"] == mf and r["n"] == n]
            if not sel:
                continue
            print(
                f"m/N={mf:4.0%} n={n}: mean cov={np.mean([r['cov'] for r in sel]):.1%} "
                f"mean width={np.mean([r['width'] for r in sel]):.1f} ({len(sel)} cells)"
            )


if __name__ == "__main__":
    main()
