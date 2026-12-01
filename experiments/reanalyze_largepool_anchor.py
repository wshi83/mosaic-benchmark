"""Anchor-size sweep on the native-prevalence pools.

Applies run_largepool.analyze() to results/largepool/<cond>.jsonl at anchor sizes
{100, 200, 400} with 400 replicates per (pool, n), as on the 61 cells, and writes
results/largepool_anchor.jsonl: one record per pool plus a "pooled" record (the mean over
the five pools). The output feeds outputs/tables/largepool.tex
(make_robustness_tables.py).

results/largepool.jsonl (300 replicates, n in {50, 100, 200}) is left as it is, because
the table of run_mc_ci.py is tied to its replicate count and cell grid. Replicate r draws
its anchor with numpy.random.default_rng(r), so replicates 0..299 here coincide with that
file at n = 100 and 200; this sweep adds replicates 300..399 and n = 400.

Usage:
    python -m experiments.reanalyze_largepool_anchor
"""

import json

import numpy as np

from experiments.reanalyze_largepool import CONDS
from experiments.run_largepool import analyze
from mosaic import config

REPS = 400
ANCHORS = (100, 200, 400)
OUT = config.RESULTS_DIR / "largepool_anchor.jsonl"


def main():
    recs = []
    for cond in CONDS:
        path = config.RESULTS_DIR / "largepool" / f"{cond.replace('/', '_')}.jsonl"
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        res = analyze(rows, reps=REPS, ns=ANCHORS)
        res["condition"] = cond
        res["reps"] = REPS
        recs.append(res)
        print(
            f"{cond}: N={res['N']} prev={res['prevalence']:.1%} | "
            + " ".join(
                f"@{n} PPI++={m['ppipp_cov']:.1%}/{m['ppipp_width']:.0f} WSR={m['wsr_cov']:.1%}/{m['wsr_width']:.0f}"
                for n, m in res["methods"].items()
            ),
            flush=True,
        )
    pooled = {"condition": "pooled", "n_pools": len(recs), "reps": REPS, "methods": {}}
    for n in ANCHORS:
        ms = [r["methods"][n] for r in recs]
        pooled["methods"][n] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    recs.append(pooled)
    with open(OUT, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
