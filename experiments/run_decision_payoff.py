"""Accuracy of a threshold decision made from each estimate.

For each cell the question is "is the true count above c0?" for c0 = true count x
{0.8, 0.9, 1.1, 1.2}. The gold decision is 1[truth > c0]; the estimated decision uses the
point estimate of the naive, classical and PPI++ estimators. The script records the share of
correct decisions against anchor size ({25, 50, 100, 200}, 200 anchor draws each), over the
61 cells.

Reads the cells from results/debias.jsonl and their labels from
results/oracle_sweep/<condition>.jsonl. Writes results/decision.jsonl, one record per
estimator and anchor size.

Usage:
    python -m experiments.run_decision_payoff
"""

import json
from collections import defaultdict

import numpy as np

from mosaic import config
from mosaic.ppi import classical, naive_oracle, ppi_pp

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUT = config.RESULTS_DIR / "decision.jsonl"
MULTS = [0.8, 0.9, 1.1, 1.2]
NS = [25, 50, 100, 200]


def main():
    if OUT.exists():
        OUT.unlink()
    deb = [json.loads(l) for l in (config.RESULTS_DIR / "debias.jsonl").read_text().splitlines()]
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # method -> n -> [hits, total]
    for x in deb:
        slug, model = x["condition"], x["model"]
        if slug == "cremad_angry":
            continue
        try:
            rows = [json.loads(l) for l in (SWEEP / f"{slug}.jsonl").read_text().splitlines()]
        except FileNotFoundError:
            continue
        gold = np.array([r["gold"] for r in rows])
        raw = np.array([r["labels"].get(model) for r in rows], dtype=object)
        f = np.where(np.array([v is not None for v in raw]), raw, 0).astype(int)
        N = len(f)
        truth = int(gold.sum())
        if truth == 0:
            continue
        for n in NS:
            for r in range(200):
                rng = np.random.default_rng(r)
                idx = rng.choice(N, min(n, N), replace=False)
                pts = {
                    "naive": naive_oracle(f, N)["count"],
                    "classical": classical(gold[idx], N)["count"],
                    "ppipp": ppi_pp(f, f[idx], gold[idx], N)["count"],
                }
                for mult in MULTS:
                    c0 = truth * mult
                    dec_gold = int(truth > c0)
                    for m, p in pts.items():
                        acc[m][n][0] += int((p > c0) == dec_gold)
                        acc[m][n][1] += 1
    for m in acc:
        for n in NS:
            h, t = acc[m][n]
            rec = {"method": m, "n": n, "decision_acc": h / t}
            with open(OUT, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            print(f"{m:10s} n={n:3d}: decision-acc={h / t:.1%}", flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
