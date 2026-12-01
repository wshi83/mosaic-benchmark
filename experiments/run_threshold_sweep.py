"""The oracle-label gap and PPI++ coverage as the gold threshold moves.

A hidden label is one thresholded convention (toxicity at 0.5, "dissatisfied" at a rating
of at most 2). The script sweeps the threshold, recomputes the gold target, and records
the oracle's signed gap and the coverage of the count at that threshold by PPI++, whose
anchor is labeled under the same threshold.

Oracle verdicts come from the cached sweep (results/oracle_sweep/) and the continuous gold
scores from the processed parquet files (data/processed/ext/), joined by row_id. Writes
results/threshold.jsonl (an existing file is replaced).

Usage:
    python -m experiments.run_threshold_sweep
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic import config
from mosaic.ppi import ppi_pp

SWEEP = config.RESULTS_DIR / "oracle_sweep"
DATA = Path(config.__file__).resolve().parents[1] / "data" / "processed" / "ext"
OUT = config.RESULTS_DIR / "threshold.jsonl"

# Each condition maps to (sweep slug, parquet name, score(label_json) -> float,
# gold(score, tau) -> bool, tau grid, display label).
CONDS = {
    "civil/toxic": (
        "civil_comments_toxic",
        "civil_comments",
        lambda d: d["toxicity"],
        lambda s, t: s >= t,
        [0.3, 0.4, 0.5, 0.6, 0.7],
        "toxicity $\\geq\\tau$",
    ),
    "civil/threat": (
        "civil_comments_threat",
        "civil_comments",
        lambda d: d["threat"],
        lambda s, t: s >= t,
        [0.3, 0.4, 0.5, 0.6, 0.7],
        "threat $\\geq\\tau$",
    ),
    "amazon/dissat": (
        "amazon_dissatisfied",
        "amazon_reviews",
        lambda d: d["rating"],
        lambda s, t: s <= t,
        [1, 2, 3, 4],
        "rating $\\leq\\tau$",
    ),
}
MODELS = ["gpt-5.4-nano", "gpt-5.5", "claude-opus-4-8"]


def main():
    if OUT.exists():
        OUT.unlink()
    for cond, (slug, pq, score_fn, gold_fn, taus, _) in CONDS.items():
        rows = [json.loads(l) for l in (SWEEP / f"{slug}.jsonl").read_text().splitlines()]
        rid = np.array([r["row_id"] for r in rows])
        df = pd.read_parquet(DATA / f"{pq}.parquet")
        scores = np.array([score_fn(json.loads(df["label"].iloc[i])) for i in rid])
        for model in MODELS:
            raw = np.array([r["labels"].get(model) for r in rows], dtype=object)
            valid = np.array([x is not None for x in raw])
            f = np.where(valid, raw, 0).astype(int)
            N = len(f)
            for t in taus:
                gold = np.array([gold_fn(s, t) for s in scores]).astype(int)
                truth = int(gold.sum())
                if truth == 0 or truth == N:
                    continue
                bias = float(f.mean() - gold.mean())
                hit = 0
                for r in range(300):
                    a = np.random.default_rng(r).choice(N, min(100, N), replace=False)
                    res = ppi_pp(f, f[a], gold[a], N)
                    hit += int(res["lo"] <= truth <= res["hi"])
                rec = {
                    "condition": cond,
                    "model": model,
                    "tau": t,
                    "gold_prev": gold.mean(),
                    "signed_bias": bias,
                    "ppi_cov": hit / 300,
                }
                with open(OUT, "a") as fo:
                    fo.write(json.dumps(rec) + "\n")
                print(
                    f"{cond:14s} {model:18s} tau={t}: bias={bias:+.2f} "
                    f"gold_prev={gold.mean():.2f} PPI_cov={hit / 300:.0%}",
                    flush=True,
                )
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
