"""Coverage on the rows where human raters agree, against all rows.

Splits the oracle-label gap on Civil Comments into the part that comes from an ambiguous
labeling convention and the part that remains where raters agree, using the oracle
verdicts of the sweep (results/oracle_sweep/civil_comments_{toxic,threat}.jsonl) and the
rater fractions (data/processed/ext/civil_comments.parquet). For each (condition, oracle)
and for both frames (the whole pool, and the rows whose rater fraction has entropy below
0.3 bits) it records the coverage of the true count by the naive interval, by PPI++ and by
the WSR interval at a 100-row anchor over 300 draws (anchor r is drawn with
default_rng(r)), the oracle's accuracy, and the number of rows and of positives in the
frame. Writes results/convention_split.jsonl, which make_retrieval_convention_tables.py
turns into outputs/tables/convention.tex.

Usage:
    python -m experiments.run_convention_split
"""

import json

import numpy as np
import pandas as pd

from mosaic import config
from mosaic.ppi import naive_oracle, ppi_pp, wsr_count_ci

REPS = 300
ANCHOR = 100


def entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def main():
    df = pd.read_parquet(config.PROC_DIR / "ext/civil_comments.parquet", columns=["label"])
    labels = df["label"].tolist()
    out = config.RESULTS_DIR / "convention_split.jsonl"
    if out.exists():
        out.unlink()
    for cond, field in [("civil_comments_toxic", "toxicity"), ("civil_comments_threat", "threat")]:
        rows = [json.loads(l) for l in open(config.RESULTS_DIR / f"oracle_sweep/{cond}.jsonl")]
        frac = np.array([json.loads(labels[r["row_id"]])[field] for r in rows])
        gold = np.array([r["gold"] for r in rows])
        agree = entropy(frac) < 0.3
        for model in sorted({m for r in rows for m in r["labels"]}):
            lab = np.array([r["labels"].get(model) for r in rows], dtype=object)
            v = np.array([x is not None for x in lab])
            f = np.where(v, lab, 0).astype(int)
            for frame, mask in [("whole", np.ones(len(rows), bool)), ("true_error_agree", agree)]:
                idx = np.where(mask & v)[0]
                N = len(idx)
                truth = int(gold[idx].sum())
                ff, gg = f[idx], gold[idx]
                naive = naive_oracle(ff, N)
                naive_hit = int(naive["lo"] <= truth <= naive["hi"])  # no anchor: same every draw
                ppi_hits = wsr_hits = 0
                for r in range(REPS):
                    a = np.random.default_rng(r).choice(N, min(ANCHOR, N), replace=False)
                    pp = ppi_pp(ff, ff[a], gg[a], N)
                    ws = wsr_count_ci(ff, ff[a], gg[a], N)
                    ppi_hits += int(pp["lo"] <= truth <= pp["hi"])
                    wsr_hits += int(ws["lo"] <= truth <= ws["hi"])
                rec = {
                    "condition": cond,
                    "model": model,
                    "frame": frame,
                    "n": N,
                    "truth": truth,
                    "naive_cov": float(naive_hit),
                    "ppi_cov": ppi_hits / REPS,
                    "wsr_cov": wsr_hits / REPS,
                    "oracle_acc": float((ff == gg).mean()),
                }
                with open(out, "a") as fo:
                    fo.write(json.dumps(rec) + "\n")
                print(
                    f"{cond} {model:18s} {frame:18s} n={N:4d} naive={naive_hit:.0%} "
                    f"ppi={ppi_hits / REPS:.0%} wsr={wsr_hits / REPS:.0%} "
                    f"acc={(ff == gg).mean():.0%}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
