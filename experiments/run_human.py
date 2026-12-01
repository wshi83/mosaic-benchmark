"""Oracle accuracy by human rater agreement.

The oracle-label gap has two parts: rows on which human raters themselves disagree, where
the labeling convention is ambiguous, and rows on which raters agree and the oracle
dissents. Civil Comments stores `toxicity` and its sub-scores as fractions of raters, which
gives a per-row human signal.

The script joins the oracle verdicts of results/oracle_sweep/<cond>.jsonl to the rater
fractions in data/processed/ext/civil_comments.parquet and reports Cohen's kappa between
oracle and human majority, accuracy split by rater agreement (rows with a binary entropy
of the rater fraction below 0.3 against the ambiguous rest), and the resulting
decomposition of the oracle's errors. It writes one record per condition and oracle to
results/human.jsonl and skips a condition whose sweep file is missing.

Usage:
    python -m experiments.run_human
"""

import json

import numpy as np
import pandas as pd

from mosaic import config

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUT = config.RESULTS_DIR / "human.jsonl"

# Condition -> (sweep file stem, dataset parquet, field that holds the rater fraction).
HUMAN_FRAC = {
    "civil_comments/toxic": ("civil_comments_toxic", "civil_comments", "toxicity"),
    "civil_comments/threat": ("civil_comments_threat", "civil_comments", "threat"),
}


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    # Expected agreement from the marginals.
    pe = sum((np.mean(a == k) * np.mean(b == k)) for k in (0, 1))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def binary_entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def main():
    if OUT.exists():
        OUT.unlink()
    for cond, (stem, ds, field) in HUMAN_FRAC.items():
        sweep_path = SWEEP / f"{stem}.jsonl"
        if not sweep_path.exists():
            print(f"[skip] {cond}: sweep file not ready")
            continue
        rows = [json.loads(l) for l in open(sweep_path)]
        df = pd.read_parquet(config.PROC_DIR / "ext" / f"{ds}.parquet", columns=["label"])
        labels = df["label"].tolist()
        frac = np.array([json.loads(labels[r["row_id"]])[field] for r in rows])
        human_maj = (frac >= 0.5).astype(int)
        ent = binary_entropy(frac)  # rater disagreement
        models = sorted({m for r in rows for m in r["labels"]})
        print(
            f"\n=== {cond} (n={len(rows)}) human pos-rate={human_maj.mean():.2%} "
            f"mean rater-entropy={ent.mean():.2f} ===",
            flush=True,
        )
        # Agreement strata: high agreement (entropy < 0.3) and ambiguous (entropy >= 0.3).
        hi = ent < 0.3
        for m in models:
            lab = np.array([r["labels"].get(m) for r in rows], dtype=object)
            valid = np.array([x is not None for x in lab])
            lv = np.where(valid, lab, 0).astype(int)
            kap = cohen_kappa(lv[valid], human_maj[valid])
            acc_all = (lv[valid] == human_maj[valid]).mean()
            acc_hi = (
                (lv[hi & valid] == human_maj[hi & valid]).mean()
                if (hi & valid).sum()
                else float("nan")
            )
            acc_amb = (
                (lv[~hi & valid] == human_maj[~hi & valid]).mean()
                if (~hi & valid).sum()
                else float("nan")
            )
            rec = {
                "condition": cond,
                "model": m,
                "n": int(valid.sum()),
                "kappa_vs_human": kap,
                "acc_vs_human": float(acc_all),
                "acc_high_agree": float(acc_hi),
                "acc_ambiguous": float(acc_amb),
                "frac_ambiguous": float((~hi).mean()),
                "human_pos_rate": float(human_maj.mean()),
                "oracle_pos_rate": float(lv[valid].mean()),
            }
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  {m:20s} kappa={kap:+.2f} acc={acc_all:.2%} "
                f"(high-agree {acc_hi:.2%} | ambiguous {acc_amb:.2%})",
                flush=True,
            )
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
