"""Class composition behind the rater-agreement split.

The rater-agreement analyses (outputs/figures/convention.pdf, outputs/tables/human.tex and
outputs/tables/goemo.tex) compare oracle accuracy on rows where human raters agree with
rows where they split. The agreed rows are mostly negatives and the split rows mostly
positives, so raw accuracy mixes the oracle's error rates with the class mix. This script
recomputes both subsets with the same rules as run_human.py (Civil Comments: agree = binary
entropy of the rater fraction below 0.3, reference = rater majority) and
run_goemotions_ambiguity.py (GoEmotions: agree = unanimous among at least two raters,
reference = gold), and reports per (condition, oracle) the positives and negatives, TPR,
FPR, raw accuracy (checked against the stored value), and balanced accuracy
(TPR + 1 - FPR) / 2.

Writes results/rater_balance.json and outputs/tables/rater_balance.tex, the table of the
share of positives, the raw accuracy and the balanced accuracy of the two subsets per
condition. Uses the stored verdicts (results/oracle_sweep/), the stored accuracies
(results/human.jsonl, results/goemotions_ambiguity.jsonl), the processed Civil Comments
and GoEmotions datasets, and the per-rater GoEmotions annotations in
data/raw/ext/go_emotions/raw/.

Usage:
    python -m experiments.run_rater_balance
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.run_goemotions_ambiguity import rater_agreement
from mosaic import config

SWEEP = config.RESULTS_DIR / "oracle_sweep"
PROC = config.ROOT / "data" / "processed" / "ext"
OUT = config.RESULTS_DIR / "rater_balance.json"
TAB = config.TABLES_DIR / "rater_balance.tex"
CIVIL = [
    ("civil_comments/toxic", "civil_comments_toxic", "toxicity", "civil/toxic"),
    ("civil_comments/threat", "civil_comments_threat", "threat", "civil/threat"),
]
GOEMO = [
    ("goemotions/gratitude", "goemotions_gratitude", "gratitude", "goemo/gratitude"),
    ("goemotions/grief", "goemotions_grief", "grief", "goemo/grief"),
]


def confusion(lab, ref):
    lab, ref = np.asarray(lab, int), np.asarray(ref, int)
    p, n = int((ref == 1).sum()), int((ref == 0).sum())
    tpr = float(((lab == 1) & (ref == 1)).sum() / p) if p else float("nan")
    fpr = float(((lab == 1) & (ref == 0)).sum() / n) if n else float("nan")
    return {
        "n_pos": p,
        "n_neg": n,
        "tpr": tpr,
        "fpr": fpr,
        "acc": float((lab == ref).mean()),
        "ba": (tpr + 1 - fpr) / 2,
    }


def entropy(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def per_model(rows, ref, agree, cond, published, keys):
    """Return the confusion of every oracle on the agreed and on the split rows of a condition.

    Rows without a verdict of the oracle are left out of both subsets.

    Args:
        rows: Sweep records of the condition.
        ref: Reference label of each row.
        agree: Boolean mask of the rows on which the raters agree.
        cond: Condition key.
        published: Stored record of each (condition, model).
        keys: Names of the stored agreed and split accuracies in those records; the
            recomputed raw accuracies must equal them.

    Returns:
        One record per oracle with the positives, negatives, TPR, FPR, accuracy and
        balanced accuracy of the agreed rows ("agree") and of the split rows ("split").
    """
    out = []
    for m in sorted({k for r in rows for k in r["labels"]}):
        v = [r["labels"].get(m) for r in rows]
        ok = np.array([x is not None for x in v])
        lab = np.array([0 if x is None else int(x) for x in v])
        rec = {
            "condition": cond,
            "model": m,
            "agree": confusion(lab[agree & ok], ref[agree & ok]),
            "split": confusion(lab[~agree & ok], ref[~agree & ok]),
        }
        pub = published[(cond, m)]
        assert abs(rec["agree"]["acc"] - pub[keys[0]]) < 1e-12, (cond, m)
        assert abs(rec["split"]["acc"] - pub[keys[1]]) < 1e-12, (cond, m)
        out.append(rec)
    return out


def main():
    recs = []
    human = {
        (r["condition"], r["model"]): r
        for r in (
            json.loads(l) for l in (config.RESULTS_DIR / "human.jsonl").read_text().splitlines()
        )
    }
    labels = pq.read_table(PROC / "civil_comments.parquet", columns=["label"]).column("label")
    for cond, stem, field, _ in CIVIL:
        rows = [json.loads(l) for l in (SWEEP / f"{stem}.jsonl").read_text().splitlines()]
        frac = np.array(
            [
                json.loads(x)[field]
                for x in labels.take(pa.array([r["row_id"] for r in rows])).to_pylist()
            ]
        )
        ref = (frac >= 0.5).astype(int)
        assert (ref == np.array([r["gold"] for r in rows])).all(), cond
        recs += per_model(
            rows, ref, entropy(frac) < 0.3, cond, human, ("acc_high_agree", "acc_ambiguous")
        )
    goemo = {
        (r["condition"], r["model"]): r
        for r in (
            json.loads(l)
            for l in (config.RESULTS_DIR / "goemotions_ambiguity.jsonl").read_text().splitlines()
        )
    }
    content = (
        pq.read_table(PROC / "go_emotions.parquet", columns=["content"])
        .column("content")
        .to_pylist()
    )
    for cond, stem, emotion, _ in GOEMO:
        agree_by_text = rater_agreement(emotion)
        rows, fr = [], []
        for r in (json.loads(l) for l in (SWEEP / f"{stem}.jsonl").read_text().splitlines()):
            frac, nrat = agree_by_text.get(content[r["row_id"]], (None, 0))
            if frac is not None and nrat >= 2:
                rows.append(r)
                fr.append(frac)
        fr = np.array(fr)
        ref = np.array([r["gold"] for r in rows])
        recs += per_model(
            rows, ref, (fr == 0.0) | (fr == 1.0), cond, goemo, ("acc_agree", "acc_split")
        )
    OUT.write_text(json.dumps(recs, indent=1))

    L = [
        "% Generated by experiments/run_rater_balance.py; do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{\\textbf{Much of the agree--split accuracy contrast is class composition.} "
        "Rows where raters agree are mostly negatives and rows where they split mostly "
        "positives. Per condition, the share of positives in each subset, the range over the "
        "six oracles of raw accuracy, and the range of balanced accuracy "
        "$(\\mathrm{TPR}+1-\\mathrm{FPR})/2$, agree / split (\\%). The balanced-accuracy contrast "
        "is large on GoEmotions \\emph{gratitude} and smaller and mixed on Civil Comments and "
        "\\emph{grief}.}",
        "\\label{tab:rater_balance}",
        "\\adjustbox{max width=\\columnwidth}{",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Condition} & \\textbf{pos.\\ agree / split} & \\textbf{acc agree / split} & "
        "\\textbf{BA agree / split} & \\textbf{BA gap} \\\\",
        "\\midrule",
    ]
    for cond, _, _, disp in CIVIL + GOEMO:
        rs = [r for r in recs if r["condition"] == cond]
        a, s = rs[0]["agree"], rs[0]["split"]

        def rng(key, sub):
            return (
                f"{100 * min(r[sub][key] for r in rs):.0f}--"
                f"{100 * max(r[sub][key] for r in rs):.0f}"
            )

        gaps = [100 * (r["agree"]["ba"] - r["split"]["ba"]) for r in rs]
        L.append(
            f"{disp} & {100 * a['n_pos'] / (a['n_pos'] + a['n_neg']):.0f} / "
            f"{100 * s['n_pos'] / (s['n_pos'] + s['n_neg']):.0f} & "
            f"{rng('acc', 'agree')} / {rng('acc', 'split')} & "
            f"{rng('ba', 'agree')} / {rng('ba', 'split')} & "
            f"${min(gaps):+.0f}$ to ${max(gaps):+.0f}$ \\\\"
        )
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    TAB.write_text("\n".join(L))
    print(f"wrote {OUT} and {TAB}")
    for r in recs:
        print(
            f"  {r['condition']:24s} {r['model']:18s} acc {100 * r['agree']['acc']:5.1f}/"
            f"{100 * r['split']['acc']:5.1f}  BA {100 * r['agree']['ba']:5.1f}/{100 * r['split']['ba']:5.1f}"
        )


if __name__ == "__main__":
    main()
