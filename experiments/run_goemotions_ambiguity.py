"""Oracle accuracy by rater agreement on GoEmotions.

GoEmotions ships per-rater annotations. For each comment the script computes the fraction of
raters who assigned the target emotion; raters agree on a comment if that fraction is 0 or 1
and split otherwise. Each oracle's accuracy against the aggregated gold label is then
reported for the two groups, as for Civil Comments in run_human.py.

Reads the oracle verdicts of the two GoEmotions conditions in results/oracle_sweep/, the
comments in data/processed/ext/go_emotions.parquet and the per-rater annotations in
data/raw/ext/go_emotions/raw/, which are fetched by mosaic.data.download
(python -m mosaic.data.download go_emotions). Writes results/goemotions_ambiguity.jsonl.

Usage:
    python -m experiments.run_goemotions_ambiguity
"""

import json
from collections import defaultdict

import pandas as pd

from mosaic import config

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUT = config.RESULTS_DIR / "goemotions_ambiguity.jsonl"
RATERS = config.RAW_DIR / "ext" / "go_emotions" / "raw"
CONDS = {"goemotions_gratitude": "gratitude", "goemotions_grief": "grief"}


def rater_agreement(emotion):
    """Map each comment text to (fraction of raters marking `emotion`, number of raters)."""
    files = sorted(RATERS.glob("*.parquet"))
    if not files:
        raise SystemExit(
            f"no per-rater GoEmotions file in {RATERS}: "
            "run python -m mosaic.data.download go_emotions"
        )
    raw = pd.concat([pd.read_parquet(f, columns=["text", emotion]) for f in files])
    by = defaultdict(lambda: [0, 0])  # text -> [sum_emotion, n_raters]
    for t, e in zip(raw["text"].tolist(), raw[emotion].tolist()):
        by[t][0] += int(e)
        by[t][1] += 1
    return {t: (s / n, n) for t, (s, n) in by.items()}


def main():
    if OUT.exists():
        OUT.unlink()
    proc = pd.read_parquet(config.PROC_DIR / "ext" / "go_emotions.parquet", columns=["content"])
    content = proc["content"].tolist()
    for slug, emotion in CONDS.items():
        agree = rater_agreement(emotion)
        rows = [json.loads(l) for l in (SWEEP / f"{slug}.jsonl").read_text().splitlines()]
        models = sorted({m for r in rows for m in r["labels"]})
        # Attach the rater agreement to each pool row by matching its text.
        recs = []
        for r in rows:
            txt = content[r["row_id"]]
            frac, nrat = agree.get(txt, (None, 0))
            if frac is None or nrat < 2:  # a split needs at least two raters
                continue
            recs.append((r, frac))
        n_split = sum(1 for _, f in recs if 0 < f < 1)
        for model in models:
            acc_a = acc_s = na = ns = 0
            for r, frac in recs:
                o = r["labels"].get(model)
                if o is None:
                    continue
                correct = int(int(o) == r["gold"])
                if frac in (0.0, 1.0):
                    acc_a += correct
                    na += 1
                else:
                    acc_s += correct
                    ns += 1
            if na and ns:
                rec = {
                    "condition": slug.replace("_", "/"),
                    "emotion": emotion,
                    "model": model,
                    "acc_agree": acc_a / na,
                    "acc_split": acc_s / ns,
                    "n_agree": na,
                    "n_split": ns,
                }
                with open(OUT, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"{emotion:10s} {model:18s} agree={acc_a / na:.0%}(n={na}) "
                    f"split={acc_s / ns:.0%}(n={ns})",
                    flush=True,
                )
        print(f"  [{emotion}] split comments: {n_split}/{len(recs)}", flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
