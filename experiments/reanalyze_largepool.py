"""Recompute results/largepool.jsonl from the per-row labels in results/largepool/.

Reads results/largepool/<cond>.jsonl (gold label and oracle verdict per row, written by
run_largepool.py) and applies the same analyze() that run_largepool.py uses, so the file
can be refreshed after a change to the estimators without new oracle calls.

Usage:
    python -m experiments.reanalyze_largepool
"""

import json

from experiments.run_largepool import analyze
from mosaic import config

# The order in which run_largepool.py writes them: the text conditions, then the pools that
# its --media run appends.
CONDS = [
    "civil_comments/toxic",
    "amazon/dissatisfied",
    "goemotions/gratitude",
    "inat/bird",
    "speech/number",
]


def main():
    out = config.RESULTS_DIR / "largepool.jsonl"
    recs = []
    for cond in CONDS:
        path = config.RESULTS_DIR / "largepool" / f"{cond.replace('/', '_')}.jsonl"
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        res = analyze(rows)
        res["condition"] = cond
        res["valid"] = sum(1 for r in rows if r["oracle"] is not None)
        recs.append(res)
        m = res["methods"].get(100, {})
        print(
            f"{cond}: N={res['N']} naive_cov={res['naive_cov']} | @100 "
            f"PPI++={m.get('ppipp_cov', 0):.0%} WSR={m.get('wsr_cov', 0):.0%}",
            flush=True,
        )
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
