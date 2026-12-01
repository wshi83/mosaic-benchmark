"""Two analyses over the 61 cells of the main suite: lambda tuning and WSR width.

1. Tuning lambda on the anchor (results/lambda_validation.jsonl). PPI++ tunes lambda on
   the anchor, while the unbiasedness and the variance formula of the finite-population
   PPI count estimate are exact for a fixed lambda. The script compares coverage at
   n = 100 with lambda tuned on the whole anchor (the default), with sample splitting
   (lambda from one half of the anchor, rectifier from the other), and with lambda = 1.
2. Width of the WSR interval by prevalence (results/wsr_buckets.jsonl). Coverage and
   interval width of PPI++ and WSR at n = 100, grouped by the dataset's native prevalence.

Reads the cells from results/debias.jsonl, their verdicts and gold labels from
results/oracle_sweep/<cond>.jsonl, and the native prevalence from results/bias_ci.jsonl.

Usage:
    python -m experiments.run_lambda_wsr
"""

import json
from collections import defaultdict

import numpy as np

from mosaic import config
from mosaic.ppi import ppi, ppi_pp, wsr_count_ci

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUTE = config.RESULTS_DIR / "lambda_validation.jsonl"
OUTC = config.RESULTS_DIR / "wsr_buckets.jsonl"


def cell(slug, model):
    """Return the oracle verdicts (missing ones count as negative) and the gold labels of a cell."""
    rows = [json.loads(l) for l in (SWEEP / f"{slug}.jsonl").read_text().splitlines()]
    gold = np.array([r["gold"] for r in rows])
    raw = np.array([r["labels"].get(model) for r in rows], dtype=object)
    f = np.where(np.array([x is not None for x in raw]), raw, 0).astype(int)
    return f, gold


def split_lambda_ppi(f, fa, ya, N):
    """Run PPI with lambda from the first half of the anchor and the rectifier from the second."""
    n = len(fa)
    h = n // 2
    f1, y1 = fa[:h], ya[:h]
    if np.var(f1) > 0:
        lam = float(np.clip(np.cov(f1, y1, ddof=1)[0, 1] / (np.var(f1, ddof=1) + 1e-12), 0, 1))
    else:
        lam = 1.0
    return ppi(f, fa[h:], ya[h:], N, lam=lam)  # rectifier on the disjoint half


def native_prev_map():
    m = {}
    for r in (
        json.loads(l) for l in (config.RESULTS_DIR / "bias_ci.jsonl").read_text().splitlines()
    ):
        m[(r["condition"], r["model"])] = r["native_prev"]
    return m


def main():
    for p in (OUTE, OUTC):
        if p.exists():
            p.unlink()
    deb = [json.loads(l) for l in (config.RESULTS_DIR / "debias.jsonl").read_text().splitlines()]
    npv = native_prev_map()
    # The slug "civil_comments_toxic" has the bias_ci key "civil_comments/toxic".
    agg_e = {"same": [0, 0], "split": [0, 0], "fixed": [0, 0]}
    buckets = defaultdict(lambda: {"ppi_cov": [], "ppi_w": [], "wsr_cov": [], "wsr_w": []})
    for x in deb:
        slug, model = x["condition"], x["model"]
        if slug == "cremad_angry":
            continue
        try:
            f, gold = cell(slug, model)
        except FileNotFoundError:
            continue
        N = len(f)
        truth = int(gold.sum())
        # (1) Lambda tuning at n = 100.
        for r in range(300):
            a = np.random.default_rng(r).choice(N, min(100, N), replace=False)
            same = ppi_pp(f, f[a], gold[a], N)
            split = split_lambda_ppi(f, f[a], gold[a], N)
            fixed = ppi(f, f[a], gold[a], N, lam=1.0)
            for k, res in [("same", same), ("split", split), ("fixed", fixed)]:
                agg_e[k][0] += int(res["lo"] <= truth <= res["hi"])
                agg_e[k][1] += 1
        # (2) WSR by prevalence at n = 100. The bucket is the native prevalence of the
        # condition, or the prevalence of the pool when bias_ci.jsonl has no entry for the cell.
        prev = None
        for (c, mdl), v in npv.items():
            if mdl == model and c.replace("/", "_") == slug:
                prev = v
                break
        if prev is None:
            prev = x["prevalence"]
        bucket = "<1%" if prev < 0.01 else "1-10%" if prev < 0.10 else ">10%"
        pc = pw = wc = ww = 0
        for r in range(200):
            a = np.random.default_rng(1000 + r).choice(N, min(100, N), replace=False)
            p = ppi_pp(f, f[a], gold[a], N)
            pc += int(p["lo"] <= truth <= p["hi"])
            pw += p["hi"] - p["lo"]
            w = wsr_count_ci(f, f[a], gold[a], N)
            wc += int(w["lo"] <= truth <= w["hi"])
            ww += w["hi"] - w["lo"]
        buckets[bucket]["ppi_cov"].append(pc / 200)
        buckets[bucket]["ppi_w"].append(pw / 200)
        buckets[bucket]["wsr_cov"].append(wc / 200)
        buckets[bucket]["wsr_w"].append(ww / 200)

    with open(OUTE, "w") as f:
        for k, (h, t) in agg_e.items():
            rec = {"lambda_mode": k, "coverage": h / t, "cells_x_reps": t}
            f.write(json.dumps(rec) + "\n")
            print(f"lambda {k:6s}: coverage={h / t:.1%}", flush=True)
    print()
    with open(OUTC, "w") as f:
        for b in ["<1%", "1-10%", ">10%"]:
            d = buckets[b]
            if not d["ppi_cov"]:
                continue
            rec = {
                "bucket": b,
                "n_cells": len(d["ppi_cov"]),
                "ppi_cov": float(np.mean(d["ppi_cov"])),
                "ppi_width": float(np.mean(d["ppi_w"])),
                "wsr_cov": float(np.mean(d["wsr_cov"])),
                "wsr_width": float(np.mean(d["wsr_w"])),
            }
            rec["width_ratio"] = rec["wsr_width"] / rec["ppi_width"] if rec["ppi_width"] else 0
            f.write(json.dumps(rec) + "\n")
            print(
                f"prev {b:6s} ({rec['n_cells']:2d} cells): PPI++ cov={rec['ppi_cov']:.0%} w={rec['ppi_width']:.1f}"
                f" | WSR cov={rec['wsr_cov']:.0%} w={rec['wsr_width']:.1f} ({rec['width_ratio']:.1f}x)",
                flush=True,
            )


if __name__ == "__main__":
    main()
