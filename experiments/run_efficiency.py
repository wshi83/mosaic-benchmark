"""Interval width at a 100-row anchor and the effective-sample multiplier.

For each of the 61 cells: coverage and mean interval width of the naive, classical, PPI
(lam=1), PPI++ and stratified-PPI estimators (census variance with finite-population
correction, mosaic/ppi.py), the number of gold labels the classical estimator needs to
match the width of PPI++, the oracle-label correlation rho, and tau = 1/(1-rho^2) against
the threshold rho^2 = 1/2 (tau = 2) of Dorner, Nastl and Hardt (2025).

Reads the cells from results/debias.jsonl and their labels from
results/oracle_sweep/<condition>.jsonl. Stratified PPI also needs the k-means strata in
embeddings/ext/<dataset>/clusters.npy, which the first engine run on a dataset writes; the
script stops if that file is missing. Writes results/efficiency.jsonl.

Usage:
    python -m experiments.run_efficiency [--n 100] [--reps 400]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mosaic import config
from mosaic.ppi import classical, naive_oracle, ppi, ppi_pp, strat_ppi

SWEEP = config.RESULTS_DIR / "oracle_sweep"
EMB = Path(config.__file__).resolve().parents[1] / "embeddings" / "ext"
OUT = config.RESULTS_DIR / "efficiency.jsonl"

# Embedding family of each slug prefix. Its cached clusters.npy gives the strata of stratified PPI.
FAMILY = {
    "amazon": "amazon_reviews",
    "civil_comments": "civil_comments",
    "goemotions": "go_emotions",
    "clinc": "clinc150",
    "massive": "massive",
    "coco": "coco",
    "inat": "inat2021",
    "cremad": "cremad",
    "k400": "kinetics400",
    "msrvtt": "msrvtt",
}


def family_of(slug):
    for k, v in FAMILY.items():
        if slug.startswith(k):
            return v
    return None


def load_cell(slug, model):
    rows = [json.loads(l) for l in (SWEEP / f"{slug}.jsonl").read_text().splitlines()]
    gold = np.array([r["gold"] for r in rows])
    rid = np.array([r["row_id"] for r in rows])
    raw = np.array([r["labels"].get(model) for r in rows], dtype=object)
    f = np.where(np.array([x is not None for x in raw]), raw, 0).astype(int)
    fam = family_of(slug)
    strata = None
    if fam is not None:
        cp = EMB / fam / "clusters.npy"
        if not cp.exists():
            raise SystemExit(
                f"{cp} is missing: stratified PPI needs the k-means strata that "
                "the first engine run on a dataset writes"
            )
        cl = np.load(cp, mmap_mode="r")
        if rid.max() < len(cl):
            strata = np.asarray(cl[rid])
    return f, gold, strata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    deb = [json.loads(l) for l in (config.RESULTS_DIR / "debias.jsonl").read_text().splitlines()]
    n = args.n
    for x in deb:
        slug, model = x["condition"], x["model"]
        if slug == "cremad_angry":  # degenerate audio condition (274/300 nulls)
            continue
        try:
            f, gold, strata = load_cell(slug, model)
        except FileNotFoundError:
            continue
        N = len(f)
        truth = int(gold.sum())
        if np.var(f) == 0:  # saturated oracle -> rho undefined
            rho = None
        else:
            rho = float(np.corrcoef(f, gold)[0, 1])
        acc = {k: {"hits": 0, "w": 0.0} for k in ["naive", "classical", "ppi", "ppipp", "strat"]}
        for r in range(args.reps):
            rng = np.random.default_rng(r)
            idx = rng.choice(N, min(n, N), replace=False)
            res = {
                "naive": naive_oracle(f, N),
                "classical": classical(gold[idx], N),
                "ppi": ppi(f, f[idx], gold[idx], N),
                "ppipp": ppi_pp(f, f[idx], gold[idx], N),
            }
            if strata is not None:
                res["strat"] = strat_ppi(f, strata, f[idx], gold[idx], strata[idx], N)
            for k, v in res.items():
                acc[k]["hits"] += int(v["lo"] <= truth <= v["hi"])
                acc[k]["w"] += v["hi"] - v["lo"]
        rec = {
            "condition": slug,
            "model": model,
            "N": N,
            "prevalence": x["prevalence"],
            "rho": rho,
            "tau": (1.0 / (1.0 - rho**2)) if rho is not None else None,
        }
        for k, v in acc.items():
            if v["w"] > 0:
                rec[k + "_cov"] = v["hits"] / args.reps
                rec[k + "_width"] = v["w"] / args.reps
        # Labels the classical estimator needs to match the PPI++ width (width ~ 1/sqrt(n)).
        if "classical_width" in rec and "ppipp_width" in rec and rec["ppipp_width"] > 0:
            rec["classical_n_to_match"] = n * (rec["classical_width"] / rec["ppipp_width"]) ** 2
        with open(OUT, "a") as fo:
            fo.write(json.dumps(rec) + "\n")
        print(
            f"{slug:24s} {model:18s} rho={rec['rho'] if rho is None else round(rho, 2)} "
            f"tau={None if rho is None else round(rec['tau'], 2)} "
            f"ppi++ cov={rec.get('ppipp_cov', 0):.0%} w={rec.get('ppipp_width', 0):.1f} "
            f"vs classical w={rec.get('classical_width', 0):.1f}",
            flush=True,
        )
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
