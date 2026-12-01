"""Variance of uniform against stratified sampling for aggregation (UQE's Figure 4).

The gold labels serve as the predictor, which separates sampling variance from oracle
error, as in UQE (Dai et al., 2024). Makes no API calls.

Reads data/processed/<dataset>.parquet and embeddings/<dataset>/, and appends one record
per condition to results/uqe_validation/fig4_variance.jsonl. By default it runs all
conditions except those on CLEVR.

Usage:
    python -m experiments.uqe_validation.run_fig4 [--conditions ...]
"""

import argparse
import asyncio

import numpy as np

from experiments.runner import Bench, append_result
from mosaic import config
from mosaic.kernels.aggregation import aggregate_count
from mosaic.oracle_prompts import CONDITIONS

N_RUNS = 100


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--conditions",
        nargs="*",
        default=[k for k in CONDITIONS if CONDITIONS[k]["dataset"] != "clevr"],
    )
    args = ap.parse_args()

    benches = {}
    for key in args.conditions:
        ds = CONDITIONS[key]["dataset"]
        bench = benches.setdefault(ds, Bench(ds))
        truth = int(bench.gt_mask(key).sum())
        oracle = bench.make_gt_oracle(key)

        errs = {"stratified": [], "uniform": []}
        for seed in range(N_RUNS):
            est, *_ = await aggregate_count(
                bench.embeddings,
                oracle,
                budget=config.B_AGG,
                n_strata=config.N_STRATA,
                seed=seed,
                clusters=bench.clusters,
            )
            errs["stratified"].append(abs(est - truth) / truth)
            rng = np.random.default_rng(seed)
            u = rng.choice(bench.n, size=config.B_AGG, replace=False)
            est_u = bench.gt_mask(key)[u].mean() * bench.n
            errs["uniform"].append(abs(est_u - truth) / truth)

        rec = {"condition": key, "true": truth, "n_runs": N_RUNS}
        for m, e in errs.items():
            e = np.array(e)
            rec[m] = {
                "mean_rel_err": float(e.mean()),
                "std": float(e.std()),
                "median": float(np.median(e)),
                "q25": float(np.quantile(e, 0.25)),
                "q75": float(np.quantile(e, 0.75)),
            }
        append_result("uqe_validation/fig4_variance.jsonl", rec)
        ratio = rec["uniform"]["mean_rel_err"] / max(rec["stratified"]["mean_rel_err"], 1e-9)
        print(
            f"{key}: stratified {rec['stratified']['mean_rel_err']:.3%} vs "
            f"uniform {rec['uniform']['mean_rel_err']:.3%}  ({ratio:.2f}x better)",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
