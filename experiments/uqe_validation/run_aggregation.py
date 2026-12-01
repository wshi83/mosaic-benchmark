r"""Conditional aggregation on the UQE datasets (UQE's Tables 1 and 5).

UQE (Dai et al., 2024) runs the compiled plan (AGG_WHERE, the stratified-sampling kernel),
UDF samples uniformly, and lc is the long-context prompt over a subset. The cost per query
is the difference of the cost log before and after the query.

Reads data/processed/<dataset>.parquet and embeddings/<dataset>/, and appends one record
per query to results/uqe_validation/aggregation.jsonl. The script calls the chat model on
Azure OpenAI and needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY.

Usage:
    python -m experiments.uqe_validation.run_aggregation --quick
    python -m experiments.uqe_validation.run_aggregation --conditions imdb/positive \
        --methods uqe udf lc
    python -m experiments.uqe_validation.run_aggregation     # all conditions
"""

import argparse
import asyncio

from experiments.runner import Bench, append_result
from mosaic import config
from mosaic.baselines.lc_llm import lc_aggregate_count
from mosaic.baselines.lc_prompts import LC_AGG_SYSTEM, ROW_HEADER, USER_PREFIX_AGG
from mosaic.baselines.udf import udf_aggregate_count
from mosaic.kernels.aggregation import aggregate_count
from mosaic.llm.client import OpenAIClient
from mosaic.metrics import relative_error
from mosaic.oracle_prompts import CONDITIONS
from mosaic.uql.planner import compile_query


async def run_condition(bench, key, client, methods, trials, budget, out):
    truth = int(bench.gt_mask(key).sum())
    uql = f'SELECT COUNT(*) FROM {bench.dataset} WHERE "{CONDITIONS[key]["where"]}"'
    plan = compile_query(uql, table_size=bench.n, budget_agg=budget)
    assert any(o.kind == "AGG_WHERE" for o in plan.ops), plan.describe()

    for trial in range(trials):
        for method in methods:
            tag = f"agg/{key}/{method}"
            spent0 = client.ledger.spent()
            if method == "uqe":
                oracle = bench.make_oracle(key, client, tag)
                est, *_ = await aggregate_count(
                    bench.embeddings,
                    oracle,
                    budget=budget,
                    n_strata=config.N_STRATA,
                    seed=trial,
                    clusters=bench.clusters,
                )
            elif method == "udf":
                oracle = bench.make_oracle(key, client, tag)
                est, _ = await udf_aggregate_count(bench.n, oracle, budget=budget, seed=trial)
            elif method == "lc" and bench.dataset == "clevr":
                from experiments.runner import image_b64
                from mosaic.baselines.lc_llm import lc_vision

                est, _ = await lc_vision(
                    lambda i: image_b64(bench.contents[i]),
                    lambda m, t: client.chat(
                        m, t, reasoning_effort="low", max_completion_tokens=16000
                    ),
                    LC_AGG_SYSTEM[key],
                    "Please output a single number, which is the total number of "
                    "images that satisfy the condition.",
                    bench.n,
                    subset_size=budget,
                    seed=trial,
                    tag=tag,
                    mode="count",
                )
            elif method == "lc":
                est, _ = await lc_aggregate_count(
                    bench.contents,
                    lambda m, t: client.chat(
                        m, t, reasoning_effort="low", max_completion_tokens=16000
                    ),
                    LC_AGG_SYSTEM[key],
                    USER_PREFIX_AGG[bench.dataset],
                    bench.n,
                    subset_size=budget,
                    seed=trial,
                    header=ROW_HEADER[bench.dataset].title(),
                    tag=tag,
                )
            rec = {
                "task": "aggregation",
                "condition": key,
                "method": method,
                "trial": trial,
                "budget": budget,
                "estimate": est,
                "true": truth,
                "rel_err": relative_error(est, truth),
                "cost_usd": client.ledger.spent() - spent0,
            }
            append_result("uqe_validation/aggregation.jsonl", rec)
            print(
                f"{key} {method} t{trial}: est={est:.0f} true={truth} "
                f"err={rec['rel_err']:.2%} ${rec['cost_usd']:.3f}",
                flush=True,
            )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--methods", nargs="*", default=["uqe", "udf", "lc"])
    ap.add_argument("--trials", type=int, default=config.N_TRIALS_CHEAP)
    ap.add_argument("--budget", type=int, default=config.B_AGG)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.conditions, args.trials, args.budget = ["imdb/positive"], 1, 32

    client = OpenAIClient()
    benches = {}
    for key in args.conditions:
        ds = CONDITIONS[key]["dataset"]
        benches.setdefault(ds, Bench(ds))
        await run_condition(
            benches[ds],
            key,
            client,
            args.methods,
            args.trials,
            args.budget,
            "uqe_validation/aggregation.jsonl",
        )
    await client.close()
    print("ledger:", client.ledger.spent_by_tag())


if __name__ == "__main__":
    asyncio.run(main())
