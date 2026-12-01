"""Three ablations of the engine runs.

Each part appends its records to results/ablations.jsonl:

A. Coverage of the engine's bootstrap interval with a perfect oracle (the gold labels),
   which needs no API calls.
B. Batch-size sweep {1, 8, 16, 32, 50} of the batched oracle on selected conditions.
C. Oracle sensitivity: a six-condition subset run again with gpt-5.5.

Every part reads the processed text datasets (data/processed/ext/<dataset>.parquet) and
the engine's k-means strata (embeddings/ext/<dataset>/clusters.npy, computed from the
embeddings when the file is missing). Parts B and C also read the embeddings and call the
oracle through the OpenAI API (OPENAI_API_KEY).

Usage:
    python -m experiments.run_ablations --part A|B|C
"""

import argparse
import asyncio

import numpy as np

from experiments.run_text import MosaicBench, append_result
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.kernels.aggregation import aggregate_count
from mosaic.llm.client import OpenAIClient
from mosaic.metrics import relative_error
from mosaic.stats import coverage_experiment

# Representative text conditions: four datasets with a spread of prevalence.
BATCH_CONDS = [
    "civil_comments/toxic",
    "amazon/dissatisfied",
    "clinc/travel",
    "goemotions/gratitude",
]
SENS_CONDS = [
    "imdb/positive" if "imdb/positive" in TEXT_CONDITIONS else "clinc/travel",
    "civil_comments/toxic",
    "amazon/dissatisfied",
    "clinc/kitchen",
    "goemotions/anger",
    "massive/calendar_set",
]


def part_a():
    """Record coverage with the gold labels as oracle on every text aggregation condition.

    The gold labels cost nothing, so this part makes no API calls.
    """
    out = []
    benches = {}
    for key, c in TEXT_CONDITIONS.items():
        if "agg" not in c["task"]:
            continue
        ds = c["dataset"]
        benches.setdefault(ds, MosaicBench(ds))
        bench = benches[ds]
        cov, mean_err = coverage_experiment(
            bench.gt_mask_text(key), bench.clusters, budget=config.B_AGG, n_runs=200
        )
        rec = {
            "ablation": "ci_coverage_perfect_oracle",
            "condition": key,
            "cov90": cov[0.90],
            "cov95": cov[0.95],
            "mean_rel_err": mean_err,
        }
        append_result("ablations.jsonl", rec)
        out.append((key, cov[0.95], mean_err))
        print(f"{key}: cov95={cov[0.95]:.0%} mean_err={mean_err:.2%}", flush=True)
    print(
        f"\nPART A mean cov95 (perfect oracle): {np.mean([c for _, c, _ in out]):.0%}", flush=True
    )


async def part_b():
    client = OpenAIClient(provider="openai")
    for key in BATCH_CONDS:
        c = TEXT_CONDITIONS[key]
        bench = MosaicBench(c["dataset"])
        truth = int(bench.gt_mask_text(key).sum())
        for bs in (1, 8, 16, 32, 50):
            for trial in range(5):
                tag = f"ext/ablation/batch/{key}/b{bs}"
                spent0 = client.ledger.spent()
                oracle = bench.make_oracle_batched(key, client, tag, bs)
                est, *_ = await aggregate_count(
                    bench.embeddings,
                    oracle,
                    budget=config.B_AGG,
                    n_strata=config.N_STRATA,
                    seed=trial,
                    clusters=bench.clusters,
                )
                rec = {
                    "ablation": "batch_size",
                    "condition": key,
                    "batch_size": bs,
                    "trial": trial,
                    "estimate": est,
                    "true": truth,
                    "rel_err": relative_error(est, truth),
                    "cost_usd": client.ledger.spent() - spent0,
                }
                append_result("ablations.jsonl", rec)
                print(f"{key} b{bs} t{trial}: err={rec['rel_err']:.2%}", flush=True)
    await client.close()
    print(f"part B done, total spend ${client.ledger.spent():.2f}", flush=True)


async def part_c():
    client = OpenAIClient(provider="openai")
    for key in SENS_CONDS:
        c = TEXT_CONDITIONS[key]
        bench = MosaicBench(c["dataset"])
        truth = int(bench.gt_mask_text(key).sum())
        for model in ("gpt-5.5",):
            for trial in range(5):
                tag = f"ext/ablation/oracle/{key}/{model}"
                spent0 = client.ledger.spent()

                async def one(i, m=model):
                    from mosaic.conditions import row_oracle_messages
                    from mosaic.llm.client import parse_bool

                    msgs = row_oracle_messages(c["unit"], c["where"], bench.contents[i])
                    return parse_bool(
                        await client.chat(msgs, tag=tag, model=m, reasoning_effort="none")
                    )

                async def ob(idx):
                    return list(await asyncio.gather(*[one(i) for i in idx]))

                est, *_ = await aggregate_count(
                    bench.embeddings,
                    ob,
                    budget=config.B_AGG,
                    n_strata=config.N_STRATA,
                    seed=trial,
                    clusters=bench.clusters,
                )
                rec = {
                    "ablation": "oracle_sensitivity",
                    "condition": key,
                    "oracle": model,
                    "trial": trial,
                    "estimate": est,
                    "true": truth,
                    "rel_err": relative_error(est, truth),
                    "cost_usd": client.ledger.spent() - spent0,
                }
                append_result("ablations.jsonl", rec)
                print(
                    f"{key} {model} t{trial}: err={rec['rel_err']:.2%} ${rec['cost_usd']:.3f}",
                    flush=True,
                )
    await client.close()
    print(f"part C done, total spend ${client.ledger.spent():.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "C"], required=True)
    args = ap.parse_args()
    if args.part == "A":
        part_a()
    elif args.part == "B":
        asyncio.run(part_b())
    else:
        asyncio.run(part_c())
    print(f"part {args.part} done", flush=True)


if __name__ == "__main__":
    main()
