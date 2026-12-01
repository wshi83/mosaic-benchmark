"""Semantic retrieval on the UQE datasets (UQE's Table 2).

The methods are UQE (Dai et al., 2024) with online learning, UDF with uniform sampling,
MIPS and the long-context baseline. The metric is the F1 of the retrieved rows against the
gold positives, with the recall capped at the budget: TP / min(B, number of positives).

Reads data/processed/<dataset>.parquet and embeddings/<dataset>/, and appends one record
per query to results/uqe_validation/retrieval.jsonl. The script calls the chat model on
Azure OpenAI (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY); MIPS on the text datasets also
calls the embeddings endpoint of OpenAI (OPENAI_API_KEY).

Usage:
    python -m experiments.uqe_validation.run_retrieval --quick
    python -m experiments.uqe_validation.run_retrieval [--conditions k ...] [--methods ...]
"""

import argparse
import asyncio

import numpy as np

from experiments.runner import Bench, append_result
from mosaic import config
from mosaic.baselines.lc_llm import lc_retrieve
from mosaic.baselines.lc_prompts import LC_RETR_SYSTEM, ROW_HEADER
from mosaic.baselines.mips import mips_retrieve
from mosaic.baselines.udf import udf_retrieve
from mosaic.kernels.retrieval import f1_score_retrieval, retrieve
from mosaic.llm.client import OpenAIClient
from mosaic.oracle_prompts import CONDITIONS
from mosaic.uql.planner import compile_query


async def query_embedding(bench, key, client):
    """Embed the natural-language condition with the embedder that matches the dataset.

    CLEVR uses the CLIP text tower. The text datasets use config.EMBED_MODEL, and the request
    is entered in the cost log.
    """
    cond = CONDITIONS[key]["where"]
    if bench.dataset == "clevr":
        import open_clip
        import torch

        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14-quickgelu", pretrained="openai"
        )
        tok = open_clip.get_tokenizer("ViT-L-14-quickgelu")
        with torch.no_grad():
            return model.encode_text(tok([cond])).float().numpy().ravel()
    ecli = OpenAIClient(ledger=client.ledger, cache=client.cache, provider="openai")
    vecs = await ecli._post(
        "embeddings", {"model": config.EMBED_MODEL, "input": [cond], "dimensions": 1024}
    )
    ecli.ledger.record(
        config.EMBED_MODEL, f"retr/{key}/mips", vecs.get("usage", {}).get("prompt_tokens", 0), 0
    )
    await ecli.close()
    return np.array(vecs["data"][0]["embedding"], dtype=np.float32)


async def run_condition(bench, key, client, methods, trials, budget):
    gt = bench.gt_mask(key)
    uql = f'SELECT * FROM {bench.dataset} WHERE "{CONDITIONS[key]["where"]}" LIMIT {budget}'
    plan = compile_query(uql, table_size=bench.n, budget_retrieval=budget)
    assert any(o.kind == "WHERE_LIMIT" for o in plan.ops), plan.describe()

    for trial in range(trials):
        for method in methods:
            if method == "mips" and trial > 0:
                continue  # deterministic
            tag = f"retr/{key}/{method}"
            spent0 = client.ledger.spent()
            history = None
            if method == "uqe":
                oracle = bench.make_oracle(key, client, tag)
                positives, _, history = await retrieve(
                    bench.embeddings, oracle, budget=budget, seed=trial
                )
            elif method == "udf":
                oracle = bench.make_oracle(key, client, tag)
                positives, _ = await udf_retrieve(bench.n, oracle, budget=budget, seed=trial)
            elif method == "mips":
                qv = await query_embedding(bench, key, client)
                positives = mips_retrieve(bench.embeddings, qv, budget=budget)
            elif method == "lc" and bench.dataset == "clevr":
                from experiments.runner import image_b64
                from mosaic.baselines.lc_llm import lc_vision

                positives, _ = await lc_vision(
                    lambda i: image_b64(bench.contents[i]),
                    lambda m, t: client.chat(
                        m, t, reasoning_effort="low", max_completion_tokens=16000
                    ),
                    LC_RETR_SYSTEM[key],
                    "Given above, the relevant images are:",
                    bench.n,
                    subset_size=budget,
                    seed=trial,
                    tag=tag,
                    mode="retrieve",
                )
            elif method == "lc":
                positives, _ = await lc_retrieve(
                    bench.contents,
                    lambda m, t: client.chat(
                        m, t, reasoning_effort="low", max_completion_tokens=16000
                    ),
                    LC_RETR_SYSTEM[key],
                    "Below are the rows:",
                    bench.n,
                    subset_size=budget,
                    seed=trial,
                    header=ROW_HEADER[bench.dataset],
                    tag=tag,
                )
            rec = {
                "task": "retrieval",
                "condition": key,
                "method": method,
                "trial": trial,
                "budget": budget,
                "n_retrieved": int(len(positives)),
                "f1": f1_score_retrieval(np.asarray(positives, dtype=int), gt, budget),
                "cost_usd": client.ledger.spent() - spent0,
            }
            if history is not None:  # per-step oracle labels for the recall curves of make_plots
                rec["history"] = [
                    [b, [int(x) if x is not None else 0 for x in l]] for b, l in history
                ]
            append_result("uqe_validation/retrieval.jsonl", rec)
            print(
                f"{key} {method} t{trial}: f1={rec['f1']:.3f} "
                f"n={rec['n_retrieved']} ${rec['cost_usd']:.3f}",
                flush=True,
            )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--methods", nargs="*", default=["uqe", "udf", "mips", "lc"])
    ap.add_argument("--trials", type=int, default=config.N_TRIALS_EXPENSIVE)
    ap.add_argument("--budget", type=int, default=config.B_RETRIEVAL)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.conditions, args.trials, args.budget = ["imdb/positive"], 1, 32

    client = OpenAIClient()
    benches = {}
    for key in args.conditions:
        ds = CONDITIONS[key]["dataset"]
        benches.setdefault(ds, Bench(ds))
        await run_condition(benches[ds], key, client, args.methods, args.trials, args.budget)
    await client.close()
    print("ledger:", client.ledger.spent_by_tag())


if __name__ == "__main__":
    asyncio.run(main())
