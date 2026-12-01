"""LOTUS baseline at the same oracle budget as the other engines.

Runs the sem_filter operator of LOTUS (Patel et al., 2025) on the text conditions:

- Aggregation: sem_filter over a uniform sample of `budget` rows, scaled by N/budget
  (LOTUS has no sampling estimator for aggregation).
- Retrieval: sem_filter over the top-`budget` MIPS candidates, its retrieve-then-filter
  pattern.

Reads the processed text datasets and, for retrieval, their embeddings. Appends one record per
condition and trial, with method "lotus", to results/aggregation.jsonl and
results/retrieval.jsonl.

LOTUS runs gpt-5.4-nano through litellm with OPENAI_API_KEY; its cost is taken from
litellm's usage callbacks and written to the cost log. The script needs the `lotus-ai`
package of requirements-media.txt. --quick runs two conditions with one trial.

Usage:
    python -m experiments.lotus_baseline --quick
    python -m experiments.lotus_baseline --task agg --trials 3
"""

import argparse

import numpy as np
import pandas as pd

from experiments.run_text import MosaicBench, append_result
from mosaic import config
from mosaic.baselines.mips import mips_retrieve
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.kernels.retrieval import f1_score_retrieval
from mosaic.llm.ledger import CostLedger
from mosaic.metrics import relative_error

LOTUS_MODEL = "gpt-5.4-nano"


def setup_lotus(ledger, tag_holder):
    import lotus
    from lotus.models import LM

    lm = LM(model=LOTUS_MODEL)
    lotus.settings.configure(lm=lm)
    return lotus, lm


def charge(ledger, lm, tag, before):
    """Record the LOTUS spend since `before` in the cost log, from the litellm usage counters.

    Returns:
        The current (prompt, completion) token counts, the `before` of the next call.
    """
    stats = lm.stats.physical_usage
    d_in = stats.prompt_tokens - before[0]
    d_out = stats.completion_tokens - before[1]
    ledger.record(LOTUS_MODEL, tag, d_in, d_out)
    return (stats.prompt_tokens, stats.completion_tokens)


def run_lotus(task, conditions, trials, budget):
    ledger = CostLedger()
    lotus, lm = setup_lotus(ledger, None)
    benches = {}
    for key in conditions:
        c = TEXT_CONDITIONS[key]
        if task not in c["task"]:
            continue
        ds = c["dataset"]
        if ds not in benches:
            benches[ds] = MosaicBench(ds)
        bench = benches[ds]
        gt = bench.gt_mask_text(key)
        truth = int(gt.sum())
        for trial in range(trials):
            tag = f"ext/{task}/{key}/lotus"
            before = (
                lm.stats.physical_usage.prompt_tokens,
                lm.stats.physical_usage.completion_tokens,
            )
            spent0 = ledger.spent()
            rng = np.random.default_rng(trial)
            if task == "agg":
                sample = rng.choice(bench.n, size=min(budget, bench.n), replace=False)
            else:
                qv = None  # retrieval: top-budget MIPS candidates, then sem_filter
                import asyncio

                from mosaic.llm.client import OpenAIClient

                cli = OpenAIClient(ledger=ledger, provider="openai")

                async def q():
                    v = await cli._post(
                        "embeddings",
                        {"model": config.EMBED_MODEL, "input": [c["where"]], "dimensions": 1024},
                    )
                    await cli.close()
                    return np.array(v["data"][0]["embedding"], dtype=np.float32)

                qv = asyncio.run(q())
                sample = mips_retrieve(bench.embeddings, qv, budget)
            df = pd.DataFrame({"text": [bench.contents[i][:4000] for i in sample]})
            out = df.sem_filter("The following {text} satisfies: " + c["where"])
            kept_local = set(out.index.tolist())
            before = charge(ledger, lm, tag, before)
            if task == "agg":
                est = len(kept_local) / len(sample) * bench.n
                rec = {
                    "task": "agg",
                    "condition": key,
                    "method": "lotus",
                    "trial": trial,
                    "budget": budget,
                    "estimate": est,
                    "true": truth,
                    "rel_err": relative_error(est, truth),
                    "cost_usd": ledger.spent() - spent0,
                }
                append_result("aggregation.jsonl", rec)
                print(
                    f"{key} lotus t{trial}: est={est:.0f} true={truth} "
                    f"err={rec['rel_err']:.2%} ${rec['cost_usd']:.3f}",
                    flush=True,
                )
            else:
                positives = np.array([int(sample[j]) for j in kept_local], dtype=int)
                rec = {
                    "task": "retr",
                    "condition": key,
                    "method": "lotus",
                    "trial": trial,
                    "budget": budget,
                    "n_retrieved": int(len(positives)),
                    "f1": f1_score_retrieval(positives, gt, budget),
                    "cost_usd": ledger.spent() - spent0,
                }
                append_result("retrieval.jsonl", rec)
                print(
                    f"{key} lotus t{trial}: f1={rec['f1']:.3f} "
                    f"n={rec['n_retrieved']} ${rec['cost_usd']:.3f}",
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["agg", "retr", "both"], default="both")
    ap.add_argument("--conditions", nargs="*", default=list(TEXT_CONDITIONS))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.conditions, args.trials = ["clinc/travel", "clinc/cancel"], 1
    if args.task in ("agg", "both"):
        run_lotus("agg", args.conditions, args.trials, config.B_AGG)
    if args.task in ("retr", "both"):
        run_lotus("retr", args.conditions, args.trials, config.B_RETRIEVAL)


if __name__ == "__main__":
    main()
