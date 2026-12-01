"""Engine runs on the text conditions: aggregation, retrieval and group-by.

Runs the registered text conditions with the methods uqe, uqe_b<batch>, udf, mips and lc,
the gpt-5.4-nano oracle, and bootstrap intervals on the aggregation estimates of uqe and
uqe_b<batch>. The method uqe runs the kernels of UQE (Dai et al., 2024), and uqe_b<batch>
runs them with <batch> rows per oracle prompt.

Reads data/processed/ext/<dataset>.parquet and embeddings/ext/<dataset>/, and appends one
record per run to results/aggregation.jsonl, results/retrieval.jsonl and
results/groupby.jsonl. The script calls the OpenAI API and needs OPENAI_API_KEY.

Usage:
    python -m experiments.run_text --quick
    python -m experiments.run_text --task agg [--conditions k ...] [--budget B]
    python -m experiments.run_text --task retr ...
    python -m experiments.run_text --task groupby
"""

import argparse
import asyncio
import collections

import numpy as np

from experiments.runner import Bench, append_result
from mosaic import config
from mosaic.baselines.mips import mips_retrieve
from mosaic.baselines.udf import udf_aggregate_count, udf_retrieve
from mosaic.conditions import TEXT_CONDITIONS, TEXT_GROUPBY, row_oracle_messages
from mosaic.kernels.aggregation import aggregate_count, stratified_sample
from mosaic.kernels.groupby import parse_category_indices, parse_taxonomy
from mosaic.kernels.retrieval import f1_score_retrieval, retrieve
from mosaic.llm.batched import make_batched_oracle
from mosaic.llm.client import OpenAIClient, parse_bool
from mosaic.metrics import emd_groups, relative_error
from mosaic.stats import stratified_bootstrap_ci

ORACLE_MODEL = config.NANO_MODEL


class MosaicBench(Bench):
    """Bench over data/processed/ext and embeddings/ext (dataset name 'ext/<ds>')."""

    def gt_mask_text(self, cond_key):
        """Return the boolean gold mask of a text condition over the rows."""
        gt = TEXT_CONDITIONS[cond_key]["gt"]
        return np.array([gt(l) for l in self.labels], dtype=bool)

    def make_oracle_text(self, cond_key, client, tag):
        """Return the per-row oracle of a text condition.

        The oracle is an async function that maps a list of row indices to a list of
        verdicts (1, 0, or None for a reply that cannot be parsed).
        """
        c = TEXT_CONDITIONS[cond_key]

        async def one(i):
            msgs = row_oracle_messages(c["unit"], c["where"], self.contents[i])
            return parse_bool(await client.chat(msgs, tag=tag, model=ORACLE_MODEL))

        async def oracle_batch(indices):
            return list(await asyncio.gather(*[one(i) for i in indices]))

        return oracle_batch

    def make_oracle_batched(self, cond_key, client, tag, batch_size):
        """Return the oracle of a text condition that judges `batch_size` rows per prompt."""
        c = TEXT_CONDITIONS[cond_key]
        return make_batched_oracle(
            client,
            c["where"],
            lambda i: self.contents[i],
            tag,
            batch_size=batch_size,
            model=ORACLE_MODEL,
        )


BENCHES = {}


def bench_for(cond):
    ds = cond["dataset"]
    if ds not in BENCHES:
        BENCHES[ds] = MosaicBench(ds)
    return BENCHES[ds]


async def lc_generic(bench, c, client, tag, budget, seed, mode):
    """Run the generic lc baseline, as in the long-context baseline of UQE.

    A uniform subset of `budget` rows goes into one prompt. With mode "count" the model
    counts the matching rows; with any other mode it lists them.

    Returns:
        A pair (result, sampled row ids). The result is the count scaled from the subset to
        the table in count mode, and the array of matching row ids otherwise.
    """
    rng = np.random.default_rng(seed)
    sample = rng.choice(bench.n, size=min(budget, bench.n), replace=False)
    body = "\n".join(
        f"**item_{j}**:\n{bench.contents[i][:4000]}" for j, i in enumerate(sample.tolist())
    )
    if mode == "count":
        sysmsg = (
            f"You are shown {len(sample)} {c['unit']}s. Count how many satisfy: "
            f"{c['where']}. In the end output **only** a single number."
        )
    else:
        sysmsg = (
            f"You are shown {len(sample)} {c['unit']}s. Find every item where "
            f"{c['where']}. Output only a list of indices like [item_3, item_7]."
        )
    reply = await client.chat(
        [{"role": "system", "content": sysmsg}, {"role": "user", "content": body}],
        tag=tag,
        model=ORACLE_MODEL,
        reasoning_effort="low",
        max_completion_tokens=16000,
    )
    import re

    if mode == "count":
        nums = re.findall(r"\d+", reply.replace(",", ""))
        if not nums:
            raise ValueError(f"lc no number: {reply[:120]}")
        return int(nums[-1]) / len(sample) * bench.n, sample
    local = {int(m) for m in re.findall(r"(?:_|\b)(\d+)", reply) if int(m) < len(sample)}
    return np.array([int(sample[i]) for i in sorted(local)]), sample


async def run_agg(keys, client, methods, trials, budget):
    for key in keys:
        c = TEXT_CONDITIONS[key]
        if "agg" not in c["task"]:
            continue
        bench = bench_for(c)
        truth = int(bench.gt_mask_text(key).sum())
        for trial in range(trials):
            for method in methods:
                tag = f"ext/agg/{key}/{method}"
                spent0 = client.ledger.spent()
                ci = None
                if method == "uqe" or method.startswith("uqe_b"):
                    oracle = (
                        bench.make_oracle_text(key, client, tag)
                        if method == "uqe"
                        else bench.make_oracle_batched(key, client, tag, int(method.split("_b")[1]))
                    )
                    est, sidx, fv = await aggregate_count(
                        bench.embeddings,
                        oracle,
                        budget=budget,
                        n_strata=config.N_STRATA,
                        seed=trial,
                        clusters=bench.clusters,
                    )
                    valid = ~np.isnan(fv)
                    ci = stratified_bootstrap_ci(
                        sidx[valid], fv[valid], bench.clusters, bench.n, n_boot=500, seed=trial
                    )
                elif method == "udf":
                    oracle = bench.make_oracle_text(key, client, tag)
                    est, _ = await udf_aggregate_count(bench.n, oracle, budget, seed=trial)
                elif method == "lc":
                    est, _ = await lc_generic(bench, c, client, tag, budget, trial, "count")
                rec = {
                    "task": "agg",
                    "condition": key,
                    "method": method,
                    "trial": trial,
                    "budget": budget,
                    "estimate": est,
                    "true": truth,
                    "rel_err": relative_error(est, truth),
                    "cost_usd": client.ledger.spent() - spent0,
                }
                if ci:
                    rec["ci90"], rec["ci95"] = ci[0.90], ci[0.95]
                    rec["ci95_covers"] = int(ci[0.95][0] <= truth <= ci[0.95][1])
                append_result("aggregation.jsonl", rec)
                print(
                    f"{key} {method} t{trial} B{budget}: est={est:.0f} true={truth} "
                    f"err={rec['rel_err']:.2%} ${rec['cost_usd']:.3f}",
                    flush=True,
                )


async def run_retr(keys, client, methods, trials, budget):
    for key in keys:
        c = TEXT_CONDITIONS[key]
        if "retr" not in c["task"]:
            continue
        bench = bench_for(c)
        gt = bench.gt_mask_text(key)
        qv = None
        for trial in range(trials):
            for method in methods:
                if method == "mips" and trial > 0:
                    continue
                tag = f"ext/retr/{key}/{method}"
                spent0 = client.ledger.spent()
                history = None
                if method == "uqe" or method.startswith("uqe_b"):
                    oracle = (
                        bench.make_oracle_text(key, client, tag)
                        if method == "uqe"
                        else bench.make_oracle_batched(key, client, tag, int(method.split("_b")[1]))
                    )
                    positives, _, history = await retrieve(
                        bench.embeddings, oracle, budget=budget, seed=trial
                    )
                elif method == "udf":
                    oracle = bench.make_oracle_text(key, client, tag)
                    positives, _ = await udf_retrieve(bench.n, oracle, budget, seed=trial)
                elif method == "mips":
                    if qv is None:
                        ecli = OpenAIClient(
                            ledger=client.ledger, cache=client.cache, provider="openai"
                        )
                        v = await ecli._post(
                            "embeddings",
                            {
                                "model": config.EMBED_MODEL,
                                "input": [c["where"]],
                                "dimensions": 1024,
                            },
                        )
                        ecli.ledger.record(
                            config.EMBED_MODEL, tag, v.get("usage", {}).get("prompt_tokens", 0), 0
                        )
                        await ecli.close()
                        qv = np.array(v["data"][0]["embedding"], dtype=np.float32)
                    positives = mips_retrieve(bench.embeddings, qv, budget)
                elif method == "lc":
                    positives, _ = await lc_generic(
                        bench, c, client, tag, budget, trial, "retrieve"
                    )
                rec = {
                    "task": "retr",
                    "condition": key,
                    "method": method,
                    "trial": trial,
                    "budget": budget,
                    "n_retrieved": int(len(positives)),
                    "f1": f1_score_retrieval(np.asarray(positives, dtype=int), gt, budget),
                    "cost_usd": client.ledger.spent() - spent0,
                }
                if history is not None:
                    rec["n_steps"] = len(history)
                append_result("retrieval.jsonl", rec)
                print(
                    f"{key} {method} t{trial}: f1={rec['f1']:.3f} "
                    f"n={rec['n_retrieved']} ${rec['cost_usd']:.3f}",
                    flush=True,
                )


async def run_groupby(client, trials):
    for gkey, g in TEXT_GROUPBY.items():
        bench = bench_for(g)
        labs = bench.labels
        if g["filter"]:
            fmask = bench.gt_mask_text(g["filter"])
            gt_counts = collections.Counter(
                g["gt_group"](labs[i]) for i in range(bench.n) if fmask[i]
            )
        else:
            gt_counts = collections.Counter(g["gt_group"](l) for l in labs)
        gt = list(gt_counts.most_common())
        for trial in range(trials):
            for method in ("uqe", "lc"):
                tag = f"ext/groupby/{gkey}/{method}"
                spent0 = client.ledger.spent()
                pred = await (
                    uqe_groupby_text(bench, g, client, tag, trial)
                    if method == "uqe"
                    else lc_groupby_text(bench, g, client, tag, trial)
                )
                ecli = OpenAIClient(ledger=client.ledger, cache=client.cache, provider="openai")
                names = [p[0] for p in pred] + [x[0] for x in gt[:15]]
                v = await ecli._post(
                    "embeddings", {"model": config.EMBED_MODEL, "input": names, "dimensions": 1024}
                )
                await ecli.close()
                vmat = np.array([d["embedding"] for d in v["data"]], dtype=np.float32)
                emd = emd_groups(pred, gt[:15], lambda _: vmat)
                rec = {
                    "task": "groupby",
                    "config": gkey,
                    "method": method,
                    "trial": trial,
                    "pred": pred[:12],
                    "emd": emd,
                    "cost_usd": client.ledger.spent() - spent0,
                }
                append_result("groupby.jsonl", rec)
                print(
                    f"{gkey} {method} t{trial}: EMD={emd:.3f} ${rec['cost_usd']:.3f} "
                    f"pred={[p[0] for p in pred][:5]}",
                    flush=True,
                )


async def uqe_groupby_text(bench, g, client, tag, trial):
    """Estimate the group masses of a group-by configuration with the uqe method.

    The oracle filters a stratified sample of config.B_AGG rows (when the configuration has
    a filter), a taxonomy is built from the first config.B_TAXONOMY rows that remain, and
    every remaining row is classified. A group's mass is the sum of the importance weights
    of the rows assigned to it.

    Returns:
        Up to ten (group name, mass) pairs with positive mass, largest first.
    """
    rng = np.random.default_rng(trial)
    sample = stratified_sample(bench.clusters, config.B_AGG, rng)
    sc = bench.clusters[sample]
    size = dict(zip(*np.unique(bench.clusters, return_counts=True)))
    ins = dict(zip(*np.unique(sc, return_counts=True)))
    w_all = np.array([size[x] / ins[x] for x in sc])
    if g["filter"]:
        oracle = bench.make_oracle_text(g["filter"], client, tag)
        f = await oracle(sample.tolist())
        keep = np.array([x == 1 for x in f])
        pool, weights = sample[keep], w_all[keep]
    else:
        pool, weights = sample, w_all
    if len(pool) < 2:
        raise RuntimeError(f"{tag}: too few rows after filter")
    body = "\n".join(
        f"**item_{j}**:\n{bench.contents[i][:3000]}"
        for j, i in enumerate(pool[: config.B_TAXONOMY])
    )
    tax_sys = (
        f'Analyze the items and summarize "{g["attribute"]}" into groups. '
        "Output one line per group in the form <descriptive group name>,<count> "
        "— e.g.:\nbilling question,7\ndelivery delay,4\nDo NOT write the literal "
        "word 'group'; use a short real name for each group."
    )
    reply = await client.chat(
        [{"role": "system", "content": tax_sys}, {"role": "user", "content": body}],
        tag=tag,
        model=ORACLE_MODEL,
        reasoning_effort="low",
        max_completion_tokens=16000,
    )
    taxonomy = parse_taxonomy(reply)
    if not taxonomy:
        raise RuntimeError(f"empty taxonomy: {reply[:120]}")
    cat_list = "\n".join(f"[{j}]: {x}" for j, x in enumerate(taxonomy))
    cls_sys = (
        f"Classify {g['attribute']} of the item into one or several categories:\n"
        f"{cat_list}\nOnly reply the index/indices, e.g.: [0, 3]"
    )

    async def classify(i):
        r = await client.chat(
            [
                {"role": "system", "content": cls_sys},
                {"role": "user", "content": bench.contents[int(i)][:3000]},
            ],
            tag=tag,
            model=ORACLE_MODEL,
        )
        return parse_category_indices(r, len(taxonomy))

    assignments = await asyncio.gather(*[classify(i) for i in pool])
    masses = np.zeros(len(taxonomy))
    for w, cats in zip(weights, assignments):
        for x in cats:
            masses[x] += w
    est = sorted(zip(taxonomy, masses), key=lambda kv: -kv[1])[:10]
    return [(a, float(b)) for a, b in est if b > 0]


async def lc_groupby_text(bench, g, client, tag, trial):
    """Group a uniform sample of config.B_AGG rows in one long-context prompt.

    Returns:
        (group name, count) pairs, with the counts scaled from the sample to the table. If
        the reply has no "name,count" line, the group names alone, each with the table size.
    """
    rng = np.random.default_rng(trial)
    sample = rng.choice(bench.n, size=config.B_AGG, replace=False)
    body = "\n".join(
        f"**item_{j}**:\n{bench.contents[i][:3000]}" for j, i in enumerate(sample.tolist())
    )
    sysmsg = (
        f'Analyze all items and summarize "{g["attribute"]}" into groups. '
        "Output one line per group in the form <descriptive group name>,<count> "
        "— e.g.:\nbilling question,7\ndelivery delay,4\nDo NOT write the literal "
        "word 'group'; use a short real name for each group."
    )
    reply = await client.chat(
        [{"role": "system", "content": sysmsg}, {"role": "user", "content": body}],
        tag=tag,
        model=ORACLE_MODEL,
        reasoning_effort="low",
        max_completion_tokens=16000,
    )
    import re

    groups = []
    for line in reply.splitlines():
        m = re.match(r"^\s*\"?(.+?)\"?\s*,\s*(\d+)\s*$", line.strip())
        if m:
            groups.append((m.group(1), int(m.group(2)) / len(sample) * bench.n))
    if not groups:
        groups = [(x, bench.n) for x in parse_taxonomy(reply)]
    return groups


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["agg", "retr", "groupby", "all"], default="all")
    ap.add_argument("--conditions", nargs="*", default=list(TEXT_CONDITIONS))
    ap.add_argument("--methods", nargs="*", default=["uqe", "uqe_b16", "udf", "mips", "lc"])
    ap.add_argument("--trials", type=int, default=config.N_TRIALS_CHEAP)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.conditions = ["clinc/travel", "clinc/cancel"]
        args.trials = 1
        args.budget = 32

    client = OpenAIClient(provider="openai")
    if args.task in ("agg", "all"):
        await run_agg(
            args.conditions,
            client,
            [m for m in args.methods if m != "mips"],
            args.trials,
            args.budget or config.B_AGG,
        )
    if args.task in ("retr", "all"):
        await run_retr(
            args.conditions, client, args.methods, args.trials, args.budget or config.B_RETRIEVAL
        )
    if args.task in ("groupby", "all"):
        await run_groupby(client, min(args.trials, 3))
    await client.close()
    print(f"total spend: ${client.ledger.spent():.2f}")


if __name__ == "__main__":
    asyncio.run(main())
