"""Group-by with abstraction on the UQE datasets (UQE's Table 3, EMD metric).

The UQE plan (Dai et al., 2024) is fused: the oracle applies the WHERE filter to a
stratified sample (the proposal of the aggregation kernel), a taxonomy is built from up to
16 of the rows that match, the matched rows are classified one per prompt (with UQE's
group-by prompts), and the group masses are estimated from their importance weights. If
fewer than two sampled rows match, the rows that the online-learning retrieval finds are
used instead. The long-context baseline (lc) groups a uniform subset of rows in one prompt.
The EMD ground distance is 1 - cos of the text embeddings of the group names.

Ground-truth distributions: the ABCD subflow counts within the condition's flow, and the
AirDialog outcome counts. (The ABCD single_item ground truth uses the product names of
the scenarios.)

Reads data/processed/<dataset>.parquet, embeddings/<dataset>/ and data/raw/abcd_v1.1.json,
and appends one record per run to results/uqe_validation/groupby.jsonl. The script calls
the chat model on Azure OpenAI (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY) and the
embeddings endpoint of OpenAI (OPENAI_API_KEY).

Usage:
    python -m experiments.uqe_validation.run_groupby [--configs k ...] [--trials N] [--methods ...]
"""

import argparse
import asyncio
import collections
import json

import numpy as np

from experiments.runner import Bench, append_result
from mosaic import config
from mosaic.baselines.lc_llm import lc_group_by
from mosaic.kernels.aggregation import stratified_sample
from mosaic.kernels.groupby import parse_category_indices, parse_taxonomy
from mosaic.kernels.retrieval import retrieve
from mosaic.llm.client import OpenAIClient
from mosaic.metrics import emd_groups
from mosaic.oracle_prompts import GROUPBY_CLASSIFY_SYSTEM, GROUPBY_CONFIGS, GROUPBY_TAXONOMY_SYSTEM


def gt_distribution(cfg_key: str, bench: Bench) -> list:
    """Return the ground-truth (name, count) list of a group-by configuration.

    Label slugs are mechanically normalized (underscores become spaces), so that the EMD
    ground distance compares words, not dataset-internal identifiers.
    """
    cfg = GROUPBY_CONFIGS[cfg_key]
    if cfg["dataset"] == "airdialog":
        counts = collections.Counter(l.replace("_", " ") for l in bench.labels)
        return [(k, v) for k, v in counts.most_common()]
    # ABCD: take the subflow or product names from the raw scenarios. The row order matches
    # normalize_data.normalize_abcd: train, dev and test concatenated.
    raw = json.load(open(config.RAW_DIR / "abcd_v1.1.json"))
    scen = [c["scenario"] for s in ("train", "dev", "test") for c in raw[s]]
    mask = bench.gt_mask(cfg["filter_condition"])
    if cfg_key == "abcd/account_access_types":
        vals = [scen[i]["subflow"].replace("_", " ") for i in range(bench.n) if mask[i]]
    else:  # single items: product names mentioned in the scenario
        vals = []
        for i in range(bench.n):
            if mask[i]:
                names = scen[i].get("product", {}).get("names") or []
                # UQE groups by item type without the brand ('boots', 'jacket', ...).
                vals.append(names[0].split()[-1] if names else "unknown")
    counts = collections.Counter(vals)
    return [(k, v) for k, v in counts.most_common()]


async def uqe_groupby(bench, cfg_key, client, trial):
    """Run the fused GROUP BY (+ WHERE) kernel and return the estimated group masses.

    By fusion rule 3 of UQE, the WHERE filter shares the unbiased stratified proposal with
    the aggregation: the group masses come from classifying the sampled rows that pass the
    filter, with their importance weights (the stratum size over the number of sampled rows
    of the stratum). Only when fewer than two sampled rows pass the filter do the rows found
    by the biased active retrieval replace them, with unit weights.

    Returns:
        Up to ten (group name, mass) pairs with positive mass, largest first.
    """
    cfg = GROUPBY_CONFIGS[cfg_key]
    ds = cfg["dataset"]
    tag = f"groupby/{cfg_key}/uqe"
    rng = np.random.default_rng(trial)

    sample = stratified_sample(bench.clusters, config.B_AGG, rng)
    sc = bench.clusters[sample]
    size = dict(zip(*np.unique(bench.clusters, return_counts=True)))
    ins = dict(zip(*np.unique(sc, return_counts=True)))
    w_all = np.array([size[c] / ins[c] for c in sc])

    if cfg["filter_condition"]:
        oracle = bench.make_oracle(cfg["filter_condition"], client, tag)
        f = await oracle(sample.tolist())
        keep = np.array([x == 1 for x in f])
        pool, weights = sample[keep], w_all[keep]
        if len(pool) < 2:  # rare condition: fall back to the rows that retrieval finds
            positives, _, _ = await retrieve(
                bench.embeddings, oracle, budget=config.B_AGG, seed=trial
            )
            pool, weights = positives, np.ones(len(positives))
    else:
        pool, weights = sample, w_all
    if len(pool) < 2:
        raise RuntimeError(f"{cfg_key}: filter found too few rows")

    tax_rows = pool[: config.B_TAXONOMY]
    body = "\n".join(f"**dialog_{j}**:\n{bench.contents[i]}" for j, i in enumerate(tax_rows))
    tax_sys = GROUPBY_TAXONOMY_SYSTEM[ds].format(abstract_attribute=cfg["abstract_attribute"])
    reply = await client.chat(
        [
            {"role": "system", "content": tax_sys},
            {"role": "user", "content": f"Below are the dialogs:\n{body}"},
        ],
        tag=tag,
        reasoning_effort="low",
        max_completion_tokens=16000,
    )
    taxonomy = parse_taxonomy(reply)
    if not taxonomy:
        raise RuntimeError(f"empty taxonomy: {reply[:200]}")

    cat_list = "\n".join(f"[{j}]: {g}" for j, g in enumerate(taxonomy))
    cls_sys = GROUPBY_CLASSIFY_SYSTEM[ds].format(
        attribute_short=cfg["attribute_short"], n=len(taxonomy), category_list=cat_list
    )

    async def classify(i):
        r = await client.chat(
            [
                {"role": "system", "content": cls_sys},
                {"role": "user", "content": f"Here is the dialog:\n{bench.contents[i]}"},
            ],
            tag=tag,
        )
        return parse_category_indices(r, len(taxonomy))

    assignments = await asyncio.gather(*[classify(int(i)) for i in pool])
    masses = np.zeros(len(taxonomy))
    for w, cats in zip(weights, assignments):
        for c in cats:
            masses[c] += w
    est = sorted(zip(taxonomy, masses), key=lambda x: -x[1])[:10]
    return [(g, float(m)) for g, m in est if m > 0]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(GROUPBY_CONFIGS))
    ap.add_argument("--trials", type=int, default=config.N_TRIALS_EXPENSIVE)
    ap.add_argument("--methods", nargs="*", default=["uqe", "lc"])
    args = ap.parse_args()

    client = OpenAIClient()
    ecli = OpenAIClient(ledger=client.ledger, cache=client.cache, provider="openai")

    for cfg_key in args.configs:
        cfg = GROUPBY_CONFIGS[cfg_key]
        bench = Bench(cfg["dataset"])
        gt = gt_distribution(cfg_key, bench)
        for trial in range(args.trials):
            for method in args.methods:
                tag = f"groupby/{cfg_key}/{method}"
                spent0 = client.ledger.spent()
                if method == "uqe":
                    pred = await uqe_groupby(bench, cfg_key, client, trial)
                else:
                    tax_sys = GROUPBY_TAXONOMY_SYSTEM[cfg["dataset"]].format(
                        abstract_attribute=cfg["abstract_attribute"]
                    )
                    pred, _ = await lc_group_by(
                        bench.contents,
                        lambda m, t: client.chat(
                            m, t, reasoning_effort="low", max_completion_tokens=16000
                        ),
                        tax_sys,
                        "Below are the dialogs:",
                        bench.n,
                        subset_size=config.B_AGG,
                        seed=trial,
                        tag=tag,
                    )
                names = [p[0] for p in pred] + [g[0] for g in gt]
                vecs = await ecli._post(
                    "embeddings", {"model": config.EMBED_MODEL, "input": names, "dimensions": 1024}
                )
                vmat = np.array([d["embedding"] for d in vecs["data"]], dtype=np.float32)
                emd = emd_groups(pred, gt, lambda _: vmat)
                rec = {
                    "task": "groupby",
                    "config": cfg_key,
                    "method": method,
                    "trial": trial,
                    "pred": pred,
                    "gt": gt[:15],
                    "emd": emd,
                    "cost_usd": client.ledger.spent() - spent0,
                }
                append_result("uqe_validation/groupby.jsonl", rec)
                print(
                    f"{cfg_key} {method} t{trial}: EMD={emd:.3f} "
                    f"${rec['cost_usd']:.3f} pred={[p[0] for p in pred][:6]}",
                    flush=True,
                )
    await client.close()
    await ecli.close()


if __name__ == "__main__":
    asyncio.run(main())
