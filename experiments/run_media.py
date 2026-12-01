"""Engine runs on the image, audio and video conditions.

Aggregation and retrieval over the registered media conditions with the methods uqe,
uqe_b<batch>, udf and mips, and group-by with uqe and lc. Each run of a method on a
condition appends one record to results/aggregation.jsonl, results/retrieval.jsonl or
results/groupby.jsonl. A method runs config.N_TRIALS_EXPENSIVE trials per condition,
except mips, which runs once per retrieval condition; a group-by run whose taxonomy comes
back empty writes no record.

Oracles: gpt-5.4-nano with low reasoning effort for images and video frames,
gpt-audio-mini for audio. MIPS query embeddings: the CLIP text tower for images and video,
the CLAP text encoder for audio. The script calls the OpenAI API (OPENAI_API_KEY) and
needs the datasets and their embeddings, ffmpeg for the video conditions, and open_clip
and laion_clap (requirements-media.txt) for the mips method. --quick runs one trial of
coco/person (aggregation) and of speech/stop (retrieval) with a budget of 16.

Usage:
    python -m experiments.run_media --quick
    python -m experiments.run_media [--task aggretr|groupby|all] [--modality image audio video]
"""

import argparse
import asyncio
import collections
import functools

import numpy as np

from experiments.run_text import MosaicBench, append_result
from experiments.runner import image_b64
from mosaic import config
from mosaic.baselines.mips import mips_retrieve
from mosaic.baselines.udf import udf_aggregate_count, udf_retrieve
from mosaic.conditions_media import MEDIA_CONDITIONS
from mosaic.kernels.aggregation import aggregate_count
from mosaic.kernels.retrieval import f1_score_retrieval, retrieve
from mosaic.llm.batched import make_batched_oracle
from mosaic.llm.client import OpenAIClient, parse_bool
from mosaic.llm.modalities import audio_part, video_content
from mosaic.metrics import relative_error
from mosaic.stats import stratified_bootstrap_ci

VISION_MODEL, VISION_EFFORT = config.NANO_MODEL, "low"
AUDIO_MODEL, AUDIO_EFFORT = "gpt-audio-mini", None


def content_parts(modality, path):
    if modality == "image":
        return [
            {"type": "text", "text": "Image:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64(path)}"}},
        ]
    if modality == "audio":
        return [{"type": "text", "text": "Audio:"}, audio_part(path)]
    # 25 Kinetics clips (0.13%) are missing from the mirror. The oracle then sees a
    # placeholder and answers False, so the trial does not stop.
    import os

    if not path or not os.path.exists(path):
        return [{"type": "text", "text": "(video unavailable)"}]
    try:
        return video_content(path)
    except Exception:
        return [{"type": "text", "text": "(video unavailable)"}]


def model_for(modality):
    return (AUDIO_MODEL, AUDIO_EFFORT) if modality == "audio" else (VISION_MODEL, VISION_EFFORT)


class MediaBench(MosaicBench):
    """Bench with the gold masks and the oracles of the media conditions."""

    def gt_mask_media(self, key):
        """Return the boolean gold mask of a media condition over the rows of the dataset."""
        gt = MEDIA_CONDITIONS[key]["gt"]
        return np.array([gt(l) for l in self.labels], dtype=bool)

    def make_oracle_media(self, key, client, tag):
        """Return the per-row True/False oracle of a media condition.

        The oracle is an async function from a list of row indices to a list of verdicts:
        1, 0, or None when the reply cannot be parsed.
        """
        c = MEDIA_CONDITIONS[key]
        model, effort = model_for(c["modality"])
        system = (
            f"You are shown a {c['unit']}. Only reply <True> if {c['where']}, or <False> otherwise."
        )

        async def one(i):
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": content_parts(c["modality"], self.contents[i])},
            ]
            return parse_bool(
                await client.chat(msgs, tag=tag, model=model, reasoning_effort=effort)
            )

        async def oracle_batch(indices):
            return list(await asyncio.gather(*[one(i) for i in indices]))

        return oracle_batch

    def make_oracle_media_batched(self, key, client, tag, batch_size=16):
        """Return the batched oracle of a media condition, with `batch_size` rows per prompt."""
        c = MEDIA_CONDITIONS[key]
        model, effort = model_for(c["modality"])
        return make_batched_oracle(
            client,
            c["where"],
            lambda i: content_parts(c["modality"], self.contents[i]),
            tag,
            batch_size=batch_size,
            model=model,
            reasoning_effort=effort,
        )


BENCHES = {}


def bench_for(c):
    if c["dataset"] not in BENCHES:
        BENCHES[c["dataset"]] = MediaBench(c["dataset"])
    return BENCHES[c["dataset"]]


@functools.lru_cache(maxsize=8)
def text_query_vec(modality: str, text: str):
    import torch

    if modality == "audio":
        import laion_clap

        m = laion_clap.CLAP_Module(enable_fusion=False)
        m.load_ckpt()
        with torch.no_grad():
            return np.asarray(m.get_text_embedding([text, text])[0], dtype=np.float32)
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-L-14-quickgelu")
    with torch.no_grad():
        return model.encode_text(tok([text])).float().numpy().ravel()


async def run(keys, client, methods, trials_map, budget_agg, budget_retr):
    """Run the aggregation and retrieval trials of the media conditions.

    Args:
        keys: Keys of the conditions to run.
        client: Oracle client.
        methods: Methods to run: uqe, uqe_b<batch>, udf or mips.
        trials_map: Function from the registry entry of a condition to its number of trials.
        budget_agg: Oracle budget of an aggregation query.
        budget_retr: Oracle budget of a retrieval query.
    """
    for key in keys:
        c = MEDIA_CONDITIONS[key]
        bench = bench_for(c)
        gt = bench.gt_mask_media(key)
        truth = int(gt.sum())
        trials = trials_map(c)
        for task in c["task"]:
            budget = budget_agg if task == "agg" else budget_retr
            for trial in range(trials):
                for method in methods:
                    if method == "mips" and (task == "agg" or trial > 0):
                        continue  # MIPS only retrieves and is deterministic: one trial
                    if method == "lc":
                        continue  # no lc baseline for media aggregation and retrieval
                    tag = f"ext/{task}/{key}/{method}"
                    spent0 = client.ledger.spent()
                    oracle = None
                    if method == "uqe":
                        oracle = bench.make_oracle_media(key, client, tag)
                    elif method.startswith("uqe_b"):
                        oracle = bench.make_oracle_media_batched(
                            key, client, tag, int(method.split("_b")[1])
                        )
                    if task == "agg":
                        ci = None
                        if oracle:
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
                                sidx[valid],
                                fv[valid],
                                bench.clusters,
                                bench.n,
                                n_boot=500,
                                seed=trial,
                            )
                        elif method == "udf":
                            o2 = bench.make_oracle_media(key, client, tag)
                            est, _ = await udf_aggregate_count(bench.n, o2, budget, seed=trial)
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
                            rec["ci95"] = ci[0.95]
                            rec["ci95_covers"] = int(ci[0.95][0] <= truth <= ci[0.95][1])
                        append_result("aggregation.jsonl", rec)
                        print(
                            f"{key} {method} t{trial}: est={est:.0f} true={truth} "
                            f"err={rec['rel_err']:.2%} ${rec['cost_usd']:.3f}",
                            flush=True,
                        )
                    else:
                        if oracle:
                            positives, _, _ = await retrieve(
                                bench.embeddings, oracle, budget=budget, seed=trial
                            )
                        elif method == "udf":
                            o2 = bench.make_oracle_media(key, client, tag)
                            positives, _ = await udf_retrieve(bench.n, o2, budget, seed=trial)
                        elif method == "mips":
                            qv = text_query_vec(c["modality"], c["where"])
                            positives = mips_retrieve(bench.embeddings, qv, budget)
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
                        append_result("retrieval.jsonl", rec)
                        print(
                            f"{key} {method} t{trial}: f1={rec['f1']:.3f} ${rec['cost_usd']:.3f}",
                            flush=True,
                        )


async def run_groupby(client, modalities, trials):
    from mosaic.conditions_media import MEDIA_GROUPBY
    from mosaic.kernels.aggregation import stratified_sample
    from mosaic.kernels.groupby import parse_category_indices, parse_taxonomy
    from mosaic.metrics import emd_groups

    for gkey, g in MEDIA_GROUPBY.items():
        if g["modality"] not in modalities:
            continue
        bench = bench_for({"dataset": g["dataset"]})
        gt = list(collections.Counter(g["gt_group"](l) for l in bench.labels).most_common())
        model, effort = model_for(g["modality"])
        for trial in range(trials):
            for method in ("uqe", "lc"):
                tag = f"ext/groupby/{gkey}/{method}"
                spent0 = client.ledger.spent()
                rng = np.random.default_rng(trial)
                if method == "uqe":
                    sample = stratified_sample(bench.clusters, config.B_AGG, rng)
                    sc = bench.clusters[sample]
                    size = dict(zip(*np.unique(bench.clusters, return_counts=True)))
                    ins = dict(zip(*np.unique(sc, return_counts=True)))
                    weights = np.array([size[x] / ins[x] for x in sc])
                else:
                    sample = rng.choice(bench.n, size=config.B_AGG, replace=False)
                    weights = np.ones(len(sample))
                # Build the taxonomy from B_TAXONOMY media items in one multimodal prompt.
                tax_parts = [
                    {
                        "type": "text",
                        "text": f'Summarize "{g["attribute"]}" across these items into '
                        "groups. Output one line per group as <name>,<count>. "
                        "Use short real names, not 'group N'.",
                    }
                ]
                for j, i in enumerate(sample[: config.B_TAXONOMY]):
                    tax_parts.append({"type": "text", "text": f"[item {j}]"})
                    tax_parts.extend(content_parts(g["modality"], bench.contents[int(i)]))
                reply = await client.chat(
                    [{"role": "user", "content": tax_parts}],
                    tag=tag,
                    model=model,
                    reasoning_effort=effort,
                    max_completion_tokens=16000,
                )
                taxonomy = parse_taxonomy(reply)
                if not taxonomy:
                    print(f"{gkey} {method} t{trial}: empty taxonomy, skip", flush=True)
                    continue
                cat_list = "\n".join(f"[{j}]: {x}" for j, x in enumerate(taxonomy))
                cls_sys = (
                    f"Classify {g['attribute']} into one or more of:\n{cat_list}\n"
                    "Reply only the index/indices, e.g. [0, 3]"
                )

                async def classify(i):
                    parts = content_parts(g["modality"], bench.contents[int(i)])
                    r = await client.chat(
                        [
                            {"role": "system", "content": cls_sys},
                            {"role": "user", "content": parts},
                        ],
                        tag=tag,
                        model=model,
                        reasoning_effort=effort,
                    )
                    return parse_category_indices(r, len(taxonomy))

                assignments = await asyncio.gather(*[classify(i) for i in sample])
                masses = np.zeros(len(taxonomy))
                for w, cats in zip(weights, assignments):
                    for x in cats:
                        masses[x] += w
                pred = [
                    (taxonomy[k], float(masses[k])) for k in np.argsort(-masses) if masses[k] > 0
                ][:10]
                # The EMD compares the predicted groups with the 15 largest gold groups
                # through text embeddings of their names.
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


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=list(MEDIA_CONDITIONS))
    ap.add_argument("--modality", nargs="*", default=["image", "audio", "video"])
    ap.add_argument("--methods", nargs="*", default=["uqe", "uqe_b16", "udf", "mips"])
    ap.add_argument("--task", choices=["aggretr", "groupby", "all"], default="aggretr")
    ap.add_argument("--budget-agg", type=int, default=config.B_AGG)
    ap.add_argument("--budget-retr", type=int, default=config.B_RETRIEVAL)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    keys = [k for k in args.conditions if MEDIA_CONDITIONS[k]["modality"] in args.modality]
    if args.quick:
        keys = ["coco/person", "speech/stop"]
        args.budget_agg = args.budget_retr = 16
    client = OpenAIClient(provider="openai")
    trials_map = (lambda c: 1) if args.quick else (lambda c: config.N_TRIALS_EXPENSIVE)
    if args.task in ("aggretr", "all"):
        await run(keys, client, args.methods, trials_map, args.budget_agg, args.budget_retr)
    if args.task in ("groupby", "all"):
        await run_groupby(client, args.modality, config.N_TRIALS_EXPENSIVE)
    await client.close()
    print(f"total spend: ${client.ledger.spent():.2f}")


if __name__ == "__main__":
    asyncio.run(main())
