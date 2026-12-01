"""Oracle sweep: one fixed pool per condition, labeled by every oracle.

For each condition of the main suite the script builds one gold-stratified evaluation
pool, stored in results/oracle_sweep/<cond>.pool.json so that every oracle labels the same
rows, and labels it with each model. It writes (row_id, gold, {model: verdict}) per row to
results/oracle_sweep/<cond>.jsonl, where <cond> is the condition key with "/" replaced by
"_". The gap of each oracle and all analyses with a gold anchor are computed from these
files without further oracle calls.

Without --conditions, --models and --pool, each modality uses its conditions in CORE, its
models in FAMILIES and its pool size in POOL. A re-run keeps the verdicts already in the
output file and requests only the missing (row, model) pairs. The script calls the OpenAI
API (OPENAI_API_KEY) and, for the Claude models, the Anthropic API (ANTHROPIC_API_KEY),
and needs the datasets.

Usage:
    python -m experiments.run_oracle_sweep --modality text [--models ...] [--pool 600]
    python -m experiments.run_oracle_sweep --modality image audio video
"""

import argparse
import asyncio
import json

import numpy as np

from experiments.run_text import MosaicBench
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.conditions_media import MEDIA_CONDITIONS
from mosaic.llm.ledger import CostLedger
from mosaic.llm.multi import MultiOracle

OUT = config.RESULTS_DIR / "oracle_sweep"

# Core conditions per modality: a spread of prevalence that includes rare events.
CORE = {
    "text": [
        "civil_comments/toxic",
        "civil_comments/threat",
        "amazon/dissatisfied",
        "goemotions/gratitude",
        "goemotions/grief",
        "clinc/travel",
        "massive/calendar_set",
    ],
    "image": ["coco/person", "coco/hair_drier", "places/outdoor", "inat/bird"],
    "audio": ["speech/number", "urban/siren", "cremad/angry"],
    "video": ["msrvtt/music", "k400/dancing"],
}
FAMILIES = {
    "text": [
        "gpt-5.4-nano",
        "gpt-5.4-mini",
        "gpt-5.5",
        "claude-haiku-4-5",
        "claude-sonnet-4-6",
        "claude-opus-4-8",
    ],
    "image": ["gpt-5.4-mini", "gpt-5.5", "claude-haiku-4-5", "claude-opus-4-8"],
    "audio": ["gpt-audio-mini"],  # only OpenAI for audio (no Claude audio)
    "video": ["gpt-5.5"],
}
POOL = {"text": 600, "image": 400, "audio": 300, "video": 200}


def build_pool(cond_key, modality, m, seed=0):
    """Return the bench, the gold mask and the fixed gold-stratified pool of a condition.

    The pool holds up to m row indices. It is drawn once and stored in
    results/oracle_sweep/<cond>.pool.json, so that all models label the same rows.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    pool_path = OUT / f"{cond_key.replace('/', '_')}.pool.json"
    if modality == "text":
        bench = MosaicBench(TEXT_CONDITIONS[cond_key]["dataset"])
        gt = bench.gt_mask_text(cond_key)
    else:
        from experiments.run_media import MediaBench

        bench = MediaBench(MEDIA_CONDITIONS[cond_key]["dataset"])
        gt = bench.gt_mask_media(cond_key)
    if pool_path.exists():
        idx = np.array(json.load(open(pool_path)))
    else:
        rng = np.random.default_rng(seed)
        pos, neg = np.where(gt)[0], np.where(~gt)[0]
        # Roughly balanced: up to half of the pool is positives, so that rare conditions
        # have signal, and the remainder is negatives. The pool is thus a stratified
        # evaluation set.
        n_pos = min(len(pos), m // 2)
        n_neg = min(len(neg), m - n_pos)
        idx = np.concatenate(
            [rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
        )
        rng.shuffle(idx)
        json.dump(idx.tolist(), open(pool_path, "w"))
    return bench, gt, idx


def user_parts(cond_key, modality, bench, i):
    """Return the system prompt and the user content parts that present row i to an oracle."""
    if modality == "text":
        c = TEXT_CONDITIONS[cond_key]
        return (
            f"Read the following {c['unit']}, and only reply <True> if "
            f"{c['where']}, or <False> otherwise."
        ), [{"type": "text", "text": bench.contents[i]}]
    from experiments.run_media import content_parts

    c = MEDIA_CONDITIONS[cond_key]
    system = (
        f"You are shown a {c['unit']}. Only reply <True> if {c['where']}, or <False> otherwise."
    )
    return system, content_parts(modality, bench.contents[i])


async def sweep_condition(cond_key, modality, models, m, client):
    bench, gt, idx = build_pool(cond_key, modality, m)
    out_path = OUT / f"{cond_key.replace('/', '_')}.jsonl"
    # Resume: collect the (row, model) pairs that the output file already holds.
    done = {}
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            done.setdefault(r["row_id"], {}).update(r.get("labels", {}))
    rows = []
    for i in idx.tolist():
        sysmsg, parts = user_parts(cond_key, modality, bench, i)
        have = done.get(i, {})
        todo = [mdl for mdl in models if mdl not in have]
        if todo:
            results = await asyncio.gather(
                *[client.judge(mdl, sysmsg, parts, tag=f"sweep/{cond_key}/{mdl}") for mdl in todo]
            )
            have = {**have, **{mdl: r for mdl, r in zip(todo, results)}}
        rows.append({"row_id": int(i), "gold": int(gt[i]), "labels": have})
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # Print the positive rate, the signed gap and the accuracy of each model.
    gold = np.array([r["gold"] for r in rows])
    print(f"\n=== {cond_key} (n={len(rows)}, gold pos-rate={gold.mean():.2%}) ===", flush=True)
    for mdl in models:
        lab = np.array([r["labels"].get(mdl) for r in rows], dtype=object)
        valid = np.array([x is not None for x in lab])
        if valid.sum() == 0:
            continue
        lv = lab[valid].astype(int)
        gv = gold[valid]
        bias = lv.mean() - gv.mean()
        acc = (lv == gv).mean()
        print(f"  {mdl:20s} pos-rate={lv.mean():.2%} bias={bias:+.2%} acc={acc:.2%}", flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", nargs="*", default=["text"])
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--pool", type=int, default=None)
    args = ap.parse_args()
    client = MultiOracle(ledger=CostLedger(), concurrency=8)
    for mod in args.modality:
        conds = args.conditions or CORE[mod]
        models = args.models or FAMILIES[mod]
        m = args.pool or POOL[mod]
        for cond in conds:
            await sweep_condition(cond, mod, models, m, client)
    await client.close()
    print(f"\ndone; total spend ${client.ledger.spent():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
