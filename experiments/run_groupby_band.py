"""Joint confidence band for group-by counts.

A group-by query needs the oracle to assign each row to one of G classes. The taxonomy is
fixed to the gold class names, which separates estimation from taxonomy induction, and for
every pool row the script collects the gold group and the group each oracle assigns. For the
vector of per-group counts it then compares
  - naive:      per-group oracle counts with binomial intervals, no anchor;
  - ppi_marg:   per-group PPI intervals at 95% each;
  - joint_band: the PPI band with family-wise control and mass conservation
on simultaneous coverage: whether the true vector lies inside all intervals at once.

The script reads the processed datasets (data/processed/ext/<dataset>.parquet and, for audio
and images, the media files they point to), calls the oracles and logs their cost.
Assignments already stored in results/groupby_band/<condition>.jsonl are reused, so only
missing (row, model) pairs are requested.

Outputs:
  results/groupby_band/<condition>.pool.json  row ids of the pool, drawn once
  results/groupby_band/<condition>.jsonl      per pool row: gold group and {model: group}
  results/groupby_band_results.jsonl          per (condition, model): simultaneous coverage
                                              of each method and mean widths of the band

Usage:
    python -m experiments.run_groupby_band [--models ...] [--conditions ...]
"""

import argparse
import asyncio
import json
import re

import numpy as np

from experiments.run_text import MosaicBench
from mosaic import config
from mosaic.llm.ledger import CostLedger
from mosaic.llm.multi import MultiOracle
from mosaic.ppi import groupby_joint_band, ppi_pp
from mosaic.stats import wilson_ci

OUT = config.RESULTS_DIR / "groupby_band"

# Each condition maps to (modality, dataset, unit, function from label JSON to gold class name).
CONFIGS = {
    "clinc/domain": ("text", "ext/clinc150", "user request to an assistant", lambda l: l["domain"]),
    "massive/scenario": (
        "text",
        "ext/massive",
        "voice-assistant utterance",
        lambda l: l["scenario"],
    ),
    "cremad/emotion": (
        "audio",
        "ext/cremad",
        "short emotional speech clip",
        lambda l: l["emotion"],
    ),
    "coco/super": ("image", "ext/coco", "photograph", lambda l: _coco_super(l)),
}
POOL = {"text": 500, "audio": 300, "image": 350}
MODELS = ["gpt-5.4-nano", "gpt-5.5", "claude-haiku-4-5"]


def _coco_super(l):
    from mosaic.conditions_media import _coco_top_super

    return _coco_top_super(l)


def get_bench(modality, dataset):
    if modality == "text":
        return MosaicBench(dataset)
    from experiments.run_media import MediaBench

    return MediaBench(dataset)


def content_for(modality, bench, i):
    if modality == "text":
        return [{"type": "text", "text": bench.contents[i]}]
    from experiments.run_media import content_parts

    return content_parts(modality, bench.contents[i])


async def collect(cond, client, models):
    modality, dataset, unit, goldfn = CONFIGS[cond]
    bench = get_bench(modality, dataset)
    labels = [json.loads(l) if isinstance(l, str) else l for l in bench.labels]
    gold_names = [goldfn(l) for l in labels]
    taxonomy = sorted(set(gold_names))
    g2i = {g: k for k, g in enumerate(taxonomy)}
    OUT.mkdir(parents=True, exist_ok=True)
    pool_path = OUT / f"{cond.replace('/', '_')}.pool.json"
    if pool_path.exists():
        idx = np.array(json.load(open(pool_path)))
    else:
        rng = np.random.default_rng(0)
        m = POOL[modality]
        gi = np.array([g2i[g] for g in gold_names])
        # Stratify by gold group, with about the same number of rows per group.
        per = max(1, m // len(taxonomy))
        chosen = []
        for k in range(len(taxonomy)):
            members = np.where(gi == k)[0]
            if len(members):
                chosen.append(rng.choice(members, min(per, len(members)), replace=False))
        idx = np.concatenate(chosen)
        rng.shuffle(idx)
        json.dump(idx.tolist(), open(pool_path, "w"))
    cat_list = "\n".join(f"[{k}] {g}" for k, g in enumerate(taxonomy))
    system = (
        f"You are shown a {unit}. Classify it into exactly one of these "
        f"categories by index:\n{cat_list}\nReply with only the single integer index."
    )

    out_path = OUT / f"{cond.replace('/', '_')}.jsonl"
    done = {}
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            done[r["row_id"]] = r["assign"]

    async def assign_one(i, model):
        parts = content_for(modality, bench, int(i))
        txt = await client.judge_raw(model, system, parts, tag=f"gbband/{cond}/{model}")
        m = re.search(r"\d+", txt or "")
        v = int(m.group()) if m else None
        return v if (v is not None and 0 <= v < len(taxonomy)) else None

    rows = []
    for i in idx.tolist():
        have = done.get(i, {})
        todo = [m for m in models if m not in have]
        if todo:
            res = await asyncio.gather(*[assign_one(i, m) for m in todo])
            have = {**have, **{m: r for m, r in zip(todo, res)}}
        rows.append({"row_id": int(i), "gold": g2i[gold_names[i]], "assign": have})
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return taxonomy, rows


def evaluate(taxonomy, rows, model, reps=400, anchor=150, seed0=0):
    G = len(taxonomy)
    gold = np.array([r["gold"] for r in rows])
    assign = np.array([r["assign"].get(model) for r in rows], dtype=object)
    valid = np.array([x is not None for x in assign])
    gold, assign = gold[valid], assign[valid].astype(int)
    N = len(gold)
    true_counts = np.bincount(gold, minlength=G)
    bonf_hits = max_hits = marg_hits = naive_hits = 0
    bonf_w = max_w = 0.0
    for r in range(reps):
        rr = np.random.default_rng(seed0 + r)
        a = rr.choice(N, min(anchor, N), replace=False)
        # The joint band under both critical-value rules, with mass conservation.
        bonf = groupby_joint_band(
            assign, assign[a], gold[a], G, N, method="bonferroni", mass_conserve=True
        )
        mx = groupby_joint_band(
            assign, assign[a], gold[a], G, N, method="maxstat", mass_conserve=True, seed=seed0 + r
        )
        bonf_hits += int(np.all((bonf["lo"] <= true_counts) & (true_counts <= bonf["hi"])))
        max_hits += int(np.all((mx["lo"] <= true_counts) & (true_counts <= mx["hi"])))
        bonf_w += float(bonf["width"].mean())
        max_w += float(mx["width"].mean())
        # Marginal: the efficient per-group PPI++ (census variance with finite-population
        # correction) at 95% each, with no multiplicity correction. Its joint coverage erodes as
        # G grows, which is the multiplicity problem the band fixes.
        marg_ok = True
        for g in range(G):
            res = ppi_pp(
                (assign == g).astype(float),
                (assign[a] == g).astype(float),
                (gold[a] == g).astype(float),
                N,
            )
            marg_ok = marg_ok and (res["lo"] <= true_counts[g] <= res["hi"])
        marg_hits += int(marg_ok)
        # Naive: per-group oracle counts with a normal interval and no correction.
        naive_ok = True
        for g in range(G):
            p = (assign == g).mean()
            se = np.sqrt(p * (1 - p) / N)
            lo, hi = (p - 1.96 * se) * N, (p + 1.96 * se) * N
            naive_ok = naive_ok and (lo <= true_counts[g] <= hi)
        naive_hits += int(naive_ok)
    return {
        "G": G,
        "N": N,
        "naive": naive_hits / reps,
        "marginal": marg_hits / reps,
        "joint_bonf": bonf_hits / reps,
        "joint_max": max_hits / reps,
        "width_bonf": bonf_w / reps,
        "width_max": max_w / reps,
        "width_ratio": (max_w / bonf_w) if bonf_w else 1.0,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--conditions", nargs="*", default=list(CONFIGS))
    args = ap.parse_args()
    client = MultiOracle(ledger=CostLedger(), concurrency=8)
    res_path = config.RESULTS_DIR / "groupby_band_results.jsonl"
    if res_path.exists():
        res_path.unlink()
    for cond in args.conditions:
        mod = CONFIGS[cond][0]
        # Audio uses the only audio-capable oracle; text and image use the models of --models.
        models = ["gpt-audio-mini"] if mod == "audio" else args.models
        taxonomy, rows = await collect(cond, client, models)
        print(
            f"\n=== {cond} (G={len(taxonomy)}, n={len(rows)}) simultaneous coverage ===", flush=True
        )
        for m in models:
            ev = evaluate(taxonomy, rows, m)
            ev.update({"condition": cond, "model": m})
            with open(res_path, "a") as f:
                f.write(json.dumps(ev) + "\n")
            jl, jh = wilson_ci(int(ev["joint_max"] * 400), 400)
            print(
                f"  {m:18s} naive={ev['naive']:.0%} marg-PPI={ev['marginal']:.0%} "
                f"Bonf={ev['joint_bonf']:.0%}(w={ev['width_bonf']:.1f}) "
                f"MAXSTAT={ev['joint_max']:.0%}[{jl:.0%},{jh:.0%}](w={ev['width_max']:.1f}) "
                f"width {ev['width_ratio']:.0%} of Bonf",
                flush=True,
            )
    await client.close()
    print(f"\ndone; total spend ${client.ledger.spent():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
