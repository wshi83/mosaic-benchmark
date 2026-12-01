"""Larger pools at native prevalence.

The main suite uses gold-stratified pools of 200-600 rows. This script draws a uniform
random pool of N rows at the dataset's native prevalence, labels all of it with the
oracle, and runs the same analysis: coverage of the true count by the naive, classical,
PPI++ and WSR intervals, and the signed gap.

Writes the gold label and the verdict of every row to results/largepool/<cond>.jsonl and
one summary record per condition to results/largepool.jsonl. Without --media the script
labels three text conditions (--n rows each) with gpt-5.4-nano and starts a fresh summary
file; with --media it labels one image pool of 2,000 rows with gpt-5.4-nano and one audio
pool of 4,000 rows with gpt-audio-mini (CONDS_MEDIA; --n does not apply) and appends their
records to that file. --quick labels 20 rows per pool and writes to files with the suffix
_quick. The script calls the OpenAI API (OPENAI_API_KEY) through the response cache and
needs the datasets.

Usage:
    python -m experiments.run_largepool [--n 4000] [--media] [--quick]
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
from mosaic.ppi import classical, naive_oracle, ppi_pp, wsr_count_ci

OUT = config.RESULTS_DIR / "largepool"
MODEL = "gpt-5.4-nano"
CONDS = ["civil_comments/toxic", "amazon/dissatisfied", "goemotions/gratitude"]
# (condition, pool size): one image and one audio pool at native prevalence, so that the
# larger pools are not text only.
CONDS_MEDIA = [("inat/bird", 2000), ("speech/number", 4000)]


async def label_pool_media(cond, n_large, client, quick=False):
    from experiments.run_media import MediaBench, content_parts, model_for

    c = MEDIA_CONDITIONS[cond]
    bench = MediaBench(c["dataset"])
    gt = bench.gt_mask_media(cond)
    rng = np.random.default_rng(0)
    N = len(gt)
    idx = rng.choice(N, min(n_large, N), replace=False)
    if quick:
        idx = idx[:20]
    model, _ = model_for(c["modality"])
    system = (
        f"You are shown a {c['unit']}. Only reply <True> if {c['where']}, or <False> otherwise."
    )

    async def one(i):
        return await client.judge(
            model,
            system,
            content_parts(c["modality"], bench.contents[int(i)]),
            tag=f"largepool/{cond}",
        )

    labels = await asyncio.gather(*[one(i) for i in idx])
    return [
        {"row_id": int(i), "gold": int(gt[i]), "oracle": (None if l is None else int(l))}
        for i, l in zip(idx.tolist(), labels)
    ]


async def label_pool(cond, n_large, client, quick=False):
    c = TEXT_CONDITIONS[cond]
    bench = MosaicBench(c["dataset"])
    gt = bench.gt_mask_text(cond)
    rng = np.random.default_rng(0)
    N = len(gt)
    idx = rng.choice(N, min(n_large, N), replace=False)  # uniform draw: native prevalence
    if quick:
        idx = idx[:20]
    sysmsg = (
        f"Read the following {c['unit']}, and only reply <True> if "
        f"{c['where']}, or <False> otherwise."
    )

    async def one(i):
        return await client.judge(
            MODEL,
            sysmsg,
            [{"type": "text", "text": bench.contents[int(i)]}],
            tag=f"largepool/{cond}",
        )

    labels = await asyncio.gather(*[one(i) for i in idx])
    rows = [
        {"row_id": int(i), "gold": int(gt[i]), "oracle": (None if l is None else int(l))}
        for i, l in zip(idx.tolist(), labels)
    ]
    return rows


def analyze(rows, reps=300, ns=(50, 100, 200)):
    """Summarize one pool: signed gap, naive coverage, and interval coverage by anchor size.

    A missing verdict counts as negative.

    Args:
        rows: Records with the gold label and the oracle verdict of each row.
        reps: Number of anchor draws per anchor size.
        ns: Anchor sizes; a size at or above the pool size is skipped.

    Returns:
        A dict with the pool size, the prevalence, the true count, the signed gap, the
        coverage (0 or 1) and the relative error of the naive interval and, under
        "methods", for each anchor size the coverage of the classical, PPI++ and WSR
        intervals and the mean width of the latter two.
    """
    gold = np.array([r["gold"] for r in rows])
    f = np.array([0 if r["oracle"] is None else r["oracle"] for r in rows])
    N = len(f)
    truth = int(gold.sum())
    prev = truth / N
    bias = float(f.mean() - gold.mean())
    out = {
        "N": N,
        "prevalence": prev,
        "truth": truth,
        "signed_bias": bias,
        "naive_cov": 0,
        "methods": {},
    }
    # The naive interval uses no anchor, so nothing varies and its coverage is 0 or 1.
    nv = naive_oracle(f, N)
    out["naive_cov"] = int(nv["lo"] <= truth <= nv["hi"])
    out["naive_rel_err"] = abs(nv["count"] - truth) / max(truth, 1)
    for n in ns:
        if n >= N:
            continue
        cl = wp = pp = 0
        wpp = ww = 0
        for r in range(reps):
            a = np.random.default_rng(r).choice(N, n, replace=False)
            cl += int((classical(gold[a], N))["lo"] <= truth <= (classical(gold[a], N))["hi"])
            p = ppi_pp(f, f[a], gold[a], N)
            pp += int(p["lo"] <= truth <= p["hi"])
            wpp += p["hi"] - p["lo"]
            w = wsr_count_ci(f, f[a], gold[a], N)
            wp += int(w["lo"] <= truth <= w["hi"])
            ww += w["hi"] - w["lo"]
        out["methods"][n] = {
            "classical_cov": cl / reps,
            "ppipp_cov": pp / reps,
            "ppipp_width": wpp / reps,
            "wsr_cov": wp / reps,
            "wsr_width": ww / reps,
        }
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--media", action="store_true", help="run image+audio pools, append to results")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    client = MultiOracle(ledger=CostLedger(), concurrency=8)
    res_path = config.RESULTS_DIR / ("largepool_quick.jsonl" if args.quick else "largepool.jsonl")
    if res_path.exists() and not args.media:  # --media appends to the text results
        res_path.unlink()
    jobs = (
        [(c, n, True) for c, n in CONDS_MEDIA]
        if args.media
        else [(c, args.n, False) for c in CONDS]
    )
    for cond, npool, is_media in jobs:
        rows = (
            await label_pool_media(cond, npool, client, quick=args.quick)
            if is_media
            else await label_pool(cond, npool, client, quick=args.quick)
        )
        valid = sum(1 for r in rows if r["oracle"] is not None)
        # Save the gold label and the verdict of every row.
        with open(
            OUT / f"{cond.replace('/', '_')}{'_quick' if args.quick else ''}.jsonl", "w"
        ) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        res = analyze(rows)
        res["condition"] = cond
        res["valid"] = valid
        with open(res_path, "a") as f:
            f.write(json.dumps(res) + "\n")
        m = res["methods"].get(100, {})
        print(
            f"{cond}: N={res['N']} prev={res['prevalence']:.1%} bias={res['signed_bias']:+.1%} "
            f"naive_cov={res['naive_cov']} | @100 classical={m.get('classical_cov', 0):.0%} "
            f"PPI++={m.get('ppipp_cov', 0):.0%} WSR={m.get('wsr_cov', 0):.0%} "
            f"(spend ${client.ledger.spent():.2f})",
            flush=True,
        )
    await client.close()
    print(f"\nwrote {res_path}; total spend ${client.ledger.spent():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
