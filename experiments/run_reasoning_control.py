"""Oracles with reasoning switched on, and a repeat of the June 2026 verdicts.

Every oracle of the main suite runs with reasoning switched off. To see whether the
oracle-label gap depends on that, the script takes a fixed 300-row balanced subsample of
the two Civil Comments pools of the main suite (the conditions that carry human rater
fractions) and labels every row again with three oracles in two settings:

    reasoning : provider reasoning on (OpenAI reasoning_effort=high; Anthropic adaptive
                thinking at effort max, because at its default effort Opus 4.8 engages
                thinking on almost none of these one-line prompts)
    requery   : the June 2026 protocol (reasoning off), re-issued in a separate cache
                namespace, which measures verdict stability over time and separates model
                drift from the effect of reasoning.

The June verdicts are read from results/oracle_sweep/<cond>.jsonl. Both settings use
namespaced cache keys, so the June cache entries are never read or overwritten here.

A full run makes about $25 of calls to the OpenAI and Anthropic APIs (OPENAI_API_KEY,
ANTHROPIC_API_KEY) and stops when its spend exceeds --max-spend. It also needs the
datasets. --models restricts the oracles; --quick labels two rows per condition, prints
the replies and writes no file.

Outputs:
    results/reasoning_control.jsonl         per row, every setting
    results/reasoning_control_summary.json  per condition, model and setting

Usage:
    python -m experiments.run_reasoning_control [--quick] [--max-spend 40]
"""

import argparse
import asyncio
import json
import re

import numpy as np

from experiments.run_oracle_sweep import OUT as SWEEP
from experiments.run_oracle_sweep import build_pool, user_parts
from mosaic import config
from mosaic.llm.ledger import CostLedger
from mosaic.llm.multi import MultiOracle
from mosaic.ppi import ppi_pp

CONDS = ["civil_comments/toxic", "civil_comments/threat"]
MODELS = ["gpt-5.4-nano", "gpt-5.5", "claude-opus-4-8"]
EFFORT = {"openai": "high", "anthropic": "max"}  # settings at which reasoning engages
ARMS = {
    "reasoning": {"reasoning": "default", "cache_ns": "reasoning-2026-11"},
    "requery": {"reasoning": None, "cache_ns": "requery-2026-11"},
}
N_PER_CLASS = 150
SEED = 20261103
ANCHOR, REPS = 100, 400
OUT_ROWS = config.RESULTS_DIR / "reasoning_control.jsonl"
OUT_SUM = config.RESULTS_DIR / "reasoning_control_summary.json"


def parse_last(text):
    """Return the last True/False verdict in a reply, or None if it has none.

    A reasoning reply may revise itself, for example
    '<False> ... let me reconsider ... <True>'.
    """
    hits = re.findall(r"\b(true|false)\b", (text or "").lower())
    return None if not hits else int(hits[-1] == "true")


def subsample(cond):
    rows = [json.loads(l) for l in open(SWEEP / f"{cond.replace('/', '_')}.jsonl")]
    rng = np.random.default_rng(SEED)
    pos = [r for r in rows if r["gold"] == 1]
    neg = [r for r in rows if r["gold"] == 0]
    pick = [pos[i] for i in rng.choice(len(pos), N_PER_CLASS, replace=False)] + [
        neg[i] for i in rng.choice(len(neg), N_PER_CLASS, replace=False)
    ]
    return sorted(pick, key=lambda r: r["row_id"])


def as01(v):
    return np.array([0 if x is None else int(x) for x in v])


def summarize(records):
    """Summarize each (condition, model) over the June, requery and reasoning verdicts."""
    rng = np.random.default_rng(SEED)
    out = []
    for cond in CONDS:
        recs = [r for r in records if r["condition"] == cond]
        gold = np.array([r["gold"] for r in recs])
        for model in MODELS:
            june = [r["june"].get(model) for r in recs]
            arms = {"june": june}
            for arm in ARMS:
                arms[arm] = [r["arms"].get(arm, {}).get(model) for r in recs]
            # Skip a model that has no verdict in the reasoning setting.
            if any(v is None for v in arms["reasoning"]) and all(
                v is None for v in arms["reasoning"]
            ):
                continue
            row = {
                "condition": cond,
                "model": model,
                "n": len(recs),
                "gold_rate": float(gold.mean()),
            }
            for name, v in arms.items():
                f = as01(v)
                row[name] = {
                    "unparseable": float(np.mean([x is None for x in v])),
                    "pos_rate": float(f.mean()),
                    "signed_bias": float(f.mean() - gold.mean()),
                    "accuracy": float((f == gold).mean()),
                }
            # Paired bootstrap interval of the change of the gap (reasoning - June) over rows.
            fr, fj = as01(arms["reasoning"]), as01(arms["june"])
            idx = rng.integers(0, len(gold), (2000, len(gold)))
            d = fr[idx].mean(1) - fj[idx].mean(1)
            row["bias_change_reasoning_minus_june"] = {
                "point": float(fr.mean() - fj.mean()),
                "lo": float(np.quantile(d, 0.025)),
                "hi": float(np.quantile(d, 0.975)),
            }
            # Verdict stability: June against the re-query, both with reasoning off.
            both = [
                (a, b)
                for a, b in zip(arms["june"], arms["requery"])
                if a is not None and b is not None
            ]
            row["june_requery_agreement"] = float(np.mean([a == b for a, b in both]))
            # PPI++ coverage at n = 100 with the reasoning-on verdicts of all rows as the
            # oracle labels, which shows whether the anchor still corrects them.
            N, truth, hits = len(gold), int(gold.sum()), 0
            for r in range(REPS):
                a_idx = np.random.default_rng(1000 + r).choice(N, ANCHOR, replace=False)
                res = ppi_pp(fr, fr[a_idx], gold[a_idx], N)
                hits += int(res["lo"] <= truth <= res["hi"])
            row["ppi_coverage_reasoning_n100"] = hits / REPS
            out.append(row)
    return out


async def run(args):
    ledger = CostLedger()
    client = MultiOracle(ledger=ledger, concurrency=8)
    spent0 = ledger.spent()
    records = []
    try:
        for cond in CONDS:
            bench, gt, _ = build_pool(cond, "text", 600)
            rows = subsample(cond)
            if args.quick:
                rows = rows[:1] + rows[-1:]
            recs = [
                {
                    "condition": cond,
                    "row_id": r["row_id"],
                    "gold": r["gold"],
                    "june": r["labels"],
                    "arms": {},
                }
                for r in rows
            ]
            for model in args.models:
                for arm, kw in ARMS.items():
                    calls = []
                    kw = dict(kw)
                    if kw["reasoning"] == "default":
                        kw["reasoning"] = EFFORT[
                            "anthropic" if model.startswith("claude") else "openai"
                        ]
                    for rec in recs:
                        sysmsg, parts = user_parts(cond, "text", bench, rec["row_id"])
                        calls.append(
                            client.judge_raw(
                                model, sysmsg, parts, tag=f"control/{arm}/{cond}/{model}", **kw
                            )
                        )
                    try:
                        texts = await asyncio.gather(*calls)
                    except RuntimeError as e:  # e.g. a retired model id
                        print(f"!! {cond} {model} {arm}: {str(e)[:200]}", flush=True)
                        continue
                    for rec, txt in zip(recs, texts):
                        rec["arms"].setdefault(arm, {})[model] = parse_last(txt)
                        rec.setdefault("raw", {}).setdefault(arm, {})[model] = txt
                        if args.quick:
                            print(
                                f"   {model:16s} {arm:9s} gold={rec['gold']} -> {txt!r}"[:160],
                                flush=True,
                            )
                    delta = ledger.spent() - spent0
                    v = [rec["arms"][arm][model] for rec in recs]
                    print(
                        f"{cond:24s} {model:16s} {arm:9s} n={len(v)} "
                        f"pos={np.mean(as01(v)):.3f} none={sum(x is None for x in v)} "
                        f"spend=${delta:.2f}",
                        flush=True,
                    )
                    if delta > args.max_spend:
                        raise SystemExit(f"spend guard: ${delta:.2f} > ${args.max_spend}")
            records.extend(recs)
    finally:
        await client.close()
    if not args.quick:
        with open(OUT_ROWS, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        summary = summarize(records)
        json.dump(
            {"spend_usd": ledger.spent() - spent0, "cells": summary}, open(OUT_SUM, "w"), indent=1
        )
        for s in summary:
            print(
                f"{s['condition']:24s} {s['model']:16s} bias june={s['june']['signed_bias']:+.3f} "
                f"requery={s['requery']['signed_bias']:+.3f} reasoning={s['reasoning']['signed_bias']:+.3f} "
                f"agree={s['june_requery_agreement']:.3f} ppi@100={s['ppi_coverage_reasoning_n100']:.3f}",
                flush=True,
            )
    print(f"done; spent ${ledger.spent() - spent0:.2f} in this run", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 rows per condition, prints replies")
    ap.add_argument("--max-spend", type=float, default=40.0)
    ap.add_argument("--models", nargs="*", default=MODELS)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
