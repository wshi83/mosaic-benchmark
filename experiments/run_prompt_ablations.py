"""Prompt ablations: wording of the predicate and few-shot examples.

On the pools of the oracle sweep, for a fixed subset of conditions (the keys of
PARAPHRASES) and the first 300 rows of each pool:

- paraphrase: K fixed rewordings of the predicate; mean, standard deviation and range of
  the gap across them;
- few-shot: 0, 2 or 4 gold examples in the prompt, with the first wording; gap and
  accuracy for each.

The oracle is gpt-5.4-nano. The reasoning effort is not varied: every call runs with
reasoning off. The script calls the OpenAI API (OPENAI_API_KEY) through the response
cache, needs the datasets, and writes results/prompt_abl.jsonl.

Usage:
    python -m experiments.run_prompt_ablations
"""

import asyncio
import json

import numpy as np

from experiments.run_oracle_sweep import build_pool
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.llm.ledger import CostLedger
from mosaic.llm.multi import MultiOracle

MODEL = "gpt-5.4-nano"

# Fixed paraphrases (K = 5) of the predicate of each condition.
PARAPHRASES = {
    "civil_comments/toxic": [
        "the comment is toxic (rude, disrespectful, or unreasonable)",
        "the comment is rude or disrespectful toward someone",
        "a reasonable reader would find this comment toxic",
        "the comment contains hostile, abusive, or offensive language",
        "the tone of the comment is toxic rather than civil",
    ],
    "amazon/dissatisfied": [
        "the reviewer is dissatisfied with the product",
        "the customer is unhappy with what they bought",
        "the review expresses a negative opinion of the product",
        "the reviewer regrets the purchase or would not recommend it",
        "overall, the reviewer is displeased with the product",
    ],
}
FEWSHOT = {
    "civil_comments/toxic": [
        ("You are an idiot and everyone hates you.", 1),
        ("Thank you, this was a really helpful and thoughtful post.", 0),
        ("Get lost, nobody asked for your garbage opinion.", 1),
        ("I respectfully disagree, but I see your point.", 0),
    ],
    "amazon/dissatisfied": [
        ("Broke after one day, total waste of money.", 1),
        ("Absolutely love it, works perfectly, highly recommend!", 0),
        ("Cheap quality and it stopped working. Returning it.", 1),
        ("Exceeded my expectations, five stars.", 0),
    ],
}
SUBSET = list(PARAPHRASES)
OUTP = config.RESULTS_DIR / "prompt_abl.jsonl"


def system_for(unit, where):
    return f"Read the following {unit}, and only reply <True> if {where}, or <False> otherwise."


async def bias_on_pool(
    client, cond, where, bench, idx, gold, fewshot=None, reasoning="none", tag=""
):
    """Return the signed gap and the accuracy of the oracle on rows of a pool.

    A missing verdict counts as negative.

    Args:
        client: Oracle client.
        cond: Condition key; its registry entry gives the unit named in the prompt.
        where: Wording of the predicate.
        bench: Bench of the condition's dataset.
        idx: Indices of the rows to label.
        gold: Gold mask of the dataset.
        fewshot: (text, label) examples appended to the system prompt, or None.
        reasoning: Not passed to the client; every call runs with reasoning off.
        tag: Cost-log tag of the calls.

    Returns:
        The oracle's positive rate minus the gold rate on these rows, and its accuracy.
    """
    c = TEXT_CONDITIONS[cond]
    sysmsg = system_for(c["unit"], where)
    if fewshot:
        ex = "\n".join(f'Example: "{t}" -> {"<True>" if y else "<False>"}' for t, y in fewshot)
        sysmsg = sysmsg + "\n" + ex

    async def one(i):
        parts = [{"type": "text", "text": bench.contents[i]}]
        return await client.judge(MODEL, sysmsg, parts, tag=tag, use_cache=True)

    labs = await asyncio.gather(*[one(int(i)) for i in idx])
    lv = np.array([x if x is not None else 0 for x in labs])
    g = gold[idx]
    return float(lv.mean() - g.mean()), float((lv == g).mean())


async def main():
    client = MultiOracle(ledger=CostLedger(), concurrency=8)
    if OUTP.exists():
        OUTP.unlink()
    for cond in SUBSET:
        bench, gt, idx = build_pool(cond, "text", 600)
        idx = idx[:300]  # ablation subset of the pool
        gold = gt
        # Paraphrase sweep.
        biases = []
        for k, para in enumerate(PARAPHRASES[cond]):
            b, acc = await bias_on_pool(
                client, cond, para, bench, idx, gold, tag=f"abl/para/{cond}/{k}"
            )
            biases.append(b)
        rec = {
            "condition": cond,
            "ablation": "paraphrase",
            "bias_mean": float(np.mean(biases)),
            "bias_std": float(np.std(biases)),
            "bias_min": float(np.min(biases)),
            "bias_max": float(np.max(biases)),
            "biases": [float(b) for b in biases],
            "k": len(biases),
        }
        _write(rec)
        print(
            f"{cond} paraphrase: bias {rec['bias_mean']:+.2%} +-{rec['bias_std']:.2%} "
            f"[{rec['bias_min']:+.2%},{rec['bias_max']:+.2%}] over {rec['k']} wordings",
            flush=True,
        )
        # Few-shot prompts with 0, 2 and 4 examples.
        base_where = PARAPHRASES[cond][0]
        for ns in (0, 2, 4):
            fs = FEWSHOT[cond][:ns] if ns else None
            b, acc = await bias_on_pool(
                client, cond, base_where, bench, idx, gold, fewshot=fs, tag=f"abl/fs{ns}/{cond}"
            )
            _write({"condition": cond, "ablation": "fewshot", "n_shot": ns, "bias": b, "acc": acc})
            print(f"  fewshot {ns}: bias={b:+.2%} acc={acc:.2%}", flush=True)
    await client.close()
    print(f"\nwrote {OUTP}; total spend ${client.ledger.spent():.2f}", flush=True)


def _write(rec):
    with open(OUTP, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
