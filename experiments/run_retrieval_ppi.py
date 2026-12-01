"""PPI interval for precision@B of a retrieved set.

For each condition the table is ranked by MIPS (embedding similarity to the predicate),
the top B rows are labeled by the oracle, and precision@B is corrected with a gold anchor
drawn from those B rows; recall@B uses the known number of positives. For four text
conditions and every budget B, the script writes one record to
results/retrieval_ppi.jsonl: the coverage of the naive (oracle-only) and of the PPI
interval for precision@B, and the coverage of the PPI interval carried over to recall@B
and F1@B, over --reps draws (default 300) of an anchor of --anchor rows (default 50). Each
record also holds the mean width of the two intervals over the same anchor draws
(ppi_mean_width, naive_mean_width) and the true positives among the top B (n_pos_in_topB).

API calls (OpenAI, OPENAI_API_KEY): one embeddings call per condition for the query
vector, and the oracle verdicts, which go through the response cache. Query vectors and
the ranked ids are saved to results/retrieval_ppi_ranked.npz on the first run and reused;
--offline refuses any embeddings call and raises on a cache miss. The script needs the
datasets and their embeddings.

Usage:
    python -m experiments.run_retrieval_ppi [--budgets 64 128 256 512] [--offline]
"""

import argparse
import asyncio
import json

import numpy as np

from experiments.run_text import MosaicBench
from mosaic import config
from mosaic.baselines.mips import mips_retrieve
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.embed.text import load_embeddings
from mosaic.llm.ledger import CostLedger
from mosaic.llm.multi import MultiOracle
from mosaic.ppi import retrieval_ppi

OUT = config.RESULTS_DIR / "retrieval_ppi.jsonl"
RANKED = config.RESULTS_DIR / "retrieval_ppi_ranked.npz"  # query vectors and top-Bmax ids
# Text conditions with a clear retrieval predicate and a spread of prevalence.
CONDS = ["civil_comments/toxic", "civil_comments/threat", "goemotions/grief", "amazon/dissatisfied"]
MODEL = "gpt-5.4-nano"


def skey(cond, what):
    """Return the npz key of a saved array of `cond`.

    For example, ("civil_comments/toxic", "qv") gives "civil_comments__toxic__qv".
    """
    return f"{cond.replace('/', '__')}__{what}"


async def query_vec(where):
    """Return the embedding of the predicate text.

    The request goes straight to the embeddings endpoint, outside the response cache and
    the cost log; main() stores the vector in RANKED, so that the request is made once per
    condition.
    """
    import os

    import aiohttp

    async with aiohttp.ClientSession() as s:
        async with s.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={"model": config.EMBED_MODEL, "input": [where], "dimensions": 1024},
        ) as r:
            d = await r.json()
    return np.array(d["data"][0]["embedding"], dtype=np.float32)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="*", type=int, default=[64, 128, 256, 512])
    ap.add_argument("--anchor", type=int, default=50)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument(
        "--offline",
        action="store_true",
        help="no API calls: saved query vectors only; oracle cache miss raises",
    )
    args = ap.parse_args()
    saved = dict(np.load(RANKED)) if RANKED.exists() else {}
    client = MultiOracle(ledger=CostLedger(), concurrency=8)
    if args.offline:

        async def _no_network():
            raise RuntimeError("--offline: oracle cache miss (refusing to call the API)")

        client._sess = _no_network  # judge_raw reaches _sess() only on a cache miss
        missing = [c for c in CONDS if skey(c, "qv") not in saved]
        if missing:
            raise SystemExit(f"--offline: no saved query vector for {missing} in {RANKED}")
    if OUT.exists():
        OUT.unlink()
    for cond in CONDS:
        c = TEXT_CONDITIONS[cond]
        bench = MosaicBench(c["dataset"])
        emb = load_embeddings(c["dataset"])
        gt = bench.gt_mask_text(cond)
        if skey(cond, "qv") in saved:
            qv = saved[skey(cond, "qv")]
        else:
            qv = await query_vec(c["where"])
        Bmax = max(args.budgets)
        ranked = mips_retrieve(emb, qv, Bmax)  # top-Bmax candidate set
        if skey(cond, "ranked") in saved:
            assert np.array_equal(saved[skey(cond, "ranked")][:Bmax], ranked), cond
        saved[skey(cond, "qv")], saved[skey(cond, "ranked")] = qv, ranked
        np.savez(RANKED, **saved)

        # Label the candidate set with the oracle once; every budget B reuses the verdicts.
        async def one(i):
            sysmsg = (
                f"Read the following {c['unit']}, and only reply <True> if "
                f"{c['where']}, or <False> otherwise."
            )
            return await client.judge(
                MODEL,
                sysmsg,
                [{"type": "text", "text": bench.contents[int(i)]}],
                tag=f"retrppi/{cond}",
            )

        olabels = np.array(await asyncio.gather(*[one(i) for i in ranked]), dtype=object)
        cstar = int(gt.sum())  # total positives in the table (known)
        for B in args.budgets:
            sel = ranked[:B]
            ol = np.array([0 if x is None else int(x) for x in olabels[:B]])
            gl = gt[sel].astype(int)
            true_prec = gl.mean()
            naive_prec = ol.mean()
            cap = min(B, cstar)  # capped-recall denominator
            true_rec = gl.sum() / cap
            true_f1 = (
                2 * true_prec * true_rec / (true_prec + true_rec)
                if (true_prec + true_rec) > 0
                else 0.0
            )
            # Coverage over anchor draws: precision@B, recall@B and F1@B.
            nh = ph = rh = fh = 0
            nw = pw = 0.0  # summed widths (precision units)
            for r_ in range(args.reps):
                rng = np.random.default_rng(r_)
                a = rng.choice(B, min(args.anchor, B), replace=False)
                se = np.sqrt(naive_prec * (1 - naive_prec) / B)
                nlo, nhi = naive_prec - 1.96 * se, naive_prec + 1.96 * se
                nh += int(nlo <= true_prec <= nhi)
                nw += nhi - nlo
                res = retrieval_ppi(ol, gl[a], a, B)
                ph += int(res["lo"] <= true_prec <= res["hi"])
                pw += res["hi"] - res["lo"]
                # Because c* is known, recall@B = precision * B / cap and F1 = 2pB / (cap + B)
                # are transforms of precision, so the PPI interval of precision propagates
                # to both.
                rlo, rhi = res["lo"] * B / cap, res["hi"] * B / cap
                rh += int(rlo <= true_rec <= rhi)
                f1lo = 2 * res["lo"] * B / (cap + B)
                f1hi = 2 * res["hi"] * B / (cap + B)
                fh += int(f1lo <= true_f1 <= f1hi)
            rec = {
                "condition": cond,
                "B": B,
                "cstar": cstar,
                "true_prec": float(true_prec),
                "true_recall": float(true_rec),
                "true_f1": float(true_f1),
                "naive_prec": float(naive_prec),
                "naive_cov": nh / args.reps,
                "ppi_cov": ph / args.reps,
                "recall_cov": rh / args.reps,
                "f1_cov": fh / args.reps,
                "n_pos_in_topB": int(gl.sum()),
                "ppi_mean_width": pw / args.reps,
                "naive_mean_width": nw / args.reps,
            }
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"{cond} B={B}: prec={true_prec:.2f} rec={true_rec:.2f} F1={true_f1:.2f} | "
                f"PPI cov prec={ph / args.reps:.0%} rec={rh / args.reps:.0%} F1={fh / args.reps:.0%}",
                flush=True,
            )
    await client.close()
    print(f"\ndone; total spend ${client.ledger.spent():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
