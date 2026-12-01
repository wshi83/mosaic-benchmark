"""UQE and UDF on UDA-Bench documents.

UDA-Bench pairs unstructured documents with manually annotated relational tables.
Documents join to table rows by integer id (document "<ID>.txt"), and only ids present in
both are scored. Conditions are COUNT(*) WHERE <attribute predicate>, with ground truth
from the table. The run on the Player subset is recorded in
docs/PREREGISTRATION_ADDENDUM.md and is not part of the reported results; the documents
are not redistributed.

Reads the documents and tables under data/raw/ext/community/Bench-U, a path relative to
the working directory, so the script runs from the repository root. Appends to
results/uda.jsonl. The script calls the OpenAI API (embeddings and the gpt-5.4-nano oracle)
and needs OPENAI_API_KEY.

Usage:
    python -m experiments.run_uda --dataset player|legal [--quick]
"""

import argparse
import asyncio
import csv
from pathlib import Path

import numpy as np

from experiments.runner import append_result
from mosaic import config
from mosaic.baselines.udf import udf_aggregate_count
from mosaic.kernels.aggregation import aggregate_count, cluster_embeddings
from mosaic.llm.client import OpenAIClient, parse_bool
from mosaic.metrics import relative_error
from mosaic.stats import stratified_bootstrap_ci

BENCH = Path("data/raw/ext/community/Bench-U")
ORACLE = config.NANO_MODEL

# Each condition is (condition key, natural-language WHERE clause, gold predicate over the
# table row).
DATASETS = {
    "player": {
        "docs": BENCH / "raw_player" / "player",
        "gt_csv": BENCH / "Query" / "Player" / "player.csv",
        "id_col": "ID",
        "unit": "biography of a basketball player",
        "conditions": [
            (
                "uda_player/american",
                "the player is American",
                lambda r: r.get("nationality", "").strip() == "American",
            ),
            (
                "uda_player/frontcourt",
                "the player plays a frontcourt position (center or forward)",
                lambda r: r.get("position", "") == "Frontcourt",
            ),
            (
                "uda_player/has_college",
                "the player attended a college or university",
                lambda r: bool(r.get("college", "").strip()),
            ),
        ],
    },
    "legal": {
        "docs": BENCH / "raw_legal" / "legal",
        "gt_csv": BENCH / "Query" / "Legal" / "Legal.csv",
        "id_col": "id",
        "unit": "legal case document",
        "conditions": [
            (
                "uda_legal/administrative",
                "this is an administrative case",
                lambda r: r.get("case_type", "") == "Administrative Case",
            ),
            (
                "uda_legal/civil",
                "this is a civil case",
                lambda r: r.get("case_type", "") == "Civil Case",
            ),
            (
                "uda_legal/dismissed",
                "the case was dismissed",
                lambda r: r.get("verdict", "") == "Dismissed",
            ),
            (
                "uda_legal/criminal",
                "this is a criminal case",
                lambda r: r.get("case_type", "") == "Criminal Case",
            ),  # rare ~1.8%
        ],
    },
}


def load_dataset(name):
    cfg = DATASETS[name]
    gt = {}
    for row in csv.DictReader(open(cfg["gt_csv"])):
        gt[str(row[cfg["id_col"]]).strip()] = row
    docs, gtrows = [], []
    docdir = cfg["docs"]
    # The download (gdown) may nest the documents: if the expected directory is missing, take
    # the directory of the first .txt file found under its parent.
    if not docdir.exists():
        cands = list(docdir.parent.rglob("*.txt")) if docdir.parent.exists() else []
        if cands:
            docdir = cands[0].parent
    for p in sorted(docdir.glob("*.txt"), key=lambda x: int(x.stem) if x.stem.isdigit() else 0):
        did = p.stem
        if did in gt:
            docs.append(p.read_text(errors="ignore")[:12000])
            gtrows.append(gt[did])
    return cfg, docs, gtrows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--budget", type=int, default=config.B_AGG)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg, docs, gtrows = load_dataset(args.dataset)
    n = len(docs)
    print(f"[uda/{args.dataset}] {n} docs joined to GT", flush=True)
    if n < 5:
        print("too few joined documents; check the download and the extraction", flush=True)
        return

    # Embed the documents (OpenAI text-embedding-3-large) for the stratified sampling.
    client = OpenAIClient(provider="openai")
    ecli = OpenAIClient(ledger=client.ledger, cache=client.cache, provider="openai")
    vecs = []
    for i in range(0, n, 256):
        chunk = [d[:8000] for d in docs[i : i + 256]]
        r = await ecli._post(
            "embeddings", {"model": config.EMBED_MODEL, "input": chunk, "dimensions": 1024}
        )
        ecli.ledger.record(
            config.EMBED_MODEL,
            f"uda/{args.dataset}/embed",
            r.get("usage", {}).get("prompt_tokens", 0),
            0,
        )
        vecs.extend(d["embedding"] for d in r["data"])
    emb = np.array(vecs, dtype=np.float32)
    clusters = cluster_embeddings(emb, min(config.N_STRATA, n // 5), seed=0)
    budget = min(args.budget, n)
    trials = 1 if args.quick else args.trials

    for key, where, pred in cfg["conditions"]:
        gtmask = np.array([bool(pred(r)) for r in gtrows])
        truth = int(gtmask.sum())

        def make_oracle(tag):
            async def one(i):
                msgs = [
                    {
                        "role": "system",
                        "content": f"Read the following {cfg['unit']}, and only reply <True> if "
                        f"{where}, or <False> otherwise.",
                    },
                    {"role": "user", "content": docs[i]},
                ]
                return parse_bool(await client.chat(msgs, tag=tag, model=ORACLE))

            async def ob(idx):
                return list(await asyncio.gather(*[one(i) for i in idx]))

            return ob

        for trial in range(trials):
            for method in ("uqe", "udf"):
                tag = f"uda/{args.dataset}/{key}/{method}"
                spent0 = client.ledger.spent()
                if method == "uqe":
                    est, sidx, fv = await aggregate_count(
                        emb,
                        make_oracle(tag),
                        budget=budget,
                        n_strata=clusters.max() + 1,
                        seed=trial,
                        clusters=clusters,
                    )
                    valid = ~np.isnan(fv)
                    ci = stratified_bootstrap_ci(
                        sidx[valid], fv[valid], clusters, n, n_boot=400, seed=trial
                    )
                else:
                    est, _ = await udf_aggregate_count(n, make_oracle(tag), budget, seed=trial)
                    ci = None
                rec = {
                    "task": "uda_agg",
                    "dataset": args.dataset,
                    "condition": key,
                    "method": method,
                    "trial": trial,
                    "budget": budget,
                    "estimate": est,
                    "true": truth,
                    "n_docs": n,
                    "rel_err": relative_error(est, truth) if truth else None,
                    "cost_usd": client.ledger.spent() - spent0,
                }
                if ci:
                    rec["ci95"] = ci[0.95]
                    rec["ci95_covers"] = int(ci[0.95][0] <= truth <= ci[0.95][1])
                append_result("uda.jsonl", rec)
                e = rec["rel_err"]
                print(
                    f"{key} {method} t{trial}: est={est:.0f} true={truth} "
                    f"err={(f'{e:.2%}' if e is not None else 'NA')} "
                    f"${rec['cost_usd']:.3f}",
                    flush=True,
                )
    await client.close()
    await ecli.close()
    print(f"{args.dataset} done; total spend ${client.ledger.spent():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
