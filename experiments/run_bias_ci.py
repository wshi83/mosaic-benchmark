"""Confidence intervals for the oracle-label gap, on the pool and at native prevalence.

Uses the cached oracle sweep (results/oracle_sweep/*.jsonl) and the gold labels of the
full tables, so the datasets must be present; no API calls. Writes results/bias_ci.jsonl
with, for each (condition, model) cell:

  * the signed gap on the gold-balanced pool, with a stratified bootstrap interval;
  * the oracle's TPR and FPR on the pool, which do not depend on prevalence;
  * the implied gap at the dataset's native prevalence pi, from transporting (TPR, FPR):
        gap(pi) = pi*TPR + (1-pi)*FPR - pi = (1-pi)*FPR - pi*(1-TPR),
    with a stratified bootstrap interval. At low prevalence the FPR term dominates, so an
    oracle that is nearly unbiased on a balanced pool can over-count a rare event.

The script also writes the pool accounting (pool size, positives, native prevalence, table
size, oracle calls) to results/pool_accounting.jsonl.

The point values (pool_bias, native_bias) are plug-in estimates from the observed TPR and
FPR, so pool_bias equals signed_bias in results/debias.jsonl; only the intervals come from
the bootstrap. Each cell's bootstrap is seeded with zlib.crc32("<slug>|<model>"), which
makes a re-run reproduce every interval (Python's hash() is salted per process).

Usage:
    python -m experiments.run_bias_ci
"""

import json
import zlib

import numpy as np

from experiments.run_media import MediaBench
from experiments.run_oracle_sweep import CORE
from experiments.run_text import MosaicBench
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.conditions_media import MEDIA_CONDITIONS

SWEEP = config.RESULTS_DIR / "oracle_sweep"
OUT = config.RESULTS_DIR / "bias_ci.jsonl"
POOL_OUT = config.RESULTS_DIR / "pool_accounting.jsonl"
NBOOT = 5000


def slug_to_key_modality():
    m = {}
    for modality, keys in CORE.items():
        for k in keys:
            m[k.replace("/", "_")] = (k, modality)
    return m


def native_prevalence(key, modality):
    """Return the gold prevalence of the full table (the deployed base rate) and its size N."""
    if modality == "text":
        bench = MosaicBench(TEXT_CONDITIONS[key]["dataset"])
        gt = bench.gt_mask_text(key)
    else:
        bench = MediaBench(MEDIA_CONDITIONS[key]["dataset"])
        gt = bench.gt_mask_media(key)
    return float(gt.mean()), int(gt.size)


def boot_bias(gold, lab, pi, rng):
    """Run the stratified bootstrap over the pool rows.

    Positives and negatives are resampled separately (respecting the fixed stratified pool),
    TPR and FPR are recomputed per replicate and transported to the native prevalence pi.

    Returns:
        The bootstrap samples of the pool bias and of the native bias.
    """
    pos = np.where(gold == 1)[0]
    neg = np.where(gold == 0)[0]
    pool_b = np.empty(NBOOT)
    nat_b = np.empty(NBOOT)
    base = gold.mean()
    for b in range(NBOOT):
        rp = pos[rng.integers(0, len(pos), len(pos))]
        rn = neg[rng.integers(0, len(neg), len(neg))]
        tpr = lab[rp].mean()
        fpr = lab[rn].mean()
        # Pool bias at the pool's own base rate, held fixed at the sample base rate.
        pool_b[b] = base * tpr + (1 - base) * fpr - base
        nat_b[b] = pi * tpr + (1 - pi) * fpr - pi
    return pool_b, nat_b


def main():
    skm = slug_to_key_modality()
    if OUT.exists():
        OUT.unlink()
    if POOL_OUT.exists():
        POOL_OUT.unlink()
    nat_cache = {}
    for fp in sorted(SWEEP.glob("*.jsonl")):
        slug = fp.stem
        if slug not in skm:
            continue
        key, modality = skm[slug]
        rows = [json.loads(l) for l in fp.read_text().splitlines()]
        gold = np.array([r["gold"] for r in rows])
        if key not in nat_cache:
            nat_cache[key] = native_prevalence(key, modality)
        pi, fullN = nat_cache[key]
        models = sorted({m for r in rows for m in r["labels"]})

        n_calls = 0
        for mdl in models:
            raw = np.array([r["labels"].get(mdl) for r in rows], dtype=object)
            valid = np.array([x is not None for x in raw])
            n_calls += int(valid.sum())
            if valid.sum() < 10:
                continue
            # Same convention as run_debias.py: a declined or missing verdict (None) counts as
            # negative (0) and the full pool of N rows is scored, so every oracle is evaluated
            # on identical rows and pool_bias matches signed_bias in results/debias.jsonl.
            lab = np.where(valid, raw, 0).astype(int)
            gv = gold.astype(int)
            if gv.sum() == 0 or (gv == 0).sum() == 0:
                continue
            tpr = float(lab[gv == 1].mean())
            fpr = float(lab[gv == 0].mean())
            rng = np.random.default_rng(zlib.crc32(f"{slug}|{mdl}".encode()))
            pool_b, nat_b = boot_bias(gv, lab, pi, rng)
            rec = {
                "condition": key,
                "model": mdl,
                "modality": modality,
                "pool_n": int(len(gv)),
                "n_declined": int((~valid).sum()),
                "pool_prev": float(gv.mean()),
                "native_prev": pi,
                "full_N": fullN,
                "tpr": tpr,
                "fpr": fpr,
                "pool_bias": float(lab.mean() - gv.mean()),
                "pool_bias_lo": float(np.percentile(pool_b, 2.5)),
                "pool_bias_hi": float(np.percentile(pool_b, 97.5)),
                "native_bias": float(pi * tpr + (1 - pi) * fpr - pi),
                "native_bias_lo": float(np.percentile(nat_b, 2.5)),
                "native_bias_hi": float(np.percentile(nat_b, 97.5)),
            }
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            sig = "*" if (rec["pool_bias_lo"] > 0 or rec["pool_bias_hi"] < 0) else " "
            print(
                f"{key:24s} {mdl:18s} pool={rec['pool_bias']:+.1%}"
                f"[{rec['pool_bias_lo']:+.1%},{rec['pool_bias_hi']:+.1%}]{sig} "
                f"TPR={tpr:.2f} FPR={fpr:.2f} "
                f"native@{pi:.1%}={rec['native_bias']:+.1%}"
                f"[{rec['native_bias_lo']:+.1%},{rec['native_bias_hi']:+.1%}]",
                flush=True,
            )

        pool_rec = {
            "condition": key,
            "modality": modality,
            "pool_n": len(rows),
            "pool_pos": int(gold.sum()),
            "pool_prev": float(gold.mean()),
            "native_prev": pi,
            "full_N": fullN,
            "n_models": len(models),
            "oracle_calls": n_calls,
        }
        with open(POOL_OUT, "a") as f:
            f.write(json.dumps(pool_rec) + "\n")

    print(f"\nwrote {OUT} and {POOL_OUT}", flush=True)


if __name__ == "__main__":
    main()
