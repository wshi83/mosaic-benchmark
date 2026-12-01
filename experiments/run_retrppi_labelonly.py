"""Label-only baseline for the budget-coupled precision@B interval.

For each of the four text conditions and budgets B of run_retrieval_ppi.py, the candidate set
is the saved MIPS top-B list (results/retrieval_ppi_ranked.npz) and the anchor is the same
50-row draw (rng = default_rng(r), r = 0..299; rng.choice(B, 50, replace=False)). The gold
labels of the 50 anchor rows alone give the exact hypergeometric interval for the number of
positives among the B candidates (the finite-population analog of Clopper-Pearson: the anchor
is 50 of B rows drawn without replacement). The script records the interval's coverage of the
true precision@B and its mean width in precision units, next to the coverage and width of the
budget-coupled interval in results/retrieval_ppi.jsonl.

Reads results/retrieval_ppi_ranked.npz, results/retrieval_ppi.jsonl and the gold labels in
data/processed/ext/<dataset>.parquet. Writes results/retrppi_labelonly.json, which
make_retrieval_convention_tables.py prints in outputs/tables/retrppi.tex (coverage of the
retrieval intervals) next to the budget-coupled and naive intervals. Uses gold labels and
the saved ids only.

Usage:
    python -m experiments.run_retrppi_labelonly
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import hypergeom

from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS

OUT = config.RESULTS_DIR / "retrppi_labelonly.json"
CONDS = ["civil_comments/toxic", "civil_comments/threat", "goemotions/grief", "amazon/dissatisfied"]
BUDGETS, ANCHOR, REPS, ALPHA = [64, 128, 256, 512], 50, 300, 0.05


def hyper_ci(k, n, npop):
    """Return the equal-tailed exact interval for K, the number of positives in a population.

    Args:
        k: Number of positives in the sample.
        n: Size of the sample, drawn without replacement.
        npop: Size of the population.

    Returns:
        The lower and upper end of the interval for K.
    """
    ks = np.arange(0, npop + 1)
    feasible = (ks >= k) & (npop - ks >= n - k)
    up = hypergeom.sf(k - 1, npop, ks, n)  # P(X >= k | K)
    dn = hypergeom.cdf(k, npop, ks, n)  # P(X <= k | K)
    ok = feasible & (up > ALPHA / 2) & (dn > ALPHA / 2)
    return ks[ok].min(), ks[ok].max()


def main():
    ranked = dict(np.load(config.RESULTS_DIR / "retrieval_ppi_ranked.npz"))
    pub = {}
    for line in (config.RESULTS_DIR / "retrieval_ppi.jsonl").read_text().splitlines():
        r = json.loads(line)
        pub[(r["condition"], r["B"])] = r  # last record wins, as the table does
    out = []
    for cond in CONDS:
        c = TEXT_CONDITIONS[cond]
        ids = ranked[f"{cond.replace('/', '__')}__ranked"]
        ds = c["dataset"].split("/")[1]
        labs = pq.read_table(
            config.ROOT / "data" / "processed" / "ext" / f"{ds}.parquet", columns=["label"]
        ).column("label")
        gold = np.array(
            [c["gt"](x) for x in labs.take(pa.array(ids.astype(np.int64))).to_pylist()], int
        )
        for B in BUDGETS:
            g = gold[:B]
            k_true, p_true = int(g.sum()), float(g.mean())
            P = pub[(cond, B)]
            assert abs(p_true - P["true_prec"]) < 1e-12 and k_true == P["n_pos_in_topB"], (cond, B)
            hits, width = 0, 0.0
            for rep in range(REPS):
                a = np.random.default_rng(rep).choice(B, min(ANCHOR, B), replace=False)
                lo, hi = hyper_ci(int(g[a].sum()), len(a), B)
                hits += int(lo <= k_true <= hi)
                width += (hi - lo) / B
            out.append(
                {
                    "condition": cond,
                    "B": B,
                    "true_prec": p_true,
                    "n_pos": k_true,
                    "labelonly_cov": hits / REPS,
                    "labelonly_width": width / REPS,
                    "budget_coupled_cov": P["ppi_cov"],
                    "budget_coupled_width": P["ppi_mean_width"],
                }
            )
            print(
                f"{cond:22s} B={B:3d} pos={k_true:3d} label-only {100 * hits / REPS:5.1f}% "
                f"w={width / REPS:.3f} | budget-coupled {100 * P['ppi_cov']:5.1f}% "
                f"w={P['ppi_mean_width']:.3f}"
            )
    OUT.write_text(json.dumps(out, indent=1))
    narrower = sum(r["labelonly_width"] < r["budget_coupled_width"] for r in out)
    print(
        f"wrote {OUT}; label-only narrower in {narrower}/{len(out)} settings; coverage "
        f"{100 * min(r['labelonly_cov'] for r in out):.1f}-{100 * max(r['labelonly_cov'] for r in out):.1f}%"
    )


if __name__ == "__main__":
    main()
