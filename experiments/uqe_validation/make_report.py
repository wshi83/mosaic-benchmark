"""Write the validation report docs/uqe_validation.md.

The report sets the results in results/uqe_validation/*.jsonl next to the numbers that
UQE (Dai et al., 2024) published. Costs come from the cost log (results/ledger.sqlite) and
from results/cost_summary.json.

Usage:
    python -m experiments.uqe_validation.make_report
"""

import collections
import json

import numpy as np

from mosaic import config

PUBLISHED_T1 = {  # UQE's Table 1: condition -> (lc_gpt4turbo, lc_opus, udf, uqe) relative error %
    "imdb/positive": (49.02, 56.05, 13.67, 5.75),
    "abcd/account_access": (69.25, 27.28, 18.99, 11.75),
    "abcd/single_item_query": (78.42, 23.39, 26.95, 12.32),
    "airdialog/book": (47.58, 54.40, 10.15, 4.98),
    "airdialog/no_flight": (47.92, 53.88, 21.08, 8.78),
    "airdialog/no_reservation": (50.54, 57.49, 21.19, 7.23),
    "clevr/obj_count_lt_4": (22.46, 48.15, 31.04, 9.55),
    "clevr/spheres_gt_3": (35.72, 91.09, 19.35, 15.14),
}
PUBLISHED_T2 = {  # UQE's Table 2: condition -> (lc_gpt4turbo, lc_opus, udf, mips, uqe) F1
    "imdb/positive": (0.397, 0.556, 0.505, 0.875, 0.978),
    "abcd/account_access": (0.045, 0.080, 0.076, 0.961, 0.940),
    "abcd/single_item_query": (0.023, 0.082, 0.065, 0.266, 0.935),
    "airdialog/book": (0.327, 0.585, 0.342, 0.930, 0.979),
    "airdialog/no_flight": (0.066, 0.228, 0.144, 0.867, 0.928),
    "airdialog/no_reservation": (0.156, 0.297, 0.145, 0.965, 0.969),
    "airdialog/cancel": (0.006, 0.013, 0.013, 0.066, 0.741),
    "clevr/obj_count_lt_4": (0.058, 0.066, 0.093, 0.023, 0.850),
    "clevr/spheres_gt_3": (0.037, 0.099, 0.089, 0.145, 0.633),
}
PUBLISHED_T3 = {  # UQE's Table 3: group-by configuration -> (lc_gpt4turbo, lc_opus, uqe) EMD
    "airdialog/outcomes": (0.143, 0.121, 0.111),
    "abcd/account_access_types": (0.154, 0.113, 0.110),
    "abcd/single_items": (0.031, 0.011, 0.005),
}
# UQE's Table 5 gives the relative error % on IMDB by budget, for UQE and for UDF.
PUBLISHED_T5 = {512: None, 256: None, 128: 5.75, 64: 6.84, 32: 8.29}
PUBLISHED_T5_UDF = {512: 8.11, 256: 8.35, 128: 13.67}


def load(path):
    """Load a result file of results/uqe_validation/, or return [] if it does not exist.

    For a repeated (condition, method, budget, trial), the later row (a rerun) replaces the
    earlier one.
    """
    f = config.RESULTS_DIR / "uqe_validation" / path
    if not f.exists():
        return []
    seen = {}
    for line in open(f):
        r = json.loads(line)
        key = (
            r.get("condition") or r.get("config"),
            r.get("method"),
            r.get("budget"),
            r.get("trial", len(seen)),
        )
        seen[key] = r
    return list(seen.values())


def agg_stats(rows, keyfields, valfield):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keyfields)].append(r[valfield])
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in g.items()}


def ledger_costs(prefix, rows, cond_field="condition"):
    """Return the cost per query for each (condition, method).

    Uses the mean cost of the trials that made paid calls; if every kept trial was served
    from the cache, falls back to the total logged spend on the tag divided by the number of
    trials.

    Args:
        prefix: First part of the cost-log tags, "<prefix>/<condition>/<method>".
        rows: Result rows as returned by load.
        cond_field: Field of a row that holds the condition.

    Returns:
        {(condition, method): (cost in USD, 0.0, number of trials)}.
    """
    import sqlite3

    c = sqlite3.connect(config.LEDGER_DB)
    totals = dict(
        c.execute(
            "SELECT tag, SUM(cost_usd) FROM calls WHERE tag LIKE ? GROUP BY tag", (prefix + "/%",)
        ).fetchall()
    )
    g = collections.defaultdict(list)
    for r in rows:
        g[(r[cond_field], r["method"])].append(r["cost_usd"])
    out = {}
    for k, v in g.items():
        fresh = [x for x in v if x > 1e-4]
        if fresh:
            out[k] = (float(np.mean(fresh)), 0.0, len(v))
        else:
            out[k] = (totals.get(f"{prefix}/{k[0]}/{k[1]}", 0.0) / max(len(v), 1), 0.0, len(v))
    return out


def fmt(mean, std, pct=False, n=None):
    if pct:
        return f"{mean:.2%}±{std:.2%}" if n != 1 else f"{mean:.2%}"
    return f"{mean:.3f}±{std:.3f}" if n != 1 else f"{mean:.3f}"


def by_method(rows, key, val):
    """Return {condition: {method: mean of val over trials}}."""
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        g[r[key]][r["method"]].append(r[val])
    return {c: {m: float(np.mean(v)) for m, v in d.items()} for c, d in g.items()}


def listing(items):
    return ", ".join(f"`{x}`" for x in items)


def summary():
    """Return the lines of the summary section: the comparison in words.

    Every count and example is computed from the results.
    """
    agg_rows = [r for r in load("aggregation.jsonl") if r["budget"] == 128]
    agg = by_method(agg_rows, "condition", "rel_err")
    signed = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in agg_rows:
        signed[r["condition"]][r["method"]].append((r["estimate"] - r["true"]) / r["true"])
    retr = by_method(load("retrieval.jsonl"), "condition", "f1")
    gb = by_method(load("groupby.jsonl"), "config", "emd")
    sweep = by_method(
        [r for r in load("aggregation.jsonl") if r["condition"] == "imdb/positive"],
        "budget",
        "rel_err",
    )

    L = ["## Summary", ""]
    worse_udf = [c for c, d in agg.items() if d["uqe"] >= d["udf"]]
    worse_lc = [c for c, d in agg.items() if d["uqe"] >= d["lc"]]
    L.append(
        f"- **Aggregation** (budget 128, {len(agg)} conditions). UQE's relative error is below "
        f"UDF's on {len(agg) - len(worse_udf)} conditions and below the long-context "
        f"baseline's on {len(agg) - len(worse_lc)}. It is not below UDF's on "
        f"{listing(worse_udf)}."
    )
    ratio = {c: agg[c]["uqe"] / (PUBLISHED_T1[c][3] / 100) for c in PUBLISHED_T1 if c in agg}
    over2 = [c for c, v in ratio.items() if v > 2]
    L.append(
        f"- **Against the published UQE errors** ({len(ratio)} conditions). The reimplementation's error is lower on "
        f"{sum(v < 1 for v in ratio.values())} and within a factor of two on "
        f"{sum(v <= 2 for v in ratio.values())}; the exception is "
        + ", ".join(f"`{c}` ({ratio[c]:.1f}x)" for c in over2)
        + "."
    )
    beats_mips = [c for c, d in retr.items() if d["uqe"] > d["mips"]]
    L.append(
        f"- **Retrieval** ({len(retr)} conditions). UQE's F1 is above UDF's on "
        f"{sum(d['uqe'] > d['udf'] for d in retr.values())} conditions and above the "
        f"long-context baseline's on {sum(d['uqe'] > d['lc'] for d in retr.values())}. It is "
        f"above MIPS on {listing(beats_mips)}, and MIPS is at least as good on the other "
        f"{len(retr) - len(beats_mips)}."
    )
    gb_worse = [c for c, d in gb.items() if d["uqe"] >= d["lc"]]
    L.append(
        f"- **Group-by** ({len(gb)} configurations). UQE's EMD is below the long-context "
        f"baseline's on {len(gb) - len(gb_worse)}; the exception is {listing(gb_worse)}."
    )
    bs = sorted(sweep)
    mono = all(sweep[bs[i]]["uqe"] >= sweep[bs[i + 1]]["uqe"] for i in range(len(bs) - 1))
    below = all(d["uqe"] < d["udf"] for d in sweep.values())
    L.append(
        f"- **Budget sweep** on IMDB (B = {bs[0]} to {bs[-1]}). UQE's error "
        + (
            "falls monotonically with the budget"
            if mono
            else "does not fall monotonically with the budget"
        )
        + (
            " and is below UDF's at every budget."
            if below
            else " and is not below UDF's at every budget."
        )
    )
    L += [
        "",
        "Two things explain most of the differences from the published tables.",
        "",
        f"1. The long-context baseline runs on a much stronger model than in 2024. Its error on "
        f"IMDB aggregation is {agg['imdb/positive']['lc']:.1%} here, against "
        f"{PUBLISHED_T1['imdb/positive'][0]:.1f}% as published, so it is a harder baseline; the "
        "comparison with UDF, which shares UQE's model, budget and prompts and differs only in "
        "sampling, is the like-for-like one.",
        f"2. On `clevr/obj_count_lt_4` the oracle itself over-counts on the downsampled images: "
        f"the uniform-sample estimates of UDF and the long-context baseline are "
        f"{np.mean(signed['clevr/obj_count_lt_4']['udf']):+.0%} and "
        f"{np.mean(signed['clevr/obj_count_lt_4']['lc']):+.0%} off the true count on average. "
        "Stratified sampling reduces variance; it cannot remove an error of the oracle, which "
        "is the gap that MOSAIC measures.",
        "",
    ]
    return L


def main():
    lines = [
        "# Validation of the UQE reimplementation",
        "",
        "UQE (Dai et al., NeurIPS 2024, [arXiv:2407.09522](https://arxiv.org/abs/2407.09522)) "
        "has no public code release, so MOSAIC uses a reimplementation written from its "
        "published description (`mosaic/kernels/`, `mosaic/uql/`). Before the benchmark was "
        "built, it was run on UQE's own datasets (IMDB, ABCD, AirDialog, CLEVR) and compared "
        "with the published tables. `experiments/uqe_validation/make_report.py` writes this report "
        "from `results/uqe_validation/`; the scripts that produced those results are in "
        "`experiments/uqe_validation/`.",
        "",
    ]

    lines += [
        "## Differences from the original setup",
        "",
        "1. **Models.** gpt-5.5 (Azure, version 2026-04-24), with reasoning effort none for "
        "text and low for the CLEVR images, replaces claude-3-haiku (text) and gpt-4o "
        "(images) in UQE and UDF, and gpt-4-turbo and claude-3-opus in the long-context "
        "baseline (lc).",
        "2. **Embeddings.** text-embedding-3-large at 1024 dimensions replaces voyage-2, and "
        "CLIP ViT-L/14 replaces the Google Vertex multimodal embeddings. EMD depends on the "
        "embedder, so its absolute values are not comparable with the published ones.",
        "3. **Trials.** 8 for aggregation, as in UQE, and 3 for retrieval and "
        "group-by. MIPS is deterministic and runs once.",
        "4. **AirDialog.** The public splits hold 361,822 dialogs (UQE reports "
        "402,037); the occurrence rates agree with its Table 6.",
        "5. **Retrieval F1** uses budget-capped recall, TP / min(B, number of positives), the "
        "reading under which the published values are attainable. The long-context baseline "
        "receives images in chunks of 50, an Azure request limit.",
        "6. **Group names.** The ground-truth group names are the dataset's label slugs with "
        "underscores replaced by spaces.",
        "7. **Group-by classification** runs on the sampled table (16 taxonomy calls and 128 "
        "classification calls), the reading consistent with the cost of $0.04 that UQE "
        "reports for AirDialog.",
        "",
    ]
    lines += summary()

    # Conditional aggregation at budget 128, against UQE's Table 1.
    rows = [r for r in load("aggregation.jsonl") if r["budget"] == 128]
    if rows:
        lines += [
            "## Conditional aggregation (UQE's Table 1)",
            "",
            "Relative error, mean ± standard deviation over trials, with the cost per query "
            "in parentheses. The published long-context column is lc-gpt-4-turbo for the text "
            "datasets and lc-gpt-4o for CLEVR.",
            "",
            "| Condition | lc (here) | UDF (here) | UQE (here) | published lc / UDF / UQE |",
            "|---|---|---|---|---|",
        ]
        err = agg_stats(rows, ("condition", "method"), "rel_err")
        cost = ledger_costs("agg", rows)
        conds = list(PUBLISHED_T1) + sorted({c for c, _ in err} - set(PUBLISHED_T1))
        for cond in conds:
            cells = []
            for m in ("lc", "udf", "uqe"):
                if (cond, m) in err:
                    e, c = err[(cond, m)], cost[(cond, m)]
                    cells.append(f"{fmt(e[0], e[1], pct=True, n=e[2])} (${c[0]:.2f})")
                else:
                    cells.append("—")
            p = PUBLISHED_T1.get(cond)
            published = f"{p[0]:.1f}% / {p[2]:.1f}% / {p[3]:.2f}%" if p else "not reported"
            lines.append(f"| {cond} | {cells[0]} | {cells[1]} | {cells[2]} | {published} |")
        lines.append("")

    # Semantic retrieval, against UQE's Table 2.
    rows = load("retrieval.jsonl")
    if rows:
        lines += [
            "## Semantic retrieval (UQE's Table 2)",
            "",
            "F1, with the cost per query in parentheses.",
            "",
            "| Condition | lc (here) | UDF (here) | MIPS (here) | UQE (here) | published lc / UDF / MIPS / UQE |",
            "|---|---|---|---|---|---|",
        ]
        f1 = agg_stats(rows, ("condition", "method"), "f1")
        cost = ledger_costs("retr", rows)
        for cond in PUBLISHED_T2:
            cells = []
            for m in ("lc", "udf", "mips", "uqe"):
                if (cond, m) in f1:
                    s, c = f1[(cond, m)], cost[(cond, m)]
                    cells.append(f"{fmt(s[0], s[1], n=s[2])} (${c[0]:.2f})")
                else:
                    cells.append("—")
            p = PUBLISHED_T2[cond]
            lines.append(
                f"| {cond} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
                f"{p[0]:.3f} / {p[2]:.3f} / {p[3]:.3f} / {p[4]:.3f} |"
            )
        lines.append("")

    # Group-by, against UQE's Table 3.
    rows = load("groupby.jsonl")
    if rows:
        lines += [
            "## Group-by with abstraction (UQE's Table 3)",
            "",
            "EMD (lower is better), with the cost per query in parentheses.",
            "",
            "| Configuration | lc (here) | UQE (here) | published lc-gpt-4-turbo / lc-opus / UQE |",
            "|---|---|---|---|",
        ]
        emd = agg_stats(rows, ("config", "method"), "emd")
        cost = ledger_costs("groupby", rows, cond_field="config")
        for cfg in PUBLISHED_T3:
            cells = []
            for m in ("lc", "uqe"):
                if (cfg, m) in emd:
                    e, c = emd[(cfg, m)], cost[(cfg, m)]
                    cells.append(f"{fmt(e[0], e[1], n=e[2])} (${c[0]:.2f})")
                else:
                    cells.append("—")
            p = PUBLISHED_T3[cfg]
            lines.append(
                f"| {cfg} | {cells[0]} | {cells[1]} | {p[0]:.3f} / {p[1]:.3f} / {p[2]:.3f} |"
            )
        lines.append("")

    # Budget sweep on IMDB, against UQE's Table 5.
    rows = [r for r in load("aggregation.jsonl") if r["condition"] == "imdb/positive"]
    if rows:
        lines += [
            "## Aggregation error against the budget on IMDB (UQE's Table 5)",
            "",
            "| B | UDF (here) | UQE (here) | published UDF / UQE |",
            "|---|---|---|---|",
        ]
        err = agg_stats(rows, ("budget", "method"), "rel_err")
        for B in (512, 256, 128, 64, 32):
            cells = []
            for m in ("udf", "uqe"):
                if (B, m) in err:
                    e = err[(B, m)]
                    cells.append(fmt(e[0], e[1], pct=True, n=e[2]))
                else:
                    cells.append("—")
            pu = f"{PUBLISHED_T5_UDF[B]:.2f}%" if PUBLISHED_T5_UDF.get(B) else "—"
            pq = f"{PUBLISHED_T5[B]:.2f}%" if PUBLISHED_T5.get(B) else "—"
            lines.append(f"| {B} | {cells[0]} | {cells[1]} | {pu} / {pq} |")
        lines.append("")

    # Sampling variance, as in UQE's Figure 4.
    rows = load("fig4_variance.jsonl")
    if rows:
        lines += [
            "## Uniform against stratified sampling (UQE's Figure 4)",
            "",
            "Mean relative error over 100 runs with the gold labels as the predictor.",
            "",
            "| Condition | uniform | stratified | ratio |",
            "|---|---|---|---|",
        ]
        for r in rows:
            ratio = r["uniform"]["mean_rel_err"] / max(r["stratified"]["mean_rel_err"], 1e-9)
            lines.append(
                f"| {r['condition']} | {r['uniform']['mean_rel_err']:.2%} | "
                f"{r['stratified']['mean_rel_err']:.2%} | {ratio:.2f}x |"
            )
        lines.append("")

    lines += [
        "![Sampling variance of uniform and stratified sampling](figures/uqe_fig4_variance.png)",
        "",
        "![Recall of online learning against the number of oracle calls](figures/uqe_fig5_online_learning.png)",
        "",
    ]

    spend = json.loads((config.RESULTS_DIR / "cost_summary.json").read_text())
    lines += [
        "## Cost",
        "",
        f"The validation runs cost ${spend['partitions']['uqe_reproduction']['cost_usd']:.2f} "
        "in API calls (`results/cost_summary.json`).",
        "",
    ]

    out = config.ROOT / "docs" / "uqe_validation.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
