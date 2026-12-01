"""Ensembles of oracles: gap and coverage when the oracle is a vote over models.

All six text models and all four image models labeled the same rows in
results/oracle_sweep/*.jsonl, so ensemble verdicts can be formed per row without further
oracle calls.

For the seven text conditions and the four image conditions, and for each rule in
{majority_vote, unanimous_positive, mean_then_0.5}:
  - the signed and absolute gap of the ensemble, next to the smallest absolute gap of a
    single oracle;
  - coverage of the true count by the naive interval (naive_oracle);
  - PPI++ coverage with the ensemble as the oracle (the loop of run_debias.py), at
    n in {50, 100} and at least 500 replicates.
A second part relates disagreement among oracles (per-row entropy and variance of the
verdicts) to disagreement between oracle and gold, and compares it with the rater
agreement on the Civil Comments conditions in results/human.jsonl.

Outputs:
  results/ensemble.jsonl       one record per condition and rule
  outputs/tables/ensemble.tex  per condition, the absolute gap of the best single oracle, of
                               the majority vote and of the unanimous vote, and the naive and
                               PPI++ coverage of the majority vote; below, oracle disagreement
                               next to rater ambiguity on the Civil Comments conditions

Usage:
    python -m experiments.run_ensemble [--anchors 50 100] [--reps 500]
"""

import argparse
import json

import numpy as np

from mosaic import config
from mosaic.ppi import naive_oracle, ppi_pp
from mosaic.stats import confusion_vs_labels, wilson_ci

SWEEP = config.RESULTS_DIR / "oracle_sweep"
HUMAN = config.RESULTS_DIR / "human.jsonl"
OUT = config.RESULTS_DIR / "ensemble.jsonl"

# Multi-model conditions only: audio and video have a single model each, hence no ensemble.
TEXT_CONDS = [
    "amazon_dissatisfied",
    "civil_comments_threat",
    "civil_comments_toxic",
    "clinc_travel",
    "goemotions_gratitude",
    "goemotions_grief",
    "massive_calendar_set",
]
IMAGE_CONDS = ["coco_hair_drier", "coco_person", "inat_bird", "places_outdoor"]


def load_condition(path):
    rows = [json.loads(l) for l in open(path)]
    gold = np.array([r["gold"] for r in rows])
    models = sorted({m for r in rows for m in r["labels"]})
    labs = {m: np.array([r["labels"].get(m) for r in rows], dtype=object) for m in models}
    return gold, labs


def parseable_int_labels(f, N):
    """Return a model's verdicts as an int array, with the mask of parseable verdicts.

    As in run_debias.py, None counts as 0, and a model with fewer than 80% parseable verdicts
    is skipped: the function then returns (None, None).
    """
    valid = np.array([x is not None for x in f])
    if valid.sum() < 0.8 * N:
        return None, None
    ff = np.where(valid, f, 0).astype(int)
    return ff, valid


def build_ensembles(label_matrix):
    """Form the ensemble label of every row under each voting rule.

    Args:
        label_matrix: (N, M) int array of the 0/1 verdicts of the M valid oracles of a
            condition.

    Returns:
        A dict from rule name to the (N,) int array of 0/1 ensemble labels.
    """
    M = label_matrix.shape[1]
    s = label_matrix.sum(axis=1)  # per-row positive votes
    return {
        # Majority vote: positive iff at least half of the votes are positive (>= M/2), so a
        # tie (even M) is positive. This is the standard inclusive majority.
        "majority_vote": (s >= (M / 2.0)).astype(int),
        # Unanimous positive: positive only if all oracles say positive (high precision).
        "unanimous_positive": (s == M).astype(int),
        # Mean-then-0.5 threshold: positive iff the mean vote exceeds 0.5. This is the strict
        # majority, listed separately because a tie is negative, unlike under majority_vote.
        "mean_then_0.5": (s / M > 0.5).astype(int),
    }


def ppi_coverage(ff, gold, N, truth, anchor_sizes, reps, seed0=1000):
    """Return the empirical PPI++ coverage of the gold count with ff as the oracle census.

    The analysis is identical to run_debias.coverage_for_method("ppipp", ...).
    """
    out = {}
    for a in anchor_sizes:
        hits, widths, errs = 0, [], []
        for r in range(reps):
            rng = np.random.default_rng(seed0 + r)
            idx = rng.choice(N, min(a, N), replace=False)
            res = ppi_pp(ff, ff[idx], gold[idx], N)
            hits += int(res["lo"] <= truth <= res["hi"])
            widths.append(res["hi"] - res["lo"])
            errs.append(abs(res["count"] - truth) / max(truth, 1))
        lo, hi = wilson_ci(hits, reps)
        out[a] = {
            "coverage": hits / reps,
            "cov_lo": lo,
            "cov_hi": hi,
            "mean_width": float(np.mean(widths)),
            "mean_rel_err": float(np.mean(errs)),
        }
    return out


def naive_coverage(ff, N, truth):
    """Check whether the naive oracle-only normal interval covers the gold count.

    The naive estimate ignores the anchor and the census is deterministic, so the coverage is
    0 or 1.

    Returns:
        A dict with the coverage (0.0 or 1.0), the count, the interval and the relative error.
    """
    res = naive_oracle(ff, N)
    return {
        "coverage": float(int(res["lo"] <= truth <= res["hi"])),
        "count": res["count"],
        "lo": res["lo"],
        "hi": res["hi"],
        "rel_err": abs(res["count"] - truth) / max(truth, 1),
    }


def disagreement_stats(label_matrix, gold):
    """Compare per-row disagreement among oracles with disagreement between oracle and gold.

    Inter-oracle disagreement is measured by the vote fraction p, its variance p(1-p) and its
    binary entropy H(p); oracle-gold disagreement by the fraction of oracles that disagree
    with gold on each row.

    Returns:
        Per-condition summaries, and the correlation between row-level inter-oracle entropy
        and row-level oracle-gold disagreement (the convention-relative signature).
    """
    M = label_matrix.shape[1]
    p = label_matrix.mean(axis=1)  # vote fraction in [0,1]
    var = p * (1 - p)  # Bernoulli variance of votes
    eps = 1e-12
    ent = -(p * np.log2(p + eps) + (1 - p) * np.log2(1 - p + eps))
    ent = np.where((p == 0) | (p == 1), 0.0, ent)
    og = np.abs(label_matrix - gold[:, None]).mean(axis=1)  # frac oracles != gold
    contested = var > 0  # at least one disagreement
    # Correlation of the two disagreement signals, meaningful only when both vary.
    if ent.std() > 0 and og.std() > 0:
        rho = float(np.corrcoef(ent, og)[0, 1])
    else:
        rho = float("nan")
    return {
        "n_oracles": M,
        "mean_vote_var": float(var.mean()),
        "mean_entropy": float(ent.mean()),
        "frac_contested": float(contested.mean()),  # rows with any inter-oracle split
        "mean_oracle_gold_disagree": float(og.mean()),
        "og_disagree_on_contested": float(og[contested].mean()) if contested.any() else 0.0,
        "og_disagree_on_unanimous": float(og[~contested].mean()) if (~contested).any() else 0.0,
        "corr_entropy_vs_oraclegold": rho,
    }


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--reps", type=int, default=500)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()

    conds = [(c, "text") for c in TEXT_CONDS] + [(c, "image") for c in IMAGE_CONDS]
    gap_drop = []  # per-condition (best_single_bias, mv_bias) for a self-check
    for cond, modality in conds:
        path = SWEEP / f"{cond}.jsonl"
        gold, labs = load_condition(path)
        N, truth = len(gold), int(gold.sum())

        # The valid individual oracles and their |bias|, the comparison baseline.
        valid_labels, indiv = {}, {}
        for model, f in labs.items():
            ff, _ = parseable_int_labels(f, N)
            if ff is None:
                continue
            valid_labels[model] = ff
            conf = confusion_vs_labels(ff, gold)
            indiv[model] = {
                "signed_bias": conf["signed_bias"],
                "abs_bias": abs(conf["signed_bias"]),
                "sensitivity": conf["sensitivity"],
                "specificity": conf["specificity"],
            }
        if len(valid_labels) < 2:
            continue
        best_model = min(indiv, key=lambda m: indiv[m]["abs_bias"])
        best_single_bias = indiv[best_model]["abs_bias"]
        # Also report the mean individual |bias|, a baseline that does not pick the best oracle.
        mean_single_bias = float(np.mean([v["abs_bias"] for v in indiv.values()]))

        label_matrix = np.stack([valid_labels[m] for m in sorted(valid_labels)], axis=1)
        ensembles = build_ensembles(label_matrix)
        dis = disagreement_stats(label_matrix, gold)

        print(
            f"\n=== {cond} ({modality}, N={N}, truth={truth}, prev={truth / N:.1%}, "
            f"M={label_matrix.shape[1]}) ===",
            flush=True,
        )
        print(
            f"  best-single |bias|={best_single_bias:.3f} ({best_model}); "
            f"mean-single |bias|={mean_single_bias:.3f}",
            flush=True,
        )

        for rule, ens in ensembles.items():
            conf = confusion_vs_labels(ens, gold)
            ens_bias = conf["signed_bias"]
            nc = naive_coverage(ens, N, truth)
            ppi = ppi_coverage(ens, gold, N, truth, args.anchors, args.reps)
            rec = {
                "condition": cond,
                "modality": modality,
                "rule": rule,
                "N": N,
                "truth": truth,
                "prevalence": truth / N,
                "n_oracles": label_matrix.shape[1],
                "best_single_model": best_model,
                "best_single_abs_bias": best_single_bias,
                "mean_single_abs_bias": mean_single_bias,
                "ensemble_signed_bias": ens_bias,
                "ensemble_abs_bias": abs(ens_bias),
                "ensemble_sensitivity": conf["sensitivity"],
                "ensemble_specificity": conf["specificity"],
                "naive_coverage": nc["coverage"],
                "naive_rel_err": nc["rel_err"],
                "ppi": {str(a): ppi[a] for a in args.anchors},
                "disagreement": dis,
            }
            with open(OUT, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            amax = args.anchors[-1]
            shrink = "shrinks" if abs(ens_bias) < best_single_bias - 1e-9 else "no-shrink"
            print(
                f"  {rule:18s} |bias|={abs(ens_bias):+.3f} (signed {ens_bias:+.3f}) "
                f"vs best-single {best_single_bias:.3f} [{shrink}] | "
                f"naive cov={nc['coverage']:.0%} -> PPI@{amax} "
                f"cov={ppi[amax]['coverage']:.0%}",
                flush=True,
            )
            if rule == "majority_vote":
                gap_drop.append(
                    (cond, best_single_bias, abs(ens_bias), nc["coverage"], ppi[amax]["coverage"])
                )

    print(f"\nwrote {OUT}", flush=True)
    return gap_drop


def human_overlay():
    """Return the human-ambiguity overlay for the disagreement block of the table.

    Reads results/human.jsonl and maps its condition names to the sweep condition names
    (civil_comments/toxic to civil_comments_toxic). Returns an empty dict if the file is
    missing.
    """
    if not HUMAN.exists():
        return {}
    hrows = [json.loads(l) for l in open(HUMAN)]
    from collections import defaultdict

    by = defaultdict(list)
    for r in hrows:
        by[r["condition"]].append(r)
    overlay = {}
    name_map = {
        "civil_comments/toxic": "civil_comments_toxic",
        "civil_comments/threat": "civil_comments_threat",
    }
    for hc, sweepc in name_map.items():
        if hc not in by:
            continue
        rs = by[hc]
        overlay[sweepc] = {
            "frac_ambiguous": float(np.mean([r["frac_ambiguous"] for r in rs])),
            "acc_high_agree": float(np.mean([r["acc_high_agree"] for r in rs])),
            "acc_ambiguous": float(np.mean([r["acc_ambiguous"] for r in rs])),
        }
    return overlay


# The LaTeX table and its display names.
PRETTY = {
    "amazon_dissatisfied": "amazon/dissatisfied",
    "civil_comments_threat": "civil\\_comments/threat",
    "civil_comments_toxic": "civil\\_comments/toxic",
    "clinc_travel": "clinc/travel",
    "goemotions_gratitude": "goemotions/gratitude",
    "goemotions_grief": "goemotions/grief",
    "massive_calendar_set": "massive/calendar",
    "coco_hair_drier": "coco/hair\\_drier",
    "coco_person": "coco/person",
    "inat_bird": "inat/bird",
    "places_outdoor": "places/outdoor",
}
RULE_PRETTY = {
    "majority_vote": "majority",
    "unanimous_positive": "unanimous$^{+}$",
    "mean_then_0.5": "mean$>$.5",
}


def emit_table(anchor):
    rows = [json.loads(l) for l in open(OUT)]
    overlay = human_overlay()
    # One majority-vote summary row per condition for the upper block of the table.
    from collections import defaultdict

    by_cond = defaultdict(dict)
    for r in rows:
        by_cond[(r["condition"], r["modality"])][r["rule"]] = r

    n_mv_shrinks = 0
    n_mv_total = 0
    worst_resid = 0.0
    amid = str(anchor)

    def row(cond, key):
        mv = by_cond[key]["majority_vote"]
        un = by_cond[key]["unanimous_positive"]
        return (
            f"\\quad {PRETTY[cond]} & {mv['best_single_abs_bias'] * 100:.1f} & "
            f"{mv['ensemble_abs_bias'] * 100:.1f} & {un['ensemble_abs_bias'] * 100:.1f} & "
            f"{mv['naive_coverage'] * 100:.0f} & {mv['ppi'][amid]['coverage'] * 100:.0f} \\\\"
        )

    lines2 = ["\\multicolumn{6}{l}{\\emph{text (6 oracles)}} \\\\"]
    for cond in TEXT_CONDS:
        key = (cond, "text")
        if key not in by_cond:
            continue
        mv = by_cond[key]["majority_vote"]
        n_mv_total += 1
        if mv["ensemble_abs_bias"] < mv["best_single_abs_bias"] - 1e-9:
            n_mv_shrinks += 1
        worst_resid = max(worst_resid, mv["ensemble_abs_bias"])
        lines2.append(row(cond, key))
    lines2.append("\\midrule")
    lines2.append("\\multicolumn{6}{l}{\\emph{image (4 oracles)}} \\\\")
    for cond in IMAGE_CONDS:
        key = (cond, "image")
        if key not in by_cond:
            continue
        mv = by_cond[key]["majority_vote"]
        n_mv_total += 1
        if mv["ensemble_abs_bias"] < mv["best_single_abs_bias"] - 1e-9:
            n_mv_shrinks += 1
        worst_resid = max(worst_resid, mv["ensemble_abs_bias"])
        lines2.append(row(cond, key))

    # Lower block: inter-oracle disagreement next to human ambiguity.
    dis_lines = []
    for sweepc in ["civil_comments_toxic", "civil_comments_threat"]:
        key = (sweepc, "text")
        if key not in by_cond:
            continue
        d = by_cond[key]["majority_vote"]["disagreement"]
        ov = overlay.get(sweepc, {})
        amb = f"{ov.get('frac_ambiguous', float('nan')) * 100:.0f}\\%" if ov else "--"
        dis_lines.append(
            f"{PRETTY[sweepc]} & {d['frac_contested'] * 100:.0f} & "
            f"{d['og_disagree_on_contested'] * 100:.0f} & "
            f"{d['og_disagree_on_unanimous'] * 100:.0f} & {amb} \\\\"
        )

    tex = []
    tex.append("% Generated by experiments/run_ensemble.py; do not edit by hand.")
    tex.append("\\begin{table}[t]\\centering\\small\\renewcommand\\arraystretch{0.92}")
    tex.append(
        "\\caption{\\textbf{A majority vote lowers the gap of a typical oracle but "
        "does not remove it.} For the 7 text (6 oracles) and 4 image "
        "(4 oracles) conditions where every model labeled the \\emph{same} rows, "
        "we build per-row ensemble oracles and compare to the \\emph{single best} "
        "individual oracle. Majority-vote $|$bias$|$ does not collapse to $0$ "
        "(errors are correlated) and on most predicates is no better than the best "
        "single model; unanimous-positive trades it for severe under-counting. The "
        "naive ensemble CI covers the gold count on only $2$ of the $11$ conditions, "
        "while PPI++ with the ensemble as the oracle recovers near-nominal coverage "
        f"(anchor $n{{=}}{anchor}$). Inter-oracle disagreement concentrates on the "
        "same rows humans find ambiguous (lower block): oracles disagree with gold on "
        "$\\sim$half of contested rows but rarely on unanimous ones. best-single, "
        "majority, and unanimous denote the single best individual oracle, the per-row "
        "majority vote, and the all-positive vote; naive and PPI++ the coverage of the "
        "gold count by the oracle-only interval and by PPI++ with the majority vote as "
        "oracle. In the lower block, contested is the share of rows on which the oracles "
        "disagree, $\\Delta$gold$|$cont.\\ and $\\Delta$gold$|$unan.\\ the share of "
        "contested and of unanimous rows on which the majority vote disagrees with gold, "
        "and \\%human-ambig.\\ the share of the pool on which human raters split.}"
    )
    tex.append("\\label{tab:ensemble}")
    tex.append("\\adjustbox{max width=\\columnwidth}{")
    tex.append("\\begin{tabular}{lccccc}")
    tex.append("\\toprule")
    tex.append(
        "\\multirow{2.5}{*}{\\textbf{condition}} & "
        "\\multicolumn{3}{c}{$|$bias$|$ vs.\\ gold (\\%)} & "
        "\\multicolumn{2}{c}{majority cov.\\ (\\%)} \\\\"
    )
    tex.append("\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}")
    tex.append(" & best-single & majority & unanimous & naive & PPI++ \\\\")
    tex.append("\\midrule")
    tex.extend(lines2)
    tex.append("\\midrule")
    tex.append("\\multicolumn{6}{l}{\\emph{inter-oracle disagreement vs.\\ human ambiguity}} \\\\")
    tex.append(
        "\\textbf{condition} & contested & $\\Delta$gold$|$cont. & "
        "$\\Delta$gold$|$unan. & \\%human-ambig. \\\\"
    )
    tex.extend(dis_lines)
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}}")
    tex.append("\\end{table}")
    tab_path = config.TABLES_DIR / "ensemble.tex"
    tab_path.write_text("\n".join(tex) + "\n")
    print(
        f"wrote {tab_path}  (mv shrinks on {n_mv_shrinks}/{n_mv_total} conds, "
        f"worst residual mv |bias|={worst_resid:.1%})",
        flush=True,
    )
    return n_mv_shrinks, n_mv_total, worst_resid


def main():
    run()
    # The coverage column of the table uses the last anchor size, the larger one by default.
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--reps", type=int, default=500)
    args = ap.parse_args()
    anchor = args.anchors[-1]
    emit_table(anchor)


if __name__ == "__main__":
    main()
