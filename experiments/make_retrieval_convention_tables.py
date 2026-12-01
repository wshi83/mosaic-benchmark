"""Generate three tables, each in its own file under outputs/tables/.

  retrppi.tex     results/retrieval_ppi.jsonl: PPI coverage by condition and budget B (one
                  record per (condition, B), the last one), naive coverage pooled per B,
                  true positives in each top-B, and the mean width of the PPI and naive
                  intervals per condition; if results/retrppi_labelonly.json exists
                  (written by run_retrppi_labelonly.py), also the exact label-only interval
                  from the same anchor rows
  convention.tex  results/convention_split.jsonl: naive and PPI++ coverage on all rows and on
                  the rows where human raters agree, for every (condition, oracle) cell of
                  the file (two Civil Comments conditions, six oracles)
  frontier.tex    results/retrieval.jsonl: mean F1 at budget 256 for uqe and mips, with the
                  measured prevalences of results/retr_prevalence.json (cached by
                  make_figures.py)

Usage:
    python -m experiments.make_retrieval_convention_tables
"""

import json

import numpy as np

from mosaic import config

TBL = config.TABLES_DIR
OURS = "\\rowcolor{teal!15}"  # anchor-calibrated estimator rows: shaded, last in their group
OURS_COL = ">{\\columncolor{teal!15}}c"  # the same shading for a column of a column-wise table

# Captions: the claim, what is shown, and every marker explained.
CAP_RETRPPI = (
    "\\caption{\\textbf{On four text retrieval conditions, the budget-coupled top-$B$ "
    "interval restores precision@$B$ coverage from $0\\%$ to $@LO@$--$@HI@\\%$.} Coverage (\\%) of "
    "the true "
    "precision@$B$ of the MIPS-retrieved top-$B$ set, per condition and budget $B$, "
    "with a $50$-row gold anchor drawn from the retrieved set. MIPS surfaces "
    "embedding-similar rows the oracle then over-labels (goemotions/grief: oracle "
    "precision@128 $0.83$ vs.\\ true $0.15$). The naive row is the oracle-only "
    "precision@$B$ interval pooled over the four conditions, shown for reference; shaded "
    "rows are the estimator this work contributes. With the benchmark's known positive "
    "count $c^\\star$ the same interval propagates to capped recall@$B$ "
    "($\\mathrm{TP}/\\min(B,c^\\star)$) and $F_1$@$B$, linear in precision@$B$ given "
    "$c^\\star$ and so equal to it in coverage; on $13$ of the $16$ cells $c^\\star{>}B$, so "
    "both coincide with precision@$B$ (goemot/grief, $c^\\star{=}77$, is the exception at "
    "$B{\\ge}128$); in deployment $c^\\star$ is itself a count-PPI estimand "
    "(Prop.~\\ref{prop:fpc}).}"
)
CAP_CONVENTION = (
    "\\caption{\\textbf{Part of the oracle--label gap is convention ambiguity, and the rest "
    "is directional model error.} Coverage (\\%) of the gold "
    "count on Civil Comments by the naive oracle-only interval and by PPI++ with a $100$-row "
    "anchor over $300$ draws (shaded, a calibrated baseline of Section~\\ref{sec:debias}), on the whole "
    "balanced pool and on the human-\\emph{agree} (true-error) subset, i.e., rows whose rater "
    "fraction has entropy below $0.3$ bits. On the agreed subset the naive interval recovers "
    "in $@REC@$ of the $@ALL@$ cells (e.g., Opus on toxic) and covers $0\\%$ in the other "
    "$@MISS@$ (e.g., Opus on threat, $95\\%$ accurate there). That subset has "
    "$@NLO@$--$@NHI@$ rows and only $@TLO@$--$@THI@$ positives, a rare-event setting in which "
    "PPI++ covers $@LO@$--$@HI@\\%$ and the WSR interval at least $@WLO@\\%$.}"
)
CAP_FRONTIER = (
    "\\caption{\\textbf{The rare-event frontier: on these predicates, budget-capped retrieval "
    "reaches usable signal only from ${\\sim}2\\%$ prevalence.} Retrieval "
    "$F_1$@256 of "
    "UQE (online learning) and MIPS (maximum-inner-product embedding search) vs.\\ the "
    "ground-truth corpus prevalence (prev.). \\textbf{Bold} marks the higher $F_1$ in a "
    "row when it reaches usable signal ($F_1\\geq0.4$). Below ${\\sim}2\\%$ UQE keeps "
    "nonzero $F_1$ down to ${\\sim}0.2\\%$, where uniform sampling collapses "
    "(Table~\\ref{tab:retrieval}), but on these predicates neither engine reaches usable signal "
    "(easier predicates in Table~\\ref{tab:retrieval} are retrieved at $0.55$--$1.4\\%$).}"
)

RETRPPI_CONDS = [
    ("civil_comments/toxic", "civil/toxic"),
    ("civil_comments/threat", "civil/threat"),
    ("goemotions/grief", "goemot/grief"),
    ("amazon/dissatisfied", "amazon/dissatisfied"),
]
BUDGETS = [64, 128, 256, 512]

# Every (condition, oracle) cell of the split study; the oracles are in the column order of
# outputs/tables/oracle_bias.tex.
CONVENTION_CONDS = [("civil_comments_toxic", "toxic"), ("civil_comments_threat", "threat")]
CONVENTION_MODELS = [
    ("gpt-5.4-nano", "nano"),
    ("gpt-5.4-mini", "mini"),
    ("gpt-5.5", "gpt-5.5"),
    ("claude-haiku-4-5", "Haiku"),
    ("claude-sonnet-4-6", "Sonnet"),
    ("claude-opus-4-8", "Opus"),
]

# The withdrawn predicate massive/cooking (mosaic.conditions.WITHDRAWN) is not listed.
FRONTIER_CONDS = [
    ("goemotions/grief", "goemotions/grief"),
    ("civil_comments/threat", "civil/threat"),
    ("civil_comments/severe", "civil/severe"),
    ("goemotions/fear", "goemotions/fear"),
    ("massive/audio_volume", "massive/audio\\_volume"),
    ("civil_comments/toxic", "civil/toxic"),
]


def table_retrppi():
    seen = {}
    for line in (config.RESULTS_DIR / "retrieval_ppi.jsonl").read_text().splitlines():
        r = json.loads(line)
        seen[(r["condition"], r["B"])] = r
    covs = {k: round(v["ppi_cov"] * 100) for k, v in seen.items()}
    npos = {k: v["n_pos_in_topB"] for k, v in seen.items()}
    has_w = all("ppi_mean_width" in v for v in seen.values())
    if not has_w:
        print("retrppi: no ppi_mean_width in retrieval_ppi.jsonl -> width rows omitted")
    # A near-degenerate condition, with (almost) no true positives in any top-B, gets a dagger.
    sparse = [c for c, _ in RETRPPI_CONDS if max(npos[(c, b)] for b in BUDGETS) < 10]
    note = ""
    if sparse:
        lo = min(npos[(sparse[0], b)] for b in BUDGETS)
        hi = max(npos[(sparse[0], b)] for b in BUDGETS)
        disp = dict(RETRPPI_CONDS)[sparse[0]]
        note = (
            f" $^\\dagger${disp} holds only ${lo}$--${hi}$ true positives in the top-$B$, "
            "so any interval that reaches zero covers it almost automatically."
        )
    anchor_share = round(50 / BUDGETS[0] * 100)
    shown = [covs[(c, b)] for c, _ in RETRPPI_CONDS for b in BUDGETS]
    cap = CAP_RETRPPI.replace("@LO@", str(min(shown))).replace("@HI@", str(max(shown)))
    cap = cap[:-1] + (
        f" The \\#positives rows count the true positives in each top-$B$ set; at "
        f"$B{{=}}{BUDGETS[0]}$ the $50$-row anchor is ${anchor_share}\\%$ of the retrieved set."
        + note
        + (
            " The width rows give the mean interval width in precision units (0--1) over the "
            "same anchor draws, budget-coupled (naive); the naive interval is near zero-width on "
            "amazon/dissatisfied because the oracle labels (almost) every retrieved row positive."
            if has_w
            else ""
        )
        + "}"
    )
    # Reference row: the oracle-only precision@B interval, pooled over the four conditions.
    naive = {
        b: round(np.mean([seen[(c, b)]["naive_cov"] for c, _ in RETRPPI_CONDS]) * 100)
        for b in BUDGETS
    }
    ncol = len(BUDGETS) + 1
    L = [
        "% budget-coupled retrieval PPI operator",
        "\\begin{table}[t]",
        "\\centering\\small",
        cap,
        "\\label{tab:retrppi}",
        "\\adjustbox{max width=\\columnwidth}{",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Condition (coverage, \\%)} & "
        + " & ".join([f"$B{{=}}{BUDGETS[0]}$"] + [f"${b}$" for b in BUDGETS[1:]])
        + " \\\\",
        "\\midrule",
        f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Oracle-only interval (for reference)}}}} \\\\",
        "naive, all conditions & " + " & ".join(f"{naive[b]}" for b in BUDGETS) + " \\\\",
        "\\midrule",
        f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Budget-coupled top-$B$ retrieval interval}}}} \\\\",
    ]

    def mark(cond, disp):
        return disp + ("$^\\dagger$" if cond in sparse else "")

    for cond, disp in RETRPPI_CONDS:
        cells = [f"{covs[(cond, b)]}" for b in BUDGETS]
        L.append(f"{OURS} {mark(cond, disp)} & " + " & ".join(cells) + " \\\\")
    L += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{\\#positives in top-$B$}}}} \\\\"]
    for cond, disp in RETRPPI_CONDS:
        L.append(
            f"{mark(cond, disp)} & " + " & ".join(f"{npos[(cond, b)]}" for b in BUDGETS) + " \\\\"
        )
    if has_w:
        L += [
            "\\midrule",
            f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Mean width, budget-coupled (naive)}}}} \\\\",
        ]
        for cond, disp in RETRPPI_CONDS:
            L.append(
                f"{mark(cond, disp)} & "
                + " & ".join(
                    f"{seen[(cond, b)]['ppi_mean_width']:.2f} ({seen[(cond, b)]['naive_mean_width']:.2f})"
                    for b in BUDGETS
                )
                + " \\\\"
            )
    # Label-only baseline from the same 50 anchor rows (run_retrppi_labelonly.py), if computed.
    lo_path = config.RESULTS_DIR / "retrppi_labelonly.json"
    if lo_path.exists():
        lo = {(r["condition"], r["B"]): r for r in json.loads(lo_path.read_text())}
        L += [
            "\\midrule",
            f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Exact label-only interval, same "
            "$50$ labels: coverage (mean width)}} \\\\",
        ]
        for cond, disp in RETRPPI_CONDS:
            L.append(
                f"{mark(cond, disp)} & "
                + " & ".join(
                    f"{round(100 * lo[(cond, b)]['labelonly_cov'])} ({lo[(cond, b)]['labelonly_width']:.2f})"
                    for b in BUDGETS
                )
                + " \\\\"
            )
        n_narrow = sum(
            lo[(c, b)]["labelonly_width"] < seen[(c, b)]["ppi_mean_width"]
            for c, _ in RETRPPI_CONDS
            for b in BUDGETS
        )
        lo_cov = [lo[(c, b)]["labelonly_cov"] for c, _ in RETRPPI_CONDS for b in BUDGETS]
        L[3] = L[3][:-1] + (
            f" The last block is the exact hypergeometric interval from the gold labels of the same "
            f"$50$ anchor rows alone: it covers ${100 * min(lo_cov):.1f}$--${100 * max(lo_cov):.0f}\\%$"
            f" and is narrower than the budget-coupled interval in ${n_narrow}$ of the "
            f"${len(lo_cov)}$ settings, so at these candidate-set sizes the oracle census adds "
            "little beyond the anchor.}"
        )
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return L


def table_convention():
    recs = [
        json.loads(l)
        for l in (config.RESULTS_DIR / "convention_split.jsonl").read_text().splitlines()
    ]
    idx = {(r["condition"], r["model"], r["frame"]): r for r in recs}
    agree = [
        idx[(c, m, "true_error_agree")] for c, _ in CONVENTION_CONDS for m, _ in CONVENTION_MODELS
    ]
    assert len(agree) == len(recs) // 2 and all(r["naive_cov"] in (0.0, 1.0) for r in agree)
    rec = sum(r["naive_cov"] == 1.0 for r in agree)
    opus = {c: idx[(c, "claude-opus-4-8", "true_error_agree")] for c, _ in CONVENTION_CONDS}
    # The two cells the caption names, and the accuracy it quotes.
    assert opus["civil_comments_toxic"]["naive_cov"] == 1.0
    assert opus["civil_comments_threat"]["naive_cov"] == 0.0
    assert round(opus["civil_comments_threat"]["oracle_acc"] * 100) == 95
    cap = (
        CAP_CONVENTION.replace("@REC@", str(rec))
        .replace("@ALL@", str(len(agree)))
        .replace("@MISS@", str(len(agree) - rec))
        .replace("@LO@", f"{min(r['ppi_cov'] for r in agree) * 100:.0f}")
        .replace("@HI@", f"{max(r['ppi_cov'] for r in agree) * 100:.0f}")
        .replace("@NLO@", str(min(r["n"] for r in agree)))
        .replace("@NHI@", str(max(r["n"] for r in agree)))
        .replace("@TLO@", str(min(r["truth"] for r in agree)))
        .replace("@THI@", str(max(r["truth"] for r in agree)))
        .replace("@WLO@", f"{min(r['wsr_cov'] for r in agree) * 100:.1f}".rstrip("0").rstrip("."))
    )
    L = [
        "% convention vs true-error decomposition",
        "\\begin{table}[t]",
        "\\centering\\small",
        cap,
        "\\label{tab:convention}",
        f"\\begin{{tabular}}{{ll c{OURS_COL} c{OURS_COL}}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{\\textbf{whole pool}} & "
        "\\multicolumn{2}{c}{\\textbf{raters agree}} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
        "\\textbf{Cond.} & \\textbf{Oracle} & \\textbf{naive} & \\textbf{PPI++} & "
        "\\textbf{naive} & \\textbf{PPI++} \\\\",
    ]
    for cond, dc in CONVENTION_CONDS:
        L.append("\\midrule")
        for model, dm in CONVENTION_MODELS:
            w, a = idx[(cond, model, "whole")], idx[(cond, model, "true_error_agree")]
            L.append(
                f"{dc} & {dm} & {w['naive_cov'] * 100:.0f}\\% & {w['ppi_cov'] * 100:.0f}\\% & "
                f"{a['naive_cov'] * 100:.0f}\\% & {a['ppi_cov'] * 100:.0f}\\% \\\\"
            )
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return L


def table_frontier():
    prev_meas = json.loads((config.RESULTS_DIR / "retr_prevalence.json").read_text())
    seen = {}
    for line in (config.RESULTS_DIR / "retrieval.jsonl").read_text().splitlines():
        r = json.loads(line)
        seen[(r["condition"], r["method"], r.get("budget"), r.get("trial"))] = r
    retr = list(seen.values())

    def f1(cond, method):
        v = [
            r["f1"]
            for r in retr
            if r["condition"] == cond and r["method"] == method and r["budget"] == 256
        ]
        return float(np.mean(v))

    L = [
        "% rare-event frontier (retrieval F1 vs prevalence)",
        "\\begin{table}[t]",
        "\\centering\\small",
        CAP_FRONTIER,
        "\\label{tab:frontier}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{Condition} & \\textbf{prev.} & \\textbf{UQE} & \\textbf{MIPS} \\\\",
        "\\midrule",
    ]
    for cond, disp in FRONTIER_CONDS:
        occ = prev_meas[cond] * 100  # measured prevalence, as in retrieval.tex
        prev = f"{occ:.3f}\\%" if occ < 0.1 else f"{occ:.2f}\\%" if occ < 1 else f"{occ:.1f}\\%"
        u, m = f1(cond, "uqe"), f1(cond, "mips")
        # Bold marks the higher F1 in the row, only where it reaches usable signal (F1 >= 0.4).
        uc = f"\\textbf{{{u:.2f}}}" if (u > m and u >= 0.4) else f"{u:.2f}"
        mc = f"\\textbf{{{m:.2f}}}" if (m > u and m >= 0.4) else f"{m:.2f}"
        L.append(f"{disp} & {prev} & {uc} & {mc} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return L


HEADER = "% Generated by experiments/make_retrieval_convention_tables.py; do not edit by hand."
TABLES = {"retrppi": table_retrppi, "convention": table_convention, "frontier": table_frontier}


def main():
    for name, fn in TABLES.items():
        (TBL / f"{name}.tex").write_text("\n".join([HEADER] + fn() + [""]))
        print(f"wrote {TBL / f'{name}.tex'}")


if __name__ == "__main__":
    main()
