"""Generate the restore table: coverage with and without a gold anchor.

Writes outputs/tables/restore.tex from the result files named below.

Left block (estimators at the n=100 anchor, mean over the 61 (condition, model) cells):
  naive / PPI++ coverage + rel.err  <- results/debias.jsonl
  oracle-relative tolerance band    <- results/guarantee_gap.jsonl (analytic coverage of
                                       the symmetric eps=5% band on the oracle count, read as
                                       a ground-truth guarantee)
  classical (anchor-only) coverage  <- results/efficiency.jsonl
  WSR coverage                      <- results/wsr_buckets.jsonl (pooled over the
                                       prevalence buckets, cell-weighted); its endpoints are
                                       the affine image of the betting confidence sequence,
                                       not centered on a point estimate, so it has no rel.err;
                                       its per-cell minimum (the 200-draw run) is read from
                                       results/cell_coverage.json.
  The naive interval is a fixed function of the oracle census, so its coverage is the
  share of cells it covers. PPI++/WSR shading is confined to the left block.
Right block (PPI++ anchor-size sweep 25/50/100/200) <- results/debias.jsonl.
  Each anchor-n mean is taken over the cells with n < N only: a cell whose anchor is
  the whole pool (n >= N; the two 200-row video pools at n=200) is a full census with a
  zero-width, always-covering interval and would inflate the per-n coverage. The caption
  names this restriction; the number of cells included at each n is printed.

Usage:
    python -m experiments.make_restore_table
"""

import itertools
import json

import numpy as np

from mosaic import config

OUT = config.TABLES_DIR / "restore.tex"

# Caption: the claim, what is shown, and every row and marker explained. At generation time
# the per-cell WSR minimum is filled in, a scoping clause (cells with n < N) is appended and
# the tabular rows are computed.
CAPTION = (
    "\\caption{\\textbf{A 100-row gold anchor restores coverage.} Left: coverage of the true "
    "count and relative error at a $100$-row anchor, averaged over the $61$ cells; the tolerance "
    "band is an oracle-relative $\\epsilon{=}5\\%$ band read as a ground-truth guarantee, and "
    "WSR (Prop.~\\ref{prop:wsr}) covers at least {wsr_min} on every cell. Right: PPI++ "
    "(Prop.~\\ref{prop:fpc}) as the anchor grows"
)

ANCHORS = ["25", "50", "100", "200"]


def main():
    deb = [json.loads(l) for l in (config.RESULTS_DIR / "debias.jsonl").read_text().splitlines()]
    eff = [
        json.loads(l) for l in (config.RESULTS_DIR / "efficiency.jsonl").read_text().splitlines()
    ]
    wsr = [
        json.loads(l) for l in (config.RESULTS_DIR / "wsr_buckets.jsonl").read_text().splitlines()
    ]
    gap = [
        json.loads(l) for l in (config.RESULTS_DIR / "guarantee_gap.jsonl").read_text().splitlines()
    ]
    cert_cov = next(r["gold_coverage"] for r in gap if "gold_coverage" in r)

    naive_cov = np.mean([r["naive_coverage"] for r in deb])
    naive_rel = np.mean([r["naive_rel_err"] for r in deb])
    classical_cov = np.mean([r["classical_cov"] for r in eff])
    # Anchor sweep: census cells (n >= N) are excluded from each per-n mean.
    incl = {n: [r for r in deb if int(n) < r["N"]] for n in ANCHORS}
    ppi = {
        n: (
            np.mean([r["ppi"][n]["coverage"] for r in incl[n]]),
            np.mean([r["ppi"][n]["mean_rel_err"] for r in incl[n]]),
        )
        for n in ANCHORS
    }
    for n in ANCHORS:
        print(
            f"  n={n}: {len(incl[n])} cells (n<N), cov={ppi[n][0]:.4f} "
            f"rel_err={ppi[n][1]:.4f} "
            f"width={np.mean([r['ppi'][n]['mean_width'] for r in incl[n]]):.2f}"
        )
    scope = (
        " (cells with $n<N$). WSR is an interval without a point estimate, hence without a "
        "relative error. Shading marks the anchor-calibrated estimators.}"
    )
    cc = json.loads((config.RESULTS_DIR / "cell_coverage.json").read_text())
    wsr_min = cc["cross_table"]["replay_n100"]["wsr_restore_200draws"]["min"]
    caption = CAPTION.replace("{wsr_min}", f"${wsr_min * 100:.1f}\\%$") + scope
    n_cells = sum(r["n_cells"] for r in wsr)
    wsr_cov = sum(r["wsr_cov"] * r["n_cells"] for r in wsr) / n_cells

    # Left-block estimator rows, paired with the right-block anchor sweep: the reference rows
    # (naive, tolerance band) first, the anchor-only baseline next, the anchor-calibrated
    # estimators (PPI++, WSR) last.
    left = [
        ("naive (oracle only)", f"{naive_cov * 100:.0f}\\%", f"{naive_rel * 100:.0f}\\%"),
        ("tolerance band ($\\epsilon{=}5\\%$)", f"{cert_cov * 100:.0f}\\%", "--"),
        ("classical (anchor only)", f"{classical_cov * 100:.0f}\\%", "--"),
        ("PPI++", f"{ppi['100'][0] * 100:.0f}\\%", f"{ppi['100'][1] * 100:.1f}\\%"),
        ("WSR (anytime-valid)", f"{wsr_cov * 100:.0f}\\%", "--"),
    ]
    right = [(n, f"{ppi[n][0] * 100:.0f}\\%", f"{ppi[n][1] * 100:.1f}\\%") for n in ANCHORS]

    L = [
        "% Generated by experiments/make_restore_table.py; do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        caption,
        "\\label{tab:restore}",
        "\\adjustbox{max width=\\columnwidth}{",
        "\\begin{tabular}{lcc@{\\hskip 2em}ccc}",
        "\\toprule",
        "\\multicolumn{3}{c}{\\textbf{Estimators at anchor $n{=}100$}} & "
        "\\multicolumn{3}{c}{\\textbf{PPI++ vs.\\ anchor size $n$}} \\\\",
        "\\cmidrule(lr){1-3}\\cmidrule(lr){4-6}",
        "\\textbf{Estimator} & \\textbf{cov.} & \\textbf{rel.err} & "
        "$\\boldsymbol{n}$ & \\textbf{cov.} & \\textbf{rel.err} \\\\",
        "\\midrule",
    ]
    blank = ("", "", "")
    for (name, cov, rel), (n, rcov, rrel) in itertools.zip_longest(left, right, fillvalue=blank):
        if name.startswith(("PPI++", "WSR")):
            name, cov, rel = (f"\\cellcolor{{teal!15}}{x}" for x in (name, cov, rel))
        L.append(f"{name} & {cov} & {rel} & {n} & {rcov} & {rrel} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
