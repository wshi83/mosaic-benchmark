"""Shared helpers for the engine tables with dispersion.

The tables are outputs/tables/retrieval.tex (budget-capped retrieval F1) and
outputs/tables/sixmethod.tex (uncorrected aggregation error). last_wins keeps the last
record of a cell that was run more than once, bold_winner is the row-level bold rule, and
fmt_cell formats the mean and the standard deviation of a cell.
"""

import statistics

from mosaic.stats import paired_bootstrap_test


def last_wins(records, key):
    """Return the records with only the last one kept for every key.

    The per-trial jsonl logs are append-only, so a re-run of a (condition, method, budget,
    trial) cell appends a second record; the last one is the run that stands (the same
    convention as make_retrieval_convention_tables.table_frontier).
    """
    seen = {}
    for r in records:
        seen[key(r)] = r
    return list(seen.values())


def bold_winner(cells, better="max"):
    """Return the method to bold in one table row, or None.

    The row best (the maximum or minimum of the trial means) is bolded only when the 95%
    paired-bootstrap interval of its mean advantage over the runner-up excludes zero
    (mosaic.stats.paired_bootstrap_test, 10^4 resamples, seed 0), pairing by trial id. A
    single-run best is never bolded (nothing to resample); a single-run runner-up (the
    deterministic MIPS) enters as a constant. With three trials the interval excludes zero
    only if the best leads in all three.

    Args:
        cells: {method: {trial: value}} for one row.
        better: "max" if the largest mean is the best, otherwise the smallest is.
    """
    means = {m: statistics.mean(v.values()) for m, v in cells.items() if v}
    if len(means) < 2:
        return None
    order = sorted(means, key=means.get, reverse=(better == "max"))
    win, run = order[0], order[1]
    if len(cells[win]) < 2:
        return None
    if len(cells[run]) == 1:  # deterministic single run -> constant
        const = next(iter(cells[run].values()))
        a = list(cells[win].values())
        b = [const] * len(a)
    else:
        common = sorted(set(cells[win]) & set(cells[run]))
        if len(common) < 2:
            return None
        a = [cells[win][t] for t in common]
        b = [cells[run][t] for t in common]
    res = paired_bootstrap_test(a, b) if better == "max" else paired_bootstrap_test(b, a)
    return win if res["ci_lo"] > 0 else None


def fmt_cell(values, nd, bold=False, scale=1.0):
    """Format a cell as the mean, followed by +- SD in scriptsize when there are several trials.

    Args:
        values: Per-trial values of the cell.
        nd: Number of decimals.
        bold: Whether to set the mean in bold.
        scale: Factor applied to the values before formatting.
    """
    vals = [v * scale for v in values]
    m = f"{statistics.mean(vals):.{nd}f}"
    if bold:
        m = rf"\textbf{{{m}}}"
    if len(vals) > 1:
        m += rf"{{\scriptsize$\pm${statistics.stdev(vals):.{nd}f}}}"
    return m
