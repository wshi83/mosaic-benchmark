"""Generate the deployment figure: sampled pools, decisions, and retrieval.

Reads results/sampledpool.jsonl, results/decision.jsonl and results/retrieval_ppi.jsonl and
writes outputs/figures/deployment.pdf. The style is that of experiments/figstyle.py (LaTeX
type, exact text width, ink labels, no legend where a direct label fits).

(a) Two-phase sampled-pool estimator: PPI++ gold-count coverage (top) and the interval
    width relative to the full oracle census (bottom) vs. the oracle-labeled fraction m/N
    of the pool, for 50- and 100-row gold anchors (lighter circles on a dashed line, and
    full-color circles on a solid line). Mirrors make_sampledpool_table.py (per-cell width
    ratio vs. the census m=N width at the same anchor; the m/N=10% point exists only on the
    five N>=2K native-prevalence pools, so it is shaded and drawn unconnected).
(b) Decision payoff: accuracy of the analyst's call "is the true count above c0?" vs. the
    gold anchor size n for the naive oracle, the classical anchor-only, and the PPI++
    estimator, averaged over the 61 cells, each line labeled directly. Mirrors
    make_decision_table.py.
(c) Budget-coupled retrieval PPI operator: coverage of the precision@B interval vs. the
    retrieval budget B, naive vs. PPI-corrected (50-row anchor of the retrieved set), mean
    and min-max range over the four retrieval conditions. The naive interval covers 0% and
    the corrected one 92-100%, so the y axis is broken between them (the break is marked)
    and the corrected band is readable against the 95% guide. Mirrors
    make_retrieval_convention_tables.table_retrppi (dedup by (condition, B), keep last
    record).

Usage:
    python -m experiments.make_deployment_figure
"""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from experiments import figstyle as fs
from mosaic import config

FIG = config.FIGURES_DIR / "deployment.pdf"

M_FRACS = [0.10, 0.25, 0.50, 1.00]  # oracle-labeled fraction m/N (rows of sampledpool.tex)
ANCHORS = [50, 100]  # gold anchor sizes in the sampled-pool sweep
NS = [25, 50, 100, 200]  # anchor sizes in the decision sweep (columns of decision.tex)
BUDGETS = [64, 128, 256, 512]  # retrieval budgets B (columns of retrppi.tex)
HEIGHT = 2.23  # inches; the figure must not grow taller
PANEL_W = [1.0, 1.0, 1.03]  # axes width ratios of (a), (b), (c)
# One grid of three rows: (a) stacks coverage (row 0) on width (rows 1-2); (c) breaks its y
# axis between the corrected interval (rows 0-1) and the naive one (row 2); (b) spans all.
ROW_H = [66.0, 20.0, 22.0]
C_TOP, C_BOT = (88.8, 102.4), -0.7  # (c): y range above the break; floor of the piece below
TEAL = fs.ROLE["ppipp"][1]
# Anchor size -> (legend label, line style, color, marker): both series are PPI++ (teal
# circles); the 50-row anchor is the lighter teal on a dashed line, drawn a little larger so
# that it still shows around the darker circle where the two series coincide (both ratios
# are 1 at m = N).
ANCHOR_STYLE = {
    50: (
        "50-row anchor",
        "--",
        fs.tint(TEAL, 0.55),
        dict(marker="o", markersize=fs.MS + 1.2, **fs.RING),
    ),
    100: ("100-row anchor", "-", TEAL, dict(marker="o", **fs.RING)),
}


def load_sampledpool():
    """Load the sampled-pool means per (m_frac, n); mirrors make_sampledpool_table.main.

    A cell enters a mean only if it has both this m_frac and the m=N census.

    Returns:
        A dict (m_frac, n) -> (coverage %, mean width, mean width / census width, number of
        cells), and the number of replicates.
    """
    recs = [
        json.loads(l) for l in (config.RESULTS_DIR / "sampledpool.jsonl").read_text().splitlines()
    ]
    reps = recs[0]["reps"]
    by_cell = defaultdict(dict)
    for r in recs:
        by_cell[(r["condition"], r["model"], r["n"])][r["m_frac"]] = r
    out = {}
    for mf in M_FRACS:
        for n in ANCHORS:
            cells = [v for k, v in by_cell.items() if k[2] == n and mf in v and 1.00 in v]
            cov = 100 * np.mean([c[mf]["cov"] for c in cells])
            wid = np.mean([c[mf]["width"] for c in cells])
            ratio = np.mean([c[mf]["width"] / c[1.00]["width"] for c in cells])
            out[(mf, n)] = (cov, wid, ratio, len(cells))
    return out, reps


def load_decision():
    """Return the decision accuracy in % per (method, n); mirrors make_decision_table.main."""
    recs = [json.loads(l) for l in (config.RESULTS_DIR / "decision.jsonl").read_text().splitlines()]
    return {(r["method"], r["n"]): 100 * r["decision_acc"] for r in recs}


def load_retrppi():
    """Return the retrieval-PPI record per (condition, B), keeping the last one of each key.

    Mirrors make_retrieval_convention_tables.table_retrppi.
    """
    seen = {}
    for line in (config.RESULTS_DIR / "retrieval_ppi.jsonl").read_text().splitlines():
        r = json.loads(line)
        seen[(r["condition"], r["B"])] = r
    return seen


def log2_axis(ax, ticks, fmt=str, pad=(1.25, 1.25)):
    """Set a log-2 x axis with plain-number major ticks at exactly `ticks` and no minor ticks.

    Args:
        ax: Axes to set up.
        ticks: Tick positions, in ascending order.
        fmt: Function that formats a tick position as its label.
        pad: Factors by which the view extends below the first tick and above the last one.
    """
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt(t) for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(ticks[0] / pad[0], ticks[-1] * pad[1])


def naive_level(ax, y, gap=4.5):
    """Label a flat naive series `gap` points above its line and markers.

    The label follows the one that fs.level gives the naive level in the other figures (same
    wording, ink, and right alignment).
    """
    ax.annotate(
        f"{fs.ROLE['naive'][0]}: {y:.0f}\\%",
        (0.985, y),
        (0, gap),
        xycoords=ax.get_yaxis_transform(),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=fs.SMALL,
        color=fs.INK2,
    )


def main():
    fs.setup()
    sp, reps = load_sampledpool()
    acc = load_decision()
    rp = load_retrppi()
    ink = dict(textcoords="offset points", fontsize=fs.SMALL, color=fs.INK)
    ink2 = {**ink, "color": fs.INK2}

    # One grid, so the three panels share a title line and a baseline.
    fig = plt.figure(figsize=(fs.FULL_W, HEIGHT), layout="constrained")
    gs = fig.add_gridspec(3, 3, width_ratios=PANEL_W, height_ratios=ROW_H, wspace=0.07, hspace=0.07)
    axA1 = fig.add_subplot(gs[0, 0])
    axA2 = fig.add_subplot(gs[1:, 0], sharex=axA1)
    axB = fig.add_subplot(gs[:, 1])
    axC = fig.add_subplot(gs[:2, 2])
    axC0 = fig.add_subplot(gs[2, 2], sharex=axC)  # (c) below the break: the naive 0%

    # (a) Two-phase sampled pool: coverage (top) and width vs census (bottom).
    xs = [100 * mf for mf in M_FRACS]
    for n in ANCHORS:
        _, ls, col, marker = ANCHOR_STYLE[n]
        # The 10% point comes from a different pool set (the five N>=2K pools), so it is
        # drawn as an unconnected marker; the line joins only the all-cells 25-100% points.
        for ax, j in ((axA1, 0), (axA2, 2)):
            ys = [sp[(mf, n)][j] for mf in M_FRACS]
            ax.plot(xs[1:], ys[1:], color=col, linestyle=ls, zorder=3)
            ax.plot(xs, ys, color=col, linestyle="none", zorder=3 + n / 1000, **marker)
    band_hi = 16  # between the 10% and 25% ticks
    for ax in (axA1, axA2):
        log2_axis(ax, xs, fmt=lambda t: f"{t:.0f}\\%")
        fs.band(ax, xs[0] / 1.25, band_hi)  # 10% is the 5 large pools
    axA1.set_ylim(90, 96.6)
    axA1.set_yticks([90, 92, 94, 96])
    fs.nominal(axA1, dy=0.14)
    axA1.set_ylabel("gold-count\ncoverage (\\%)", linespacing=0.95)
    axA1.tick_params(axis="x", labelbottom=False, length=0)
    fs.legend(
        axA1,
        handles=[
            fs.handle(None, lab, color=col, linestyle=ls, **marker)
            for lab, ls, col, marker in (ANCHOR_STYLE[n] for n in ANCHORS)
        ],
        loc="lower right",
        handlelength=2.8,
    )
    titles = [fs.panel_title(axA1, "(a) A sampled pool keeps coverage")]
    axA2.set_ylim(0.955, 1.345)
    n10 = sp[(0.10, ANCHORS[0])][3]
    axA2.text(
        np.sqrt(xs[0] / 1.25 * band_hi),
        1.33,
        f"{n10} pools\n$N\\,{{\\geq}}\\,2$K",
        ha="center",
        va="top",
        fontsize=fs.SMALL,
        color=fs.INK2,
        linespacing=1.0,
        bbox=fs.BACK_BAND,
    )
    fs.nominal(axA2, y=1.0, label="census", x=0.275, ha="left", dy=0.012)
    axA2.set_yticks([1.0, 1.1, 1.2, 1.3])
    axA2.set_yticklabels(["1.0", "1.1", "1.2", "1.3"])
    axA2.yaxis.get_major_ticks()[0].gridline.set_visible(False)  # the census guide is there
    axA2.set_ylabel("width relative\nto the census", linespacing=0.95)
    axA2.set_xlabel("oracle-labeled fraction $m/N$")
    fig.align_ylabels([axA1, axA2])

    # (b) Decision payoff vs anchor size.
    for m in ("naive", "classical", "ppipp"):
        axB.plot(NS, [acc[(m, n)] for n in NS], **fs.style(m, with_label=False), zorder=3)
    log2_axis(axB, NS, pad=(1.8, 1.25))  # room at the left for the gap label
    axB.set_ylim(60, 100.5)
    axB.set_yticks(range(60, 101, 10))
    axB.set_ylabel(r"decision accuracy (\%)")
    axB.set_xlabel("gold anchor size $n$")
    # Direct labels beside the lines: full ink for PPI++, secondary ink for the baselines.
    fs.callout(
        axB,
        fs.ROLE["ppipp"][0],
        (NS[1], acc[("ppipp", NS[1])]),
        (-9, 12),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=fs.INK,
    )
    fs.callout(
        axB,
        fs.ROLE["classical"][0],
        (NS[1], acc[("classical", NS[1])]),
        (3, -9),
        textcoords="offset points",
        ha="left",
        va="top",
    )
    assert np.ptp([acc[("naive", n)] for n in NS]) < 1e-9, "the naive label states one accuracy"
    naive_level(axB, acc[("naive", NS[0])])
    # The gain over the classical estimator at the smallest anchor.
    lo25, hi25 = acc[("classical", NS[0])], acc[("ppipp", NS[0])]
    gap25 = hi25 - lo25
    axB.plot([NS[0]] * 2, [lo25, hi25], color=fs.MUTED, lw=fs.LW_LEADER + 0.2, zorder=2)
    axB.annotate(
        f"+{gap25:.0f} pt", (NS[0], (lo25 + hi25) / 2), (-4.5, 0), ha="right", va="center", **ink
    )
    titles.append(fs.panel_title(axB, "(b) A gold anchor improves decisions"))

    # (c) Budget-coupled retrieval PPI: coverage of the precision@B interval.
    conds = sorted({k[0] for k in rp})
    ppi = np.array([[100 * rp[(c, b)]["ppi_cov"] for c in conds] for b in BUDGETS])
    naive = np.array([[100 * rp[(c, b)]["naive_cov"] for c in conds] for b in BUDGETS])
    axC.fill_between(BUDGETS, ppi.min(1), ppi.max(1), color=fs.tint(TEAL, 0.28), lw=0, zorder=2)
    axC.plot(BUDGETS, ppi.mean(1), **fs.style("ppipp", with_label=False), zorder=3)
    axC0.plot(BUDGETS, naive.mean(1), **fs.style("naive", with_label=False), zorder=3)
    for ax in (axC, axC0):
        log2_axis(ax, BUDGETS)
    # The naive interval sits at 0% and the corrected one at 92-100%: break the y axis in between.
    assert naive.max() < C_TOP[0] < ppi.min(), "the y-axis break must separate the two series"
    fs.broken_y(axC, axC0)
    for ax in (axC, axC0):
        ax.lines[-1].set_in_layout(False)  # the break slashes must not widen the gap
    axC.set_ylim(*C_TOP)
    axC.set_yticks([90, 95, 100])
    axC.yaxis.get_major_ticks()[1].gridline.set_visible(False)  # the nominal guide is there
    axC0.set_yticks([0])
    fs.nominal(axC, x=0.015, ha="left", va="top")
    ylabel = axC.set_ylabel(r"coverage of precision@$B$ (\%)")
    axC0.set_xlabel("retrieval budget $B$")
    axC.annotate(
        "budget-coupled PPI (mean, min--max)",
        (BUDGETS[0], ppi.max()),
        (-2.5, 5),
        ha="left",
        va="bottom",
        **ink,
    )
    assert np.ptp(naive) == 0, "the naive label states one coverage for every budget"
    lo_b = BUDGETS[int(np.argmin(ppi.min(1)))]
    axC.annotate(
        f"worst cell {ppi.min():.0f}\\% ($B$ = {lo_b})",
        (lo_b, ppi.min()),
        (0, -3),
        ha="center",
        va="top",
        **ink2,
    )
    titles.append(fs.panel_title(axC, "(c) Budget coupling restores coverage"))

    # The layout is final after this draw: freeze it, then give the two pieces of (c) one
    # scale (same points per unit) and one y label centered on both.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    top, bot = axC.get_window_extent(), axC0.get_window_extent()
    axC0.set_ylim(C_BOT, C_BOT + bot.height * (C_TOP[1] - C_TOP[0]) / top.height)
    naive_level(axC0, naive.mean())
    x_lab = (ylabel.get_window_extent().x1 - top.x0) / top.width
    axC.yaxis.set_label_coords(x_lab, ((top.y1 + bot.y0) / 2 - top.y0) / top.height)

    # Every title is one line that ends inside its own panel.
    for ax, title in zip((axA1, axB, axC), titles):
        over = title.get_window_extent().x1 - ax.get_window_extent().x1
        assert over <= 0, f"panel title {title.get_text()!r} overruns its panel by {over:.1f} px"

    fs.save(fig, FIG)
    print(f"wrote {FIG}  (sampled-pool reps={reps})")
    for mf in M_FRACS:
        for n in ANCHORS:
            cov, wid, ratio, k = sp[(mf, n)]
            print(
                f"  (a) m/N={mf:.2f} n={n:3d} cells={k:2d} cov={cov:.1f}% width={wid:.0f} "
                f"ratio={ratio:.2f}x"
            )
    for m in ("naive", "classical", "ppipp"):
        print(f"  (b) {m:9s} " + " ".join(f"n={n}:{acc[(m, n)]:.1f}%" for n in NS))
    for i, b in enumerate(BUDGETS):
        print(
            f"  (c) B={b:3d} ppi mean={ppi[i].mean():.1f}% min={ppi[i].min():.1f}% "
            f"max={ppi[i].max():.1f}% naive mean={naive[i].mean():.1f}%"
        )
    return {"sampledpool": sp, "decision": acc, "retrppi": {"ppi": ppi, "naive": naive}}


if __name__ == "__main__":
    main()
