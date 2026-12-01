"""Generate the example figure: one query, two kinds of answer.

Reads results/engine_anchor.jsonl (written by run_engine_anchor.py) and writes
outputs/figures/example.pdf.

The figure shows the count query "how many of these N images show a bird?" on the
native-prevalence iNaturalist pool, answered by the UQE engine at three oracle budgets B and
by the same B = 512 sample with a 100-row gold anchor nested in it. Each row is the mean 95%
interval over the stored runs (center = mean estimate, length = mean width). The badge on the
right is a check mark when at least 90% of the runs cover the true count and a cross
otherwise, with the share printed next to it. The figure is one column wide and keeps a fixed
240 x 109 pt box.

Usage:
    python -m experiments.make_example_figure
"""

import json

from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from experiments import figstyle as fs
from mosaic import config

FIG = config.FIGURES_DIR / "example.pdf"
COND = "inat/bird"
BUDGETS = (128, 256, 512)
ANCHOR_N, ANCHOR_B = 100, 512
H = 1.52  # fixed figure height in inches


def load():
    rows = [json.loads(l) for l in open(config.RESULTS_DIR / "engine_anchor.jsonl")]
    pool = next(r for r in rows if r["kind"] == "pool" and r["condition"] == COND)
    eng = {r["B"]: r["uqe_boot"] for r in rows if r["kind"] == "engine" and r["condition"] == COND}
    anc = next(
        r["strat2p"]
        for r in rows
        if r["kind"] == "anchor"
        and r["condition"] == COND
        and r["n"] == ANCHOR_N
        and r["B"] == ANCHOR_B
    )
    return pool, eng, anc


def main():
    fs.setup()
    pool, eng, anc = load()
    truth, N = pool["truth"], pool["N"]
    oracle = truth + pool["oracle_bias"] * N
    orange, teal = fs.ROLE["engine"][1], fs.ROLE["ppipp"][1]
    rows = [(f"{b} oracle calls", eng[b], orange, fs.ROLE["engine"][2]) for b in BUDGETS]
    rows.append((f"+ {ANCHOR_N} gold labels", anc, teal, fs.ROLE["ppipp"][2]))
    ys = [3.0, 2.0, 1.0, -0.25]

    W_PT, H_PT = fs.COL_W * 72, H * 72
    fig, ax = fs.figure("col", height=H, layout=None)
    # Axes box in points: room for the row labels on the left, the coverage badges on the
    # right, the query banner on top, and the count axis below.
    L, R, B, T = 76.0, 196.0, 25.0, 83.0
    ax.set_position([L / W_PT, B / H_PT, (R - L) / W_PT, (T - B) / H_PT])

    # The query, as an analyst would pose it.
    banner = FancyBboxPatch(
        (1.2 / W_PT, 92.0 / H_PT),
        (W_PT - 2.4) / W_PT,
        15.5 / H_PT,
        boxstyle="round,pad=0,rounding_size=0.018",
        transform=fig.transFigure,
        facecolor="#F3F3F3",
        edgecolor="#D4D4D4",
        linewidth=0.8,
    )
    fig.patches.append(banner)
    fig.text(
        6.0 / W_PT,
        99.75 / H_PT,
        r"\textbf{Query:}\enspace\texttt{SELECT COUNT(*) FROM photos WHERE "
        r"LLM(\textquotesingle{}a bird?\textquotesingle)}",
        ha="left",
        va="center",
        fontsize=fs.SMALL,
        color=fs.INK,
    )

    # The count axis.
    lo = min(r[1]["mean_est"] - r[1]["width"] / 2 for r in rows)
    hi = max(r[1]["mean_est"] + r[1]["width"] / 2 for r in rows)
    pad = 0.05 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.95, 3.6)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_yticks(ys, [r[0] for r in rows])
    for t in ax.get_yticklabels():
        t.set_color(fs.INK)
    ax.set_xticks([t for t in range(100, 1001, 100) if lo - pad <= t <= hi + pad])
    ax.set_xlabel(f"estimated number of bird photos among {N:,}".replace(",", "{,}"), labelpad=2)

    # The two reference counts: the truth (ink) and the oracle's own count (orange, dotted).
    ax.axvline(truth, color=fs.INK, lw=fs.LW_REF, zorder=1.4, ymax=0.93, solid_capstyle="butt")
    ax.axvline(oracle, color=orange, lw=fs.LW_GUIDE + 0.2, ls=fs.DOT, zorder=1.4, ymax=0.93)
    top = dict(
        xycoords=("data", "axes fraction"),
        textcoords="offset points",
        va="bottom",
        fontsize=fs.SMALL,
    )
    ax.annotate(
        f"\\textbf{{true count {truth}}}", (truth, 0.93), (-3, 0.5), ha="right", color=fs.INK, **top
    )
    ax.annotate(
        f"oracle's count {oracle:.0f}", (oracle, 0.93), (0, 0.5), ha="center", color=fs.INK2, **top
    )
    # Oracle-only rows above, the gold-anchored row below a hairline.
    ax.axhline((ys[2] + ys[3]) / 2, color=fs.GRID, lw=0.8, zorder=1)

    # The intervals.
    for (lab, st, col, mk), y in zip(rows, ys):
        c, w = st["mean_est"], st["width"]
        ax.plot(
            [c - w / 2, c + w / 2],
            [y, y],
            color=fs.fill(col),
            lw=5.0,
            solid_capstyle="round",
            zorder=3,
        )
        ax.plot(
            [c],
            [y],
            marker=mk,
            color=col,
            markersize=fs.ms(mk, 6.0),
            ls="none",
            zorder=4,
            markeredgecolor="white",
            markeredgewidth=0.9,
        )

    # Coverage badges: the share of runs whose interval covers the true count.
    bx, tx = 205.5 / W_PT, 212.0 / W_PT  # badge center, value text (figure coordinates)

    def to_fig(y):
        return fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]

    y_top = fig.transFigure.inverted().transform(ax.transAxes.transform((0, 0.93)))[1]
    fig.text(
        (W_PT - 1.5) / W_PT,
        y_top + 0.5 / H_PT,
        "covers truth",
        ha="right",
        va="bottom",
        fontsize=fs.SMALL,
        color=fs.INK2,
    )
    for (_, st, col, _), y in zip(rows, ys):
        ok = st["cov"] >= 0.9
        yf = to_fig(y)
        fig.lines.append(
            Line2D(
                [bx],
                [yf],
                transform=fig.transFigure,
                marker="o",
                markersize=8.2,
                color=col,
                markeredgewidth=0.0,
                ls="none",
            )
        )
        fig.text(
            bx,
            yf - 0.15 / H_PT,
            r"\ding{51}" if ok else r"\ding{55}",
            ha="center",
            va="center",
            fontsize=fs.TINY,
            color="white",
        )
        fig.text(
            tx,
            yf,
            f"{100 * st['cov']:.0f}\\%",
            ha="left",
            va="center",
            fontsize=fs.BASE,
            color=fs.INK,
        )

    fs.save(fig, FIG)
    print(f"wrote {FIG}")
    out = {
        "truth": truth,
        "oracle_count": round(oracle, 1),
        "engine": {
            b: (round(eng[b]["mean_est"], 1), round(eng[b]["width"], 1), eng[b]["cov"])
            for b in BUDGETS
        },
        "anchored": (round(anc["mean_est"], 1), round(anc["width"], 1), anc["cov"]),
    }
    print(out)
    return out


if __name__ == "__main__":
    main()
