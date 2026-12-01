"""Generate the native-transport figure: deployed oracle bias against balanced-pool bias.

The figure (column width) shows the deployed (native-prevalence) oracle bias, measured
directly, against the balanced-pool bias it is usually inferred from. It is written to
outputs/figures/native_transport.pdf.

Inputs (the loaders mirror experiments/run_native_bias.py, so the figure and
outputs/tables/native_bias.tex agree):
  * results/native_bias.jsonl has one record per condition and a summary record. They come
    from the UDF uniform samples read back from the cache: each verdict is paired with its
    gold label, bias = oracle rate - gold rate on the same draws, with a 95% paired-bootstrap
    CI (video cells are counts-only / unpaired and are not per-row);
  * results/bias_ci.jsonl holds the balanced-pool signed bias and the TPR/FPR-transported
    prediction, keyed by (condition, model); the degenerate cremad/angry pool cell is
    dropped exactly as run_native_bias.transported_predictions / make_bias_ci_tables do.

Panels: (a) the per-row cells that are also in the main suite: x = balanced-pool bias,
y = measured native bias (filled marker, vertical CI), small ink dot = transported
prediction joined to its measured point, dashed identity; (b) the remaining per-row cells
(no pool counterpart) by modality, sorted by bias within a modality. Audio cells use
gpt-audio-mini and are drawn in a light tint. No color legend: the modality axis of (b) names
each color and its oracle, and a one-entry key shows the prediction marker next to the count
it supports.

Usage:
    python -m experiments.make_native_figure
"""

import json

import numpy as np
from matplotlib.lines import Line2D

from experiments import figstyle as fs
from mosaic import config

NATIVE = config.RESULTS_DIR / "native_bias.jsonl"
BIAS_CI = config.RESULTS_DIR / "bias_ci.jsonl"
FIG = config.FIGURES_DIR
NANO = config.NANO_MODEL
MODALITY = fs.MODALITY  # shared modality -> color map
PT = 100.0  # fractions -> percentage points
DOTTED = (0, (0.1, 2.4))  # the style's dotted guide (as fs.nominal)
PRED = dict(marker="o", ms=3.6, mfc=fs.INK, mec="white", mew=0.6, ls="none")  # prediction


def load_native():
    recs, summary = [], None
    for line in NATIVE.read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == "__summary__":
            summary = r
        else:
            recs.append(r)
    return recs, summary


def transported_predictions():
    """Return the records of results/bias_ci.jsonl keyed by (condition, model).

    Mirrors run_native_bias.transported_predictions: the degenerate cremad/angry cell is
    dropped.
    """
    out = {}
    for line in BIAS_CI.read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == "cremad/angry":
            continue
        out[(r["condition"], r["model"])] = r
    return out


def short(cond):
    return cond.replace("civil_comments", "civil").replace("goemotions/", "")


def marker_kw(r):
    """Return the scatter style of a cell: a filled marker in the modality color with a white ring.

    The gpt-audio-mini (audio) cells take a light tint of the color, so the oracle reads
    apart from the modality.
    """
    c = MODALITY[r["modality"]]
    if r["oracle"] != NANO:
        return dict(s=24, marker="o", facecolor=fs.tint(c, 0.5), zorder=4, **fs.SRING)
    return dict(s=24, marker="o", facecolor=c, zorder=4, **fs.SRING)


def errbar(ax, x, r):
    c = MODALITY[r["modality"]]
    ax.errorbar(
        [x],
        [r["bias"] * PT],
        yerr=[[(r["bias"] - r["bias_lo"]) * PT], [(r["bias_hi"] - r["bias"]) * PT]],
        fmt="none",
        ecolor=c,
        elinewidth=fs.LW_ERR,
        capsize=0,
        zorder=3,
    )


def main():
    recs, summary = load_native()
    pred = transported_predictions()
    perrow = [r for r in recs if r["ci_method"] == "paired-bootstrap"]
    paired = [r for r in perrow if (r["condition"], r["oracle"]) in pred]
    rest = [r for r in perrow if (r["condition"], r["oracle"]) not in pred]
    for r in paired:  # the stored transport must be the bias_ci record
        p = pred[(r["condition"], r["oracle"])]
        assert abs(p["pool_bias"] - r["pool_bias"]) < 1e-12
        assert abs(p["native_bias"] - r["transported_bias"]) < 1e-12

    # Main numbers, computed exactly as run_native_bias.main() computes its summary record;
    # the four counts are asserted against that record below.
    core = [r for r in recs if r["oracle"] == NANO and r["ci_method"] == "paired-bootstrap"]
    withpred = [r for r in recs if r["transported_bias"] is not None]
    n_excl = sum(r["bias_lo"] > 0 or r["bias_hi"] < 0 for r in core)
    n_inside = sum(r["bias_lo"] <= r["transported_bias"] <= r["bias_hi"] for r in withpred)
    mean_abs = float(np.mean([abs(r["bias"]) for r in core]))
    gap = float(np.mean([abs(r["bias"] - r["transported_bias"]) for r in withpred]))
    assert (len(core), n_excl, len(withpred), n_inside) == (
        summary["n_paired_nano"],
        summary["nano_ci_excludes_zero"],
        summary["n_with_prediction"],
        summary["pred_inside_measured_ci"],
    )
    flips = [r for r in paired if np.sign(r["pool_bias"]) != np.sign(r["bias"])]

    fs.setup()
    fig, (ax, axb) = fs.figure(
        "col", height=2.5, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    ylim = (-32, 32)

    # Panel (a): balanced-pool bias against measured deployed bias.
    xlim = (-25, 6)
    fs.zero_line(ax)
    fs.zero_line(ax, axis="x")
    ax.plot(xlim, xlim, ls=fs.DASH, color=fs.C["gray"], lw=fs.LW_REF, zorder=1.5)  # identity
    for r in paired:
        x, y, t = r["pool_bias"] * PT, r["bias"] * PT, r["transported_bias"] * PT
        ax.plot([x, x], [y, t], color=fs.INK2, lw=0.9, zorder=2)  # measured -> pred
        errbar(ax, x, r)
        ax.scatter([x], [y], **marker_kw(r))
        ax.plot([x], [t], zorder=5, **PRED)
    # The two sign flips (pool -> measured, in points), labeled in ink.
    for r in flips:
        x, y = r["pool_bias"] * PT, r["bias"] * PT
        text = f"{short(r['condition'])}\n{fs.signed(x)} → {fs.signed(y)}"
        if r["condition"] == "civil_comments/toxic":  # beside its point: no leader needed
            ax.annotate(
                text,
                (x, y),
                (-6, -2.9),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=fs.SMALL,
                color=fs.INK2,
                linespacing=1.05,
                bbox=fs.BACK,
            )
        else:
            fs.callout(
                ax,
                text,
                (x, y),
                (5.5, 30.5),
                ha="center",
                textcoords="offset points",
                linespacing=1.05,
                zorder=6,
                back=True,
            )
    # The prediction marker, keyed next to the count it supports (free corner under the identity).
    fs.legend(
        ax,
        handles=[Line2D([], [], **PRED)],
        labels=[f"transported prediction:\ninside the CI on {n_inside} of {len(withpred)}"],
        loc="lower right",
        handlelength=0.8,
        handletextpad=0.3,
        borderaxespad=0.0,
        borderpad=0.5,
        back=True,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xticks([-20, -10, 0])
    ax.set_yticks(range(-20, 21, 10))
    ax.set_xlabel("balanced-pool bias (pt)")
    ax.set_ylabel("measured native bias (pt)")
    fs.panel_title(ax, r"(a) Pool bias $\neq$ native bias")

    # Panel (b): per-row cells with no balanced-pool counterpart.
    fs.zero_line(axb)
    cats = ["text", "image", "audio"]
    xpos, centers, x0 = {}, [], 0.0  # one slot per cell, sorted by bias within a modality
    for mod in cats:
        cells = sorted((r for r in rest if r["modality"] == mod), key=lambda r: r["bias"])
        for k, r in enumerate(cells):
            xpos[r["condition"]] = x0 + k
            errbar(axb, x0 + k, r)
            axb.scatter([x0 + k], [r["bias"] * PT], **marker_kw(r))
        centers.append(x0 + (len(cells) - 1) / 2)
        x0 += len(cells) + 1.0
    axb.set_xlim(-1.0, x0 - 1.0)
    oracle = {
        mod: {
            r["oracle"].replace("gpt-5.4-", "").replace("gpt-", "")
            for r in rest
            if r["modality"] == mod
        }
        for mod in cats
    }
    assert all(len(o) == 1 for o in oracle.values()), oracle
    axb.set_xticks(centers, [f"{mod}\n({oracle[mod].pop()})" for mod in cats], linespacing=1.1)
    axb.tick_params(axis="x", length=0)
    axb.tick_params(axis="y", length=0)
    axb.spines["left"].set_visible(False)
    # The two extremes, named just beyond their intervals.
    hi = max(rest, key=lambda r: r["bias"])
    lo = min(rest, key=lambda r: r["bias"])
    note = dict(textcoords="offset points", fontsize=fs.SMALL, color=fs.INK2, bbox=fs.BACK)
    axb.annotate(
        f"{short(hi['condition'])} {fs.signed(hi['bias'] * PT)}",
        (xpos[hi["condition"]], hi["bias_hi"] * PT),
        (0, 2),
        ha="center",
        va="bottom",
        **note,
    )
    axb.annotate(
        f"{short(lo['condition'])} {fs.signed(lo['bias'] * PT)}",
        (xpos[lo["condition"]], lo["bias_lo"] * PT),
        (-3, -2.5),
        ha="left",
        va="top",
        **note,
    )
    fs.panel_title(axb, "(b) Native bias is two-signed")

    # The label "identity" runs along its line; the frame is final only after a draw.
    fig.canvas.draw()
    p0, p1 = ax.transData.transform([(-20, -20), (-10, -10)])
    ax.annotate(
        "identity",
        (-15, -15),
        (-1.6, 2.6),
        textcoords="offset points",
        rotation=np.degrees(np.arctan2(*(p1 - p0)[::-1])),
        rotation_mode="anchor",
        ha="center",
        va="bottom",
        fontsize=fs.SMALL,
        color=fs.INK2,
        bbox=fs.BACK,
    )

    FIG.mkdir(exist_ok=True)
    fs.save(fig, FIG / "native_transport.pdf")

    # The numbers behind the figure, all read from the two result files.
    print(f"wrote {FIG / 'native_transport.pdf'}")
    print(
        f"per-row cells: {len(perrow)} ({len(paired)} with a pool counterpart, "
        f"{len(rest)} without; {len(recs) - len(perrow)} counts-only video cells omitted)"
    )
    for r in paired:
        print(
            f"  (a) {r['condition']:24s} pool={r['pool_bias'] * PT:+.1f} "
            f"measured={r['bias'] * PT:+.1f} [{r['bias_lo'] * PT:+.1f},{r['bias_hi'] * PT:+.1f}] "
            f"pred={r['transported_bias'] * PT:+.1f} pi={r['native_prev'] * PT:.1f}%"
        )
    print(f"  sign flips: {[r['condition'] for r in flips]}")
    print(
        f"  transported prediction inside measured CI: {n_inside}/{len(withpred)}; "
        f"mean |measured - pred| = {gap * PT:.1f} pt"
    )
    print(
        f"  nano per-row cells: {len(core)}; CI excludes 0 on {n_excl}; mean |bias| = "
        f"{mean_abs * PT:.1f} pt; over-count {sum(r['bias'] > 0 for r in core)}, "
        f"under-count {sum(r['bias'] < 0 for r in core)}"
    )
    print(
        f"  (b) extremes: {hi['condition']} {hi['bias'] * PT:+.1f} "
        f"[{hi['bias_lo'] * PT:+.1f},{hi['bias_hi'] * PT:+.1f}]; {lo['condition']} "
        f"{lo['bias'] * PT:+.1f} [{lo['bias_lo'] * PT:+.1f},{lo['bias_hi'] * PT:+.1f}]"
    )


if __name__ == "__main__":
    main()
