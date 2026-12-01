"""Generate the benchmark-overview figure: the datasets, query types and prevalences.

Reads the registries (mosaic/conditions*.py), the hidden labels of the processed datasets
(through the same loader as make_predicates_table.py), results/debias.jsonl (the 61 cells)
and results/pool_accounting.jsonl (pool sizes). Writes
outputs/figures/benchmark_overview.pdf.

One row structure for both panels: the 13 datasets, in four modality blocks.
(a) Dataset x query-type grid: the 13 datasets (rows, grouped and labeled by modality; the
    dots carry the modality color) against the three query types; each cell is a dot whose
    area encodes the number of registered conditions of that type, with the dataset's
    normalized row count in the right-hand column.
(b) Prevalence spectrum: every one of the 50 filter predicates as one point on a log axis of
    measured native prevalence (recomputed from the hidden labels, exactly as
    outputs/tables/predicates.tex reports it), one band per modality aligned with that
    modality's block in (a), laid out as a deterministic beeswarm; the 14 conditions of the
    61-cell main suite are in full color, the rest in a light tint; the <1% rare-event zone
    is shaded.

Usage:
    python -m experiments.make_benchmark_overview
"""

import json

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import LogLocator, NullFormatter

from experiments import figstyle as fs
from experiments.make_predicates_table import DATASETS, labels
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS, TEXT_GROUPBY, WITHDRAWN
from mosaic.conditions_media import MEDIA_CONDITIONS, MEDIA_GROUPBY

FIG = config.FIGURES_DIR / "benchmark_overview.pdf"
DEBIAS = config.RESULTS_DIR / "debias.jsonl"
POOL = config.RESULTS_DIR / "pool_accounting.jsonl"

MODS = ["text", "image", "audio", "video"]
# Row labels for the grid: the dataset names of outputs/tables/datasets.tex, minus the split and
# year suffixes.
SHORT = {
    "Amazon Reviews 2023": "Amazon Reviews",
    "COCO val2017": "COCO",
    "Speech Commands v2": "Speech Commands",
    "Kinetics-400 (val)": "Kinetics-400",
}
# Extremes called out in (b): condition -> label text.
CALLOUT = {
    "goemotions/grief": "GoEmotions grief",
    "coco/hair_drier": "COCO hair drier",
    "amazon/fully_satisfied": "Amazon fully satisfied",
}


def fmt_rows(n):
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    v = n / 1e3
    return f"{v:.1f}K".replace(".0K", "K") if v < 10 else f"{int(v + 0.5)}K"


def pct(p):
    v = 100 * p
    return (
        f"{v:.0f}%"
        if v >= 10
        else (f"{v:.1f}%" if v >= 1 else (f"{v:.2f}%" if v >= 0.1 else f"{v:.3f}%"))
    )


def load():
    conds = {k: c for k, c in {**TEXT_CONDITIONS, **MEDIA_CONDITIONS}.items() if k not in WITHDRAWN}
    gbs = {**TEXT_GROUPBY, **MEDIA_GROUPBY}
    # Measured native prevalence of every filter predicate (mirror of make_predicates_table).
    prev, nrows = {}, {}
    for ds in DATASETS:
        labs = labels(ds)
        nrows[ds] = len(labs)
        for key, c in conds.items():
            if c["dataset"] == ds:
                prev[key] = sum(c["gt"](l) for l in labs) / len(labs)
    # The 61-cell main suite (condition keys there use '_' for the registry's '/').
    deb = [json.loads(l) for l in DEBIAS.read_text().splitlines()]
    core = {k for k in conds if k.replace("/", "_") in {r["condition"] for r in deb}}
    assert len(deb) == 61 and len(core) == 14 == len({r["condition"] for r in deb}), (
        len(deb),
        len(core),
    )
    pool = {r["condition"]: r for r in (json.loads(l) for l in POOL.read_text().splitlines())}
    assert core <= set(pool), core - set(pool)
    for k in core:  # the figure's prevalence must agree with the pool-accounting table
        assert abs(pool[k]["native_prev"] - prev[k]) <= 1e-3, (k, pool[k]["native_prev"], prev[k])
        assert pool[k]["full_N"] == nrows[conds[k]["dataset"]], (k, pool[k]["full_N"])
    pool_n = sorted({pool[k]["pool_n"] for k in core})
    return conds, gbs, prev, nrows, core, pool_n


def main():
    fs.setup()
    conds, gbs, prev, nrows, core, pool_n = load()

    def mod_of(key):
        return DATASETS[conds[key]["dataset"]][1]

    # One row structure for both panels: a row per dataset, in modality blocks.
    counts = {
        ds: (
            sum(c["dataset"] == ds and "agg" in c["task"] for c in conds.values()),
            sum(c["dataset"] == ds and "retr" in c["task"] for c in conds.values()),
            sum(g["dataset"] == ds for g in gbs.values()),
        )
        for ds in DATASETS
    }
    # Modality blocks in MODS order; within a block, datasets by descending row count, as in
    # outputs/tables/datasets.tex.
    order = []
    for m in MODS:
        order += sorted(
            (ds for ds, (_, mm) in DATASETS.items() if mm == m), key=lambda ds: -nrows[ds]
        )
    GAP = 0.6
    ypos, y = {}, 0.0
    for i, ds in enumerate(order):
        if i and DATASETS[ds][1] != DATASETS[order[i - 1]][1]:
            y -= GAP
        ypos[ds] = y
        y -= 1.0
    ylim = (y + 0.5, 0.5)
    block = {m: [ypos[ds] for ds in order if DATASETS[ds][1] == m] for m in MODS}
    center = {m: (block[m][0] + block[m][-1]) / 2 for m in MODS}
    seps = [(block[a][-1] + block[b][0]) / 2 for a, b in zip(MODS, MODS[1:])]

    # Canvas (inches): two hand-placed axes on one baseline, rows ROW pt apart.
    W, ROW = fs.FULL_W, 9.75
    HT, BOT, TOP = (ylim[1] - ylim[0]) * ROW / 72, 0.32, 0.18
    H = BOT + HT + TOP
    XA, WA_PT, XB, RIGHT = 0.02, 222.0, 3.61, 0.08
    WB_PT = (W - RIGHT - XB) * 72
    fig, (axA, axB) = fs.figure("full", height=H, ncols=2, layout=None)
    axA.set_position([XA / W, BOT / H, WA_PT / 72 / W, HT / H])
    axB.set_position([XB / W, BOT / H, WB_PT / 72 / W, HT / H])
    r = fig.canvas.get_renderer()
    digit = (
        r.get_text_width_height_descent("0", FontProperties(size=fs.SMALL), "TeX")[1] * 72 / fig.dpi
    )  # digit height, pt
    Y_LAB = 0.048  # baseline of the label row, inches

    def put(ax, x, y_row, s, **kw):
        """Write text on the baseline that centers a digit on the row y_row (shared baselines)."""
        kw = {"fontsize": fs.SMALL, "color": fs.INK2, "va": "baseline", **kw}
        return ax.text(x, y_row - digit / 2 / ROW, s, **kw)

    # (a) Dataset x query-type grid, x in points.
    X_NAME, XCOL, X_ROWS = 82.0, [100.0, 140.0, 180.0], WA_PT - 2.0
    AREA = 17.0  # pt^2 per condition (dot area is proportional to the count)
    axA.set(xlim=(0, WA_PT), ylim=ylim)
    for ds in order:
        col = fs.MODALITY[DATASETS[ds][1]]
        put(axA, X_NAME, ypos[ds], fs.tex(SHORT.get(DATASETS[ds][0], DATASETS[ds][0])), ha="right")
        for x, n in zip(XCOL, counts[ds]):
            if n:
                axA.scatter(x, ypos[ds], s=AREA * n, color=col, linewidths=0, zorder=3)
            else:
                axA.plot(x, ypos[ds], marker="_", ms=4.5, mew=0.9, color=fs.C["light"])
        put(axA, X_ROWS, ypos[ds], fmt_rows(nrows[ds]), ha="right")
    for m in MODS:
        put(axA, 0, center[m], m)
    for ax in (axA, axB):  # hairlines between modality blocks, both panels
        for ysep in seps:
            ax.axhline(ysep, color=fs.GRID, lw=0.8, zorder=1)
    axA.set_xticks(XCOL + [X_ROWS], ["aggregation", "retrieval", "group-by", "rows"])
    axA.get_xticklabels()[-1].set_ha("right")
    axA.set_yticks([])
    axA.tick_params(axis="x", length=0, pad=5)
    axA.grid(False)
    for sp in axA.spines.values():
        sp.set_visible(False)
    fs.panel_title(axA, "(a) 13 datasets, three query types")
    # Size key on the label row, left-aligned with the panel.
    fig.text(
        XA / W,
        Y_LAB / H,
        "predicates per cell:",
        ha="left",
        va="baseline",
        fontsize=fs.SMALL,
        color=fs.INK2,
    )
    for i, n in enumerate((1, 2, 3)):
        kx = XA + (66 + 24 * i) / 72
        axA.scatter(
            kx,
            Y_LAB + digit / 2 / 72,
            s=AREA * n,
            color=fs.C["gray"],
            linewidths=0,
            transform=fig.dpi_scale_trans,
            clip_on=False,
            zorder=3,
        )
        fig.text(
            (kx + 6.5 / 72) / W,
            Y_LAB / H,
            str(n),
            ha="left",
            va="baseline",
            fontsize=fs.SMALL,
            color=fs.INK2,
        )

    # (b) Prevalence spectrum: a beeswarm per modality band, laid out in points.
    XMIN, RARE = 2.5e-4, 0.01
    axB.set_xscale("log")
    axB.set(xlim=(XMIN, 1.0), ylim=ylim)
    fs.band(axB, XMIN, RARE)
    pt_dec = WB_PT / np.log10(1.0 / XMIN)  # points per decade

    def dot(x, y, color, filled):
        """Draw a main-suite predicate in its full modality color, any other in a light tint.

        Both are filled and have a white ring.
        """
        if filled:
            axB.scatter(x, y, s=24, color=color, zorder=3.1, **fs.SRING)
        else:
            axB.scatter(x, y, s=21, color=fs.tint(color, 0.45), zorder=3, **fs.SRING)

    xy = {}
    for m in MODS:
        keys = [k for k in conds if mod_of(k) == m]
        offs = fs.swarm(np.array([np.log10(prev[k]) * pt_dec for k in keys]), d=5.4)
        for k, dy in zip(keys, offs):
            xy[k] = (prev[k], center[m] + dy / ROW)
            dot(*xy[k], fs.MODALITY[m], k in core)
    n_rare = sum(v < RARE for v in prev.values())
    lo_key = min(prev, key=prev.get)
    hi_key = max(prev, key=prev.get)
    assert lo_key in CALLOUT and hi_key in CALLOUT, (lo_key, hi_key)
    top = block["text"][0]  # first row of the text band
    fs.callout(
        axB,
        f"{CALLOUT[lo_key]} {fs.tex(pct(prev[lo_key]))}",
        xy[lo_key],
        (XMIN * 1.18, top - digit / 2 / ROW),
        ha="left",
        va="baseline",
        arrowprops={"relpos": (0.12, 0)},
        back=fs.BACK_BAND,
    )
    fs.callout(
        axB,
        f"{CALLOUT[hi_key]} {fs.tex(pct(prev[hi_key]))}",
        xy[hi_key],
        (0.93, top - digit / 2 / ROW),
        ha="right",
        va="baseline",
        arrowprops={"relpos": (0.88, 0)},
        back=True,
    )
    # Notes in the empty lower left of the shaded zone, on the rows of the audio and video blocks.
    x_note = XMIN * 1.18
    put(
        axB,
        x_note,
        block["audio"][0],
        f"rare-event zone: {n_rare} of {len(prev)} below 1\\%",
        bbox=fs.BACK_BAND,
    )
    x_key = x_note * 10 ** (3.0 / pt_dec)
    key = (
        (True, f"main suite ({len(core)})"),
        (False, f"other predicates ({len(prev) - len(core)})"),
    )
    for yk, (filled, text) in zip(block["video"], key):
        dot(x_key, yk, fs.C["gray"], filled)
        put(axB, x_key * 10 ** (6.0 / pt_dec), yk, text, bbox=fs.BACK_BAND)
    axB.set_xticks([1e-3, 1e-2, 1e-1, 1.0], ["0.1", "1", "10", "100"])
    axB.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    axB.xaxis.set_minor_formatter(NullFormatter())
    axB.set_xlim(XMIN, 1.0)  # after set_xticks, which would widen the view to its ticks
    axB.set_yticks([])
    for m in MODS:
        axB.annotate(
            m,
            (0, center[m] - digit / 2 / ROW),
            xycoords=("axes fraction", "data"),
            xytext=(-5, 0),
            textcoords="offset points",
            ha="right",
            va="baseline",
            fontsize=fs.SMALL,
            color=fs.INK2,
        )
    axB.spines["left"].set_visible(False)
    axB.grid(False)
    axB.grid(True, axis="x")
    fig.text(
        (XB + WB_PT / 144) / W,
        Y_LAB / H,
        r"native prevalence (\%)",
        ha="center",
        va="baseline",
        fontsize=fs.BASE,
        color=fs.INK,
    )
    fs.panel_title(axB, "(b) Predicates span more than two orders of prevalence")

    fs.save(fig, FIG)

    # Console summary of the numbers behind the figure.
    n_agg = sum("agg" in c["task"] for c in conds.values())
    n_retr = sum("retr" in c["task"] for c in conds.values())
    n_both = sum(set(c["task"]) == {"agg", "retr"} for c in conds.values())
    print(f"wrote {FIG}")
    print(
        f"filter predicates: {len(conds)} (agg={n_agg} incl. {n_both} shared, retr={n_retr}); "
        f"group-by attributes: {len(gbs)}; datasets: {len(DATASETS)}"
    )
    print("per dataset (agg, retr, group-by) | rows:")
    for ds in order:
        print(
            f"  {DATASETS[ds][0]:22s} {DATASETS[ds][1]:5s} {counts[ds]}  rows={nrows[ds]:,} -> {fmt_rows(nrows[ds])}"
        )
    print(
        f"prevalence: min {lo_key} = {100 * prev[lo_key]:.4f}%  max {hi_key} = {100 * prev[hi_key]:.2f}%; "
        f"{n_rare}/{len(prev)} below 1%; core-panel conditions = {len(core)} with pools {pool_n}"
    )
    for key in sorted(prev, key=prev.get):
        print(
            f"  {key:26s} {mod_of(key):5s} {100 * prev[key]:8.4f}%  {'CORE' if key in core else ''}"
        )
    return prev, counts, nrows


if __name__ == "__main__":
    main()
