"""Generate four figures from the tracked results.

The figures are written to outputs/figures/:

  anchor_curve.pdf  PPI++ coverage and relative error against anchor size (mean over cells),
                    from results/debias.jsonl
  frontier.pdf      retrieval F1 against ground-truth prevalence, from
                    results/retrieval.jsonl
  pipeline.pdf      the four-step workflow (construct, execute, calibrate, evaluate)
  tau.pdf           measured effective-sample multiplier Var(classical)/Var(PPI++) against
                    the predicted 1/(1-rho^2), with the fit line and the factor-two limit
                    of Dorner et al. (2025), from results/efflaw_fit.jsonl

The frontier figure caches the ground-truth prevalences in results/retr_prevalence.json. A
prevalence that is not cached is computed from the hidden labels of the dataset, and the
condition is left out of the figure if that fails. The failure is stored as null in the
cache, so the lookup is not retried until that entry is removed.

All figures use experiments/figstyle.py and are drawn at the exact print width. Each
fig_* function that plots data returns the arrays it plotted.

Usage:
    python -m experiments.make_figures
"""

import json
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from experiments import figstyle as fs
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS, WITHDRAWN
from mosaic.conditions_media import MEDIA_CONDITIONS

FIG = config.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)
fs.setup()
TEAL, ORANGE, BLUE, GRAY = fs.C["teal"], fs.C["orange"], fs.C["blue"], fs.C["gray"]


def _log_ticks(ax, ticks, labels=None):
    """Give the x-axis a log scale with fixed major ticks and no minor ticks."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(labels or [str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())


def fig_anchor():
    """Plot mean PPI++ coverage and relative error against anchor size (anchor_curve.pdf)."""
    rows = [json.loads(l) for l in open(config.RESULTS_DIR / "debias.jsonl")]
    ns = [25, 50, 100, 200]
    cov = {n: [] for n in ns}
    rel = {n: [] for n in ns}
    naive_cov = []
    for r in rows:
        naive_cov.append(r["naive_coverage"])
        for n in ns:
            d = r["ppi"].get(str(n))
            if d and n < r["N"]:  # n >= N: a full census (zero width), as in make_restore_table.py
                cov[n].append(d["coverage"])
                rel[n].append(d["mean_rel_err"])
    mc = [np.mean(cov[n]) * 100 for n in ns]
    mr = [np.mean(rel[n]) * 100 for n in ns]
    naive = np.mean(naive_cov) * 100

    # Panel (a) has a broken y-axis: the upper part resolves the rise toward nominal, the lower
    # part keeps the naive floor in view. Panel (b) shares the anchor axis.
    fig = plt.figure(figsize=(fs.COL_W, 2.75), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0])
    inner = outer[0].subgridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.06)
    ax1 = fig.add_subplot(inner[0])
    ax0 = fig.add_subplot(inner[1], sharex=ax1)
    ax2 = fig.add_subplot(outer[1], sharex=ax1)
    val = dict(
        ha="center", fontsize=fs.SMALL, color=fs.INK, textcoords="offset points", bbox=fs.BACK
    )
    ax1.plot(ns, mc, **fs.style("ppipp", with_label=False), zorder=3)
    ax1.set_ylim(91.2, 96.2)
    ax1.set_yticks([92, 94, 96])
    fs.nominal(ax1, x=0.015, ha="left")
    for n, v in zip(ns, mc):
        ax1.annotate(f"{v:.1f}", (n, v), xytext=(0, -6.8), va="top", **val)
    ax0.set_ylim(0, 44)
    ax0.set_yticks([0, 20, 40])
    fs.level(ax0, naive, "naive", f"{fs.ROLE['naive'][0]}: {naive:.0f}\\%", dy=4.0, back=True)
    fs.broken_y(ax1, ax0)
    ax0.tick_params(axis="x", which="both", labelbottom=False)
    ax1.set_ylabel("gold-count\n" r"coverage (\%)", y=0.30, linespacing=0.95)
    fs.panel_title(ax1, "(a) PPI++ coverage rises toward nominal")
    # Panel (b): relative error of the PPI++ point estimate.
    ax2.plot(ns, mr, **fs.style("ppipp", with_label=False), zorder=3)
    ax2.set_ylim(0, 23)
    ax2.set_yticks([0, 5, 10, 15, 20])
    for n, v in zip(ns, mr):
        ax2.annotate(f"{v:.1f}", (n, v), xytext=(0, 5.5), va="bottom", **val)
    ax2.set_ylabel("relative\n" r"error (\%)", linespacing=0.95)
    ax2.set_xlabel("gold anchor size $n$")
    fs.panel_title(ax2, "(b) Its relative error more than halves")
    _log_ticks(ax2, ns)
    ax2.set_xlim(21, 240)
    fig.align_ylabels([ax1, ax2])
    fig.canvas.draw()
    fig.set_layout_engine("none")  # freeze, then give the axes one left edge
    left = max(a.get_position().x0 for a in (ax1, ax0, ax2))
    for a in (ax1, ax0, ax2):
        box = a.get_position()
        a.set_position([left, box.y0, box.x1 - left, box.height])
    fs.save(fig, FIG / "anchor_curve.pdf")
    print("anchor:", {n: round(np.mean(cov[n]), 3) for n in ns})
    return {
        "ns": ns,
        "cov_pct": [float(v) for v in mc],
        "rel_pct": [float(v) for v in mr],
        "naive_pct": float(naive),
        "ncells": [len(cov[n]) for n in ns],
    }


_BENCH = {}


def _prev(cond):
    """Return the ground-truth prevalence of a condition, from the hidden labels of its dataset."""
    allc = {**TEXT_CONDITIONS, **MEDIA_CONDITIONS}
    c = allc[cond]
    ds = c["dataset"]
    modality = c.get("modality", "text")
    if ds not in _BENCH:
        if modality == "text":
            from experiments.run_text import MosaicBench

            _BENCH[ds] = (MosaicBench(ds), "text")
        else:
            from experiments.run_media import MediaBench

            _BENCH[ds] = (MediaBench(ds), "media")
    bench, kind = _BENCH[ds]
    gt = bench.gt_mask_text(cond) if kind == "text" else bench.gt_mask_media(cond)
    return float(gt.mean())


def fig_frontier():
    """Plot retrieval F1 at budget 256 against ground-truth prevalence (frontier.pdf)."""
    cache = config.RESULTS_DIR / "retr_prevalence.json"
    prev = json.load(open(cache)) if cache.exists() else {}
    # One run per (condition, method, budget, trial): the last record wins, as in
    # make_retrieval_table.py.
    seen = {}
    for l in open(config.RESULTS_DIR / "retrieval.jsonl"):
        r = json.loads(l)
        seen[(r["condition"], r["method"], r.get("budget"), r.get("trial"))] = r
    rows = list(seen.values())
    B = 256
    f1 = defaultdict(lambda: defaultdict(list))  # method -> cond -> [f1]
    for r in rows:
        if r["budget"] == B and np.isfinite(r["f1"]):
            f1[r["method"]][r["condition"]].append(r["f1"])
    # Cached runs of a withdrawn predicate (mosaic.conditions.WITHDRAWN) are not plotted.
    conds = sorted({c for m in f1 for c in f1[m]} - WITHDRAWN)
    for c in conds:
        if c not in prev:
            try:
                prev[c] = _prev(c)
            except Exception as e:
                print("skip", c, e)
                prev[c] = None
    json.dump(prev, open(cache, "w"))
    methods = ["uqe", "mips", "udf"]
    plotted = {}
    for m in methods:
        xs, ys = [], []
        for cond in conds:
            p = prev.get(cond)
            if p and f1[m].get(cond):
                xs.append(p * 100)
                ys.append(np.mean(f1[m][cond]))
        if xs:
            order = np.argsort(xs)
            plotted[m] = {
                "x": [float(v) for v in np.array(xs)[order]],
                "y": [float(v) for v in np.array(ys)[order]],
            }

    fig, ax = fs.figure("col", height=2.45)
    ax.set_ylim(-0.03, 1.03)
    _log_ticks(ax, [0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xlim(0.13, 40)
    ax.set_xlabel(r"native prevalence (\%)")
    ax.set_ylabel("retrieval $F_1$@256")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    # Guide at 0.2% prevalence, labeled on the side it describes: below about 0.2%, uniform
    # sampling (UDF) finds almost no positives.
    for px, txt in [(0.2, "uniform collapses")]:
        ax.axvline(px, ls=fs.DOT, color=fs.INK2, lw=fs.LW_GUIDE, zorder=1)
        ax.annotate(
            txt,
            xy=(px, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(-2.5, -3),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="top",
            fontsize=fs.SMALL,
            color=fs.INK2,
            zorder=2,
            bbox=fs.BACK,
        )
    fs.fig_legend(
        fig,
        [fs.handle(m, with_line=False) for m in methods if m in plotted],
        handletextpad=0.2,
        columnspacing=1.6,
    )
    # The three marks of one condition share its prevalence, so wherever two of them would
    # coincide (F1 within a marker of each other) they are set side by side, about one
    # marker apart, in the order UQE, MIPS, UDF; F1 is never moved. Layout is frozen first
    # so the offsets are exact printed points. UQE is drawn last, on top.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    px_per_pt = fig.dpi / 72.0
    STEP, NEAR = 4.4 * px_per_pt, 3.6 * px_per_pt
    by_cond = defaultdict(list)  # x -> [(method, y)]
    for m in methods:
        for xv, yv in zip(plotted.get(m, {}).get("x", []), plotted.get(m, {}).get("y", [])):
            by_cond[xv].append((m, yv))
    drawn = {m: ([], []) for m in methods}
    guides = [ax.transData.transform((g, 0))[0] for g in (0.2,)]
    CLEAR = 3.6 * px_per_pt  # a moved mark stays this far off a guide
    for xv, items in by_cond.items():
        disp = {m: ax.transData.transform((xv, yv)) for m, yv in items}
        left = [m for m in methods if m in disp]
        while left:  # cluster marks that would coincide
            seed = left.pop(0)
            group = [seed] + [m for m in left if abs(disp[m][1] - disp[seed][1]) < NEAR]
            left = [m for m in left if m not in group]
            x0 = disp[seed][0]
            dxs = [(k - (len(group) - 1) / 2) * STEP for k in range(len(group))]
            if len(group) > 1:  # never carry a mark across a threshold
                for g in guides:
                    if x0 < g and x0 + max(dxs) > g - CLEAR:
                        dxs = [d - (x0 + max(dxs) - (g - CLEAR)) for d in dxs]
                    elif x0 > g and x0 + min(dxs) < g + CLEAR:
                        dxs = [d + ((g + CLEAR) - (x0 + min(dxs))) for d in dxs]
            for m, dx in zip(group, dxs):
                xd = ax.transData.inverted().transform((x0 + dx, disp[m][1]))[0]
                drawn[m][0].append(xd)
                drawn[m][1].append(dict(items)[m])
    for z, m in zip((3.0, 3.2, 3.4), ("udf", "mips", "uqe")):
        if drawn[m][0]:
            ax.scatter(
                drawn[m][0], drawn[m][1], s=27, zorder=z, **fs.scatter_style(m, with_label=False)
            )
    fs.save(fig, FIG / "frontier.pdf")
    print("frontier prevalences cached:", sum(1 for v in prev.values() if v))
    return plotted


def _tint(color, a):
    """Mix a color toward white: a=0 is white, a=1 the color itself."""
    return fs.tint(color, a)


def fig_pipeline():
    """Draw the MOSAIC workflow as four cards, one per step (pipeline.pdf).

    The four steps apply to any labeled dataset and any engine; each card has one pictogram
    and one phrase. Steps 1-3 draw the same table at a later state: (1) Construct, the label
    column y of a supervised dataset is hidden; (2) Execute, an engine asks the oracle f about
    the rows its budget allows; (3) Calibrate, a gold anchor reveals y on a few of those rows.
    Step 4, Evaluate, scores every interval against the hidden labels, coverage first, then
    width. Dark cells are hidden labels, orange cells oracle verdicts, yellow cells gold
    labels; in step 4 the truth is the dark line, the oracle-only interval orange and the
    gold-anchored interval teal, as in every other figure. The hidden labels never enter an
    estimator. The canvas is laid out in printed points (data units == points).
    """
    H_IN = 1.34
    Wpt, Hpt = fs.FULL_W * 72, H_IN * 72
    fig = plt.figure(figsize=(fs.FULL_W, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wpt)
    ax.set_ylim(0, Hpt)
    ax.axis("off")

    EDGE, GAP, PAD = 1.0, 16.0, 6.0  # canvas margin, card gap, card inset
    CW = (Wpt - 2 * EDGE - 3 * GAP) / 4  # card width
    ROWS, CH, CG = 5, 8.0, 1.6  # table rows, cell height, cell gap
    TAB_BOT = 21.0
    TAB_H = ROWS * CH + (ROWS - 1) * CG
    TAB_TOP = TAB_BOT + TAB_H
    W_X, W_V, COL_GAP = 34.0, 20.0, 3.0  # content column, value column, gap
    HIDDEN, RULE, BAR = "#737373", "#D4D4D4", "#BDBDBD"
    VERDICT, GOLD = _tint(fs.C["orange"], 0.50), _tint(fs.C["yellow"], 0.62)
    HEAD_Y = TAB_TOP + 3.4  # baseline of the column labels

    def cell(x, r, w, fc, ec="none", ls="-"):
        y = TAB_TOP - (r + 1) * CH - r * CG
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                CH,
                boxstyle="round,pad=0,rounding_size=1.6",
                fc=fc,
                ec=ec,
                lw=0.6,
                ls=ls,
                zorder=3,
            )
        )
        return y + CH / 2

    def content(x):  # the unstructured column: any payload
        for r, frac in enumerate((0.74, 0.52, 0.80, 0.44, 0.64)):
            yc = cell(x, r, W_X, "white", RULE)
            ax.plot(
                [x + 4.0, x + 4.0 + frac * (W_X - 8.0)],
                [yc, yc],
                color=BAR,
                lw=2.0,
                solid_capstyle="round",
                zorder=4,
            )

    def values(x, vals, fc):  # a column of verdicts or labels
        for r, v in enumerate(vals):
            if v == "hidden":
                cell(x, r, W_V, HIDDEN)
            elif v is None:  # a row the budget did not reach
                cell(x, r, W_V, "none", "#BFBFBF", (0, (1.6, 1.4)))
            else:
                yc = cell(x, r, W_V, fc)
                ax.text(
                    x + W_V / 2,
                    yc - 2.45,
                    str(v),
                    ha="center",
                    va="baseline",
                    fontsize=fs.SMALL,
                    color=fs.INK,
                    zorder=5,
                )

    def head(x, w, label):
        ax.text(
            x + w / 2,
            HEAD_Y,
            label,
            ha="center",
            va="baseline",
            fontsize=fs.BASE,
            color=fs.INK2,
            zorder=5,
        )

    steps = [
        ("Construct", "hide the label"),
        ("Execute", "one oracle, one budget"),
        ("Calibrate", "add a gold anchor"),
        ("Evaluate", "coverage first, then width"),
    ]
    f_col = (1, 0, None, 1, None)  # verdicts on the rows the budget reaches
    y_anchor = (0, "hidden", "hidden", 1, "hidden")  # the anchor reveals two of those rows
    for k, (name, phrase) in enumerate(steps):
        x0 = EDGE + k * (CW + GAP)
        cx = x0 + CW / 2
        ax.add_patch(
            FancyBboxPatch(
                (x0, EDGE),
                CW,
                Hpt - 2 * EDGE,
                boxstyle="round,pad=0,rounding_size=4.0",
                fc="#F4F4F1",
                ec="none",
                zorder=1,
            )
        )
        by = Hpt - EDGE - PAD - 5.0  # step badge and name
        ax.add_patch(Circle((x0 + PAD + 5.0, by), 5.0, fc=fs.INK2, ec="none", zorder=4))
        ax.text(
            x0 + PAD + 5.0,
            by - 2.45,
            r"\textbf{%d}" % (k + 1),
            ha="center",
            va="baseline",
            fontsize=fs.SMALL,
            color="white",
            zorder=5,
        )
        ax.text(
            x0 + PAD + 14.0,
            by - 2.8,
            r"\textbf{%s}" % name,
            ha="left",
            va="baseline",
            fontsize=fs.BASE,
            color=fs.INK,
            zorder=5,
        )
        ax.text(
            cx,
            EDGE + PAD + 1.2,
            phrase,
            ha="center",
            va="baseline",
            fontsize=fs.BASE,
            color=fs.INK2,
            zorder=5,
        )
        if k < 3:  # the same table, one state later
            ncol = 2 if k == 0 else 3
            left = cx - (W_X + (ncol - 1) * (COL_GAP + W_V)) / 2
            content(left)
            head(left, W_X, "$x$")
            xv = left + W_X + COL_GAP
            if k > 0:
                values(xv, f_col, VERDICT)
                head(xv, W_V, "$f(x)$")
                xv += W_V + COL_GAP
            values(xv, y_anchor if k == 2 else ("hidden",) * ROWS, GOLD)
            head(xv, W_V, "$y$")
            ax.add_patch(
                Polygon(
                    [
                        (x0 + CW + GAP / 2 - 3.0, TAB_BOT + TAB_H / 2 + 4.8),
                        (x0 + CW + GAP / 2 - 3.0, TAB_BOT + TAB_H / 2 - 4.8),
                        (x0 + CW + GAP / 2 + 3.6, TAB_BOT + TAB_H / 2),
                    ],
                    closed=True,
                    fc=fs.MUTED,
                    ec="none",
                    zorder=4,
                )
            )
        else:  # every interval against the truth
            xt = x0 + 0.62 * CW
            ax.plot(
                [xt, xt],
                [TAB_BOT - 1.0, TAB_TOP],
                color=fs.INK,
                lw=1.6,
                zorder=4,
                solid_capstyle="butt",
            )
            ax.text(
                xt,
                HEAD_Y,
                r"\textbf{truth} (from $y$)",
                ha="center",
                va="baseline",
                fontsize=fs.BASE,
                color=fs.INK,
                zorder=5,
            )
            rows = [
                ("oracle only", "engine", TAB_BOT + 0.70 * TAB_H, (6.0, 23.0), 55),
                ("+ anchor", "ppipp", TAB_BOT + 0.27 * TAB_H, (-12.0, 14.0), 51),
            ]
            for label, role, y, (lo, hi), ding in rows:
                col = fs.ROLE[role][1]
                ax.plot(
                    [xt + lo, xt + hi],
                    [y, y],
                    color=fs.fill(col),
                    lw=5.0,
                    solid_capstyle="round",
                    zorder=3,
                )
                mk = fs.ROLE[role][2]  # the role's marker, as in the example figure
                ax.plot(
                    [xt + (lo + hi) / 2],
                    [y],
                    marker=mk,
                    ms=fs.ms(mk),
                    color=col,
                    ls="none",
                    zorder=5,
                    **fs.RING,
                )
                ax.text(
                    x0 + PAD + 2.0,
                    y - 2.7,
                    label,
                    ha="left",
                    va="baseline",
                    fontsize=fs.BASE,
                    color=fs.INK2,
                    zorder=5,
                )
                bx = x0 + CW - PAD - 5.5
                ax.plot(
                    [bx],
                    [y],
                    marker="o",
                    ms=8.4,
                    color=fs.fill(col),
                    ls="none",
                    markeredgecolor="none",
                    zorder=4,
                )
                ax.text(
                    bx,
                    y - 2.3,
                    r"\ding{%d}" % ding,
                    ha="center",
                    va="baseline",
                    fontsize=fs.TINY,
                    color="white",
                    zorder=5,
                )
    fs.save(fig, FIG / "pipeline.pdf")
    print("workflow schematic written")


def fig_tau():
    """Plot the measured effective-sample multiplier against its prediction (tau.pdf).

    The measured multiplier is tau_hat = Var(theta_classical)/Var(theta_PPI++) and the
    prediction is the efficiency law tau = 1/(1-rho^2); there is one point per calibrated cell.

    Reads results/efflaw_fit.jsonl (written by run_efflaw_fit.py; read-only here): the
    1000-anchor without-replacement re-analysis at the main anchor size, plus the log-log
    fit summary. Points are split by rho quartile exactly as in outputs/figures/tau_fit.pdf.
    The identity is the law itself, the fitted line is the evidence, the dotted tau=2 line is
    the factor-two limit of Dorner et al. (proved for judges no more accurate than the
    evaluated model) and the dotted rho^2=1/2 line is where the law crosses it.
    """
    rows = [json.loads(l) for l in open(config.RESULTS_DIR / "efflaw_fit.jsonl")]
    rec = [r for r in rows if "_summary" not in r]
    s = next(r["_summary"] for r in rows if "_summary" in r)
    if not rec:
        return
    hn = str(s["anchor"])
    rho = np.array([r["rho"] for r in rec])
    x = np.array([r["tau_theory"] for r in rec])  # predicted 1/(1-rho^2)
    y = np.array([r["tau_hat"][hn] for r in rec])  # measured variance ratio
    hi = rho >= np.quantile(rho, 0.75)  # same split as tau_fit.pdf

    fig, ax = fs.figure("col", height=2.55)
    # The axes start at 0.85 so the two cells that measure tau-hat just below 1 are not cut;
    # the law, its fit, and the identity start at tau = 1.
    lim = [0.85, max(x.max(), y.max()) * 1.05]
    xs = np.linspace(1.0, lim[1], 100)
    h_lo = ax.scatter(
        x[~hi],
        y[~hi],
        s=25,
        color=TEAL,
        marker="o",
        zorder=3,
        **fs.SRING,
        label=r"lower 3 $\rho$-quartiles",
    )
    h_hi = ax.scatter(
        x[hi],
        y[hi],
        s=30,
        color=BLUE,
        marker="^",
        zorder=3,
        **fs.SRING,
        label=r"top $\rho$-quartile",
    )
    (h_fit,) = ax.plot(
        xs,
        np.exp(s["intercept"]) * xs ** s["slope"],
        color=ORANGE,
        lw=fs.LW,
        zorder=2,
        label=f"fit (slope {s['slope']:.2f}, $R^2$ {s['r2']:.2f})",
    )
    (h_id,) = ax.plot(
        [1.0, lim[1]],
        [1.0, lim[1]],
        ls=fs.DASH,
        color=GRAY,
        lw=fs.LW_REF,
        zorder=2,
        label="identity",
    )
    dots = dict(ls=fs.DOT, color=fs.INK2, lw=fs.LW_GUIDE, zorder=1)
    ax.axhline(2, **dots)  # Dorner et al. factor-two limit
    ax.plot([2, 2], [lim[0], 2], **dots)  # rho^2 = 1/2, up to the law
    ax.text(
        lim[1] - 0.05,
        2.05,
        r"$\tau = 2$ (Dorner et al.)",
        ha="right",
        va="bottom",
        fontsize=fs.SMALL,
        color=fs.INK2,
        bbox=fs.BACK,
    )
    ax.text(
        2.07,
        1.32,
        r"$\rho^2 = 1/2$",
        ha="left",
        va="center",
        fontsize=fs.SMALL,
        color=fs.INK2,
        bbox=fs.BACK,
    )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.grid(True, axis="both")
    ax.set_xlabel(r"predicted $\tau = 1/(1-\rho^2)$")
    ax.set_ylabel(r"measured $\hat\tau$ (variance ratio)")
    fs.legend(
        ax,
        handles=[h_lo, h_hi, h_fit, h_id],
        loc="upper left",
        labelspacing=0.35,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
    )
    fs.save(fig, FIG / "tau.pdf")
    print(
        f"tau: {len(rec)} cells at n={hn}, {(y > 2).sum()} measured / {(x > 2).sum()} predicted "
        f"above tau=2; fit slope {s['slope']:.2f}, R^2 {s['r2']:.2f}"
    )
    return {"x": [float(v) for v in x], "y": [float(v) for v in y]}


if __name__ == "__main__":
    fig_anchor()
    fig_frontier()
    fig_pipeline()
    fig_tau()
    print("figures ->", FIG)
