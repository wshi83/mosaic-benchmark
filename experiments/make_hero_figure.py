"""Generate the hero figure, the two-panel main result.

Reads results/debias.jsonl, efficiency.jsonl, wsr_buckets.jsonl and cell_coverage.json, and
writes outputs/figures/hero.pdf.

(a) Signed oracle-label gap of the 61 (condition, model) cells, one row per modality and
    vendor in a deterministic beeswarm layout, colored by vendor and marked by model tier
    within the vendor (small: circle, mid: square, top: diamond), with the |gap| <= 5 pt
    band shaded.
(b) Coverage of the true count at a 100-row anchor, as horizontal bars in two groups (no
    gold labels, 100-row gold anchor): the oracle-relative eps = 5% tolerance band read as
    a ground-truth guarantee (analytic, the tolerance-band row of
    outputs/tables/restore.tex); the naive census interval (a fixed function of the census,
    so its bar is the share of the 61 cells it covers, with a Clopper-Pearson interval over
    cells); the classical anchor-only interval; PPI++; and the WSR interval (pooled over
    prevalence buckets). Bars are cell means and their error bars are 95% cluster-bootstrap
    intervals over the 14 conditions from results/cell_coverage.json (the rows of
    outputs/tables/cell_coverage.tex), because the models of a condition share their anchor
    draws.

Usage:
    python -m experiments.make_hero_figure
"""

import json

import numpy as np

from experiments import figstyle as fs
from mosaic import config

FIG = config.FIGURES_DIR / "hero.pdf"

MODALITY = [
    ("text", ("amazon", "civil", "clinc", "goemotions", "massive")),
    ("image", ("coco", "inat", "places")),
    ("video", ("k400", "msrvtt")),
    ("audio", ("speech", "urban", "cremad")),
]

# Model tier within a vendor -> (legend label, marker, scatter area in pt^2); gpt-audio keeps
# its own role marker.
TIER = [
    ("small", ("nano/Haiku", "o", 21)),
    ("mid", ("mini/Sonnet", "s", 18)),
    ("top", ("gpt-5.5/Opus", "D", 15)),
]
AUDIO_SIZE = 21  # scatter area (pt^2) of the gpt-audio triangle
SWARM_D = 5.4  # minimum center distance between swarm markers (pt)

# Monte-Carlo draws per cell behind each coverage (reproduce_all.sh / run_lambda_wsr.py).
# naive_coverage is a deterministic census check (0 or 1 per cell), so its n is the cell count.
REPS_DEBIAS, REPS_EFF, REPS_WSR = 400, 400, 200

# Cells called out with a leader line in (a): (condition, model) -> label.
CALLOUTS = {
    ("civil_comments_threat", "claude-opus-4-8"): "Opus / threat",
    ("civil_comments_threat", "claude-haiku-4-5"): "Haiku / threat",
    ("coco_person", "claude-haiku-4-5"): "Haiku / COCO person",
}


def modality(cond):
    for name, prefixes in MODALITY:
        if cond.startswith(prefixes):
            return name
    raise ValueError(f"unmapped modality for condition {cond!r}; add its prefix to MODALITY")


# Rows of (a): each modality, split by vendor (only OpenAI has video and audio cells).
GROUPS = [
    ("text", "openai"),
    ("text", "anthropic"),
    ("image", "openai"),
    ("image", "anthropic"),
    ("video", "openai"),
    ("audio", "openai"),
]


def vendor(model):
    return "anthropic" if model.startswith("claude") else "openai"


def vendor_role(model):
    if model.startswith("gpt-audio"):
        return "gpt_audio"
    return "openai" if model.startswith("gpt") else "anthropic"


def tier(model):
    if any(k in model for k in ("nano", "haiku")):
        return "small"
    if any(k in model for k in ("mini", "sonnet")):
        return "mid"
    if any(k in model for k in ("gpt-5.5", "opus")):
        return "top"
    raise ValueError(f"unmapped tier for model {model!r}; add it to tier()")


def cell_mean(covs, reps):
    """Return the mean of per-cell coverages, in percent.

    Asserts that every coverage is a multiple of 1/`reps`, the draws per cell behind it.
    """
    hits = np.asarray(covs) * reps
    assert np.allclose(hits, np.round(hits), atol=1e-6), "coverage granularity != 1/reps"
    return 100 * float(np.mean(covs))


def cluster_ci(cc, mean, estimator, source, reps):
    """Return the 95% cluster-bootstrap interval (over conditions) of a bar, in percent.

    The interval is read from the matching row of results/cell_coverage.json, at the 100-row
    anchor. The function asserts that the mean of that row is the bar that is drawn.

    Args:
        cc: The parsed results/cell_coverage.json.
        mean: The value of the bar in percent, as computed in main().
        estimator: The `estimator` field of the row.
        source: A substring of the `source` field of the row, such as "debias".
        reps: The `reps_per_cell` field of the row.

    Returns:
        The lower and upper end of the interval, in percent.
    """
    (row,) = [
        r
        for r in cc["rows"]
        if r["estimator"] == estimator
        and r["n"] == 100
        and source in r["source"]
        and r["reps_per_cell"] == reps
    ]
    assert abs(100 * row["mean"] - mean) < 1e-6, (estimator, row["mean"], mean)
    return 100 * row["cluster_lo"], 100 * row["cluster_hi"]


def main():
    fs.setup()
    deb = [json.loads(l) for l in (config.RESULTS_DIR / "debias.jsonl").read_text().splitlines()]
    eff = [
        json.loads(l) for l in (config.RESULTS_DIR / "efficiency.jsonl").read_text().splitlines()
    ]
    wsr = [
        json.loads(l) for l in (config.RESULTS_DIR / "wsr_buckets.jsonl").read_text().splitlines()
    ]
    cc = json.loads((config.RESULTS_DIR / "cell_coverage.json").read_text())

    fig, (axA, axB) = fs.figure(
        "full", height=2.6, ncols=2, gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    # The frame of (b) first: its tick labels size the layout of both panels.
    names = [
        "tolerance band (misread)",
        fs.ROLE["naive"][0],
        fs.ROLE["classical"][0],
        "PPI++",
        fs.ROLE["wsr"][0],
    ]
    ypos = [5.55, 4.55, 2.55, 1.55, 0.55]  # two groups: oracle only / gold anchor
    axB.set_xlim(0, 111)
    axB.set_ylim(0.05, 6.65)
    axB.set_xticks(range(0, 101, 20))
    axB.set_yticks(ypos, names)
    axB.set_xlabel(r"gold-count coverage (\%)")
    axB.grid(False)
    axB.grid(True, axis="x")
    axB.tick_params(axis="y", length=0)
    fs.panel_title(axB, "(b) A 100-row gold anchor restores coverage")

    # Panel (a): signed-bias beeswarm, one row per (modality, vendor).
    XLIM = (-50, 44)
    axA.set_xlim(*XLIM)
    axA.set_xticks(range(-40, 41, 10))
    mods = list(dict.fromkeys(m for m, _ in GROUPS))
    axA.set_yticks(range(len(mods)), mods)  # placeholders; moved to the row centers below
    axA.set_xlabel("signed oracle $-$ label bias (pt)")
    fs.panel_title(axA, "(a) Oracle bias is systematic and two-signed")
    axA.grid(False)
    axA.grid(True, axis="x")
    axA.tick_params(axis="y", length=0)
    axA.spines["left"].set_visible(False)
    # The frame is final here: freeze it, then measure the axes and lay the swarm out in points.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    box = axA.get_window_extent()
    Wpt, Hpt = box.width * 72 / fig.dpi, box.height * 72 / fig.dpi
    x2pt = Wpt / (XLIM[1] - XLIM[0])
    cells = {
        g: [r for r in deb if (modality(r["condition"]), vendor(r["model"])) == g] for g in GROUPS
    }
    assert sum(map(len, cells.values())) == len(deb), "a cell falls outside every row"
    offs = {
        g: fs.swarm(np.array([r["signed_bias"] * 100 * x2pt for r in cells[g]]), SWARM_D)
        for g in GROUPS
    }
    TOP, BOTTOM, MIN_ROW, INNER = 11.0, 2.0, 12.0, 1.0  # pt: label strip, floor, row, vendor gap
    need = {g: max(MIN_ROW, offs[g].max() - offs[g].min() + SWARM_D + 1.5) for g in GROUPS}
    n_inner = len(GROUPS) - len(mods)
    gap = (Hpt - TOP - BOTTOM - sum(need.values()) - INNER * n_inner) / (len(mods) - 1)
    assert gap >= 3.0, f"swarm does not fit: gap {gap:.1f} pt; shrink SWARM_D or grow the figure"
    center, edges, y, prev = {}, [], Hpt - TOP, None
    for g in GROUPS:
        if prev is not None:
            if g[0] == prev[0]:
                y -= INNER
            else:
                edges.append(y - gap / 2)
                y -= gap
        center[g] = y - need[g] / 2 - (offs[g].max() + offs[g].min()) / 2
        y -= need[g]
        prev = g
    axA.set_ylim(0, Hpt)
    mid = {
        m: np.mean([center[g] + (offs[g].max() + offs[g].min()) / 2 for g in GROUPS if g[0] == m])
        for m in mods
    }
    axA.set_yticks([mid[m] for m in mods], mods)
    for e in edges:  # hairline between modality groups
        axA.axhline(e, color=fs.GRID, lw=0.8, zorder=1)
    fs.band(axA, -5, 5)
    axA.axvline(0, ymax=(Hpt - TOP + 2) / Hpt, color=fs.AXIS, lw=0.9, zorder=2)
    axA.text(
        0,
        Hpt - 1.0,
        r"$\pm$5 pt",
        ha="center",
        va="top",
        fontsize=fs.SMALL,
        color=fs.INK2,
        zorder=4,
    )
    xy = {}
    for g in GROUPS:
        for r, dy in zip(cells[g], offs[g]):
            x, yy = r["signed_bias"] * 100, center[g] + dy
            xy[(r["condition"], r["model"])] = (x, yy)
            role = vendor_role(r["model"])
            if role == "gpt_audio":
                marker, size = fs.ROLE[role][2], AUDIO_SIZE
            else:
                _, marker, size = dict(TIER)[tier(r["model"])]
            axA.scatter(x, yy, s=size, color=fs.ROLE[role][1], marker=marker, zorder=3, **fs.SRING)
    n_out = sum(abs(r["signed_bias"]) > 0.05 for r in deb)
    # The three extreme cells, labeled in ink with thin leader lines.
    place = {
        "Opus / threat": ((3, 8.0), "left", "bottom"),
        "Haiku / threat": ((5, -7.5), "left", "top"),
        "Haiku / COCO person": ((4, 7.5), "right", "bottom"),
    }
    for key, label in CALLOUTS.items():
        (dx, dy), ha, va = place[label]
        fs.callout(
            axA,
            label,
            xy[key],
            (dx, dy),
            ha=ha,
            va=va,
            textcoords="offset points",
            zorder=4,
            back=True,
        )
    axA.text(
        XLIM[1] - 0.6,
        Hpt - 1.0,
        f"{n_out} of {len(deb)} cells outside $\\pm$5 pt",
        ha="right",
        va="top",
        fontsize=fs.SMALL,
        color=fs.INK2,
        zorder=4,
    )
    # The vendor of each row, named in ink at the right end of the two text rows (no text
    # cell lies right of +10 pt), so the vendor never depends on hue alone.
    for g in (("text", "openai"), ("text", "anthropic")):
        yc = center[g] + (offs[g].max() + offs[g].min()) / 2
        t = axA.text(
            XLIM[1] - 0.6,
            yc,
            fs.ROLE[g[1]][0],
            ha="right",
            va="center",
            fontsize=fs.SMALL,
            color=fs.INK2,
            zorder=4,
        )
        fig.canvas.draw()
        x0 = axA.transData.inverted().transform(t.get_window_extent())[0, 0]
        axA.scatter(
            x0 - 6.5 / x2pt, yc, s=21, color=fs.ROLE[g[1]][1], marker="o", zorder=4, **fs.SRING
        )
    assert all(x < 10 for (c, m), (x, _) in xy.items() if modality(c) == "text")
    # Tier (shape) key in the empty lower-right corner of the video/audio rows.
    tier_keys = [(l, mk) for _, (l, mk, _) in TIER] + [
        (fs.ROLE["gpt_audio"][0], fs.ROLE["gpt_audio"][2])
    ]
    tiers = [
        fs.handle(
            None, l, ls="none", marker=mk, color=fs.C["gray"], markersize=fs.ms(mk), **fs.RING
        )
        for l, mk in tier_keys
    ]
    kw = dict(
        labelspacing=0.2,
        handletextpad=0.25,
        handlelength=0.9,
        borderaxespad=0.0,
        borderpad=0.45,
        alignment="left",
        back=True,
    )
    leg2 = fs.legend(axA, handles=tiers, title="model tier", loc="lower right", **kw)
    fig.canvas.draw()
    inv = axA.transData.inverted()
    lo_pts = [v for k, v in xy.items() if modality(k[0]) in ("video", "audio")]
    b2 = inv.transform(leg2.get_window_extent())
    assert all(not (b2[0, 0] - 1.5 <= px <= b2[1, 0]) for px, _ in lo_pts), (
        "the tier key covers a video/audio cell"
    )

    # Panel (b): the trust ladder.
    cert = 7.0  # analytic coverage of the misread tolerance band: 4/61, rounded as in restore.tex
    naive_hits = sum(r["naive_coverage"] for r in deb)
    naive = 100 * naive_hits / len(deb)
    assert cc["naive"]["cells_covered"] == naive_hits and cc["naive"]["n_cells"] == len(deb)
    naive_lo, naive_hi = 100 * cc["naive"]["cp_lo"], 100 * cc["naive"]["cp_hi"]
    classical = cell_mean([r["classical_cov"] for r in eff], REPS_EFF)
    cl_lo, cl_hi = cluster_ci(cc, classical, "classical", "efficiency", REPS_EFF)
    ppipp = cell_mean([r["ppi"]["100"]["coverage"] for r in deb], REPS_DEBIAS)
    pp_lo, pp_hi = cluster_ci(cc, ppipp, "ppipp", "debias", REPS_DEBIAS)
    wsr_hits = np.array([b["wsr_cov"] * b["n_cells"] * REPS_WSR for b in wsr])
    assert np.allclose(wsr_hits, np.round(wsr_hits), atol=1e-6), (
        "wsr coverage granularity != 1/reps"
    )
    n_wsr = sum(b["n_cells"] for b in wsr) * REPS_WSR
    wsr_cov = 100 * wsr_hits.sum() / n_wsr
    wsr_lo, wsr_hi = cluster_ci(cc, wsr_cov, "wsr", "wsr_buckets", REPS_WSR)

    vals = [cert, naive, classical, ppipp, wsr_cov]
    los = [None, naive_lo, cl_lo, pp_lo, wsr_lo]
    his = [None, naive_hi, cl_hi, pp_hi, wsr_hi]
    cols = [
        fs.ROLE["engine"][1],
        fs.ROLE["naive"][1],
        fs.ROLE["classical"][1],
        fs.ROLE["ppipp"][1],
        fs.ROLE["wsr"][1],
    ]
    bars = axB.barh(ypos, vals, height=0.56, zorder=2, **fs.bar_style(cols[0]))
    for bar, c in zip(bars, cols):
        bar.set_facecolor(fs.fill(c))
    bars[0].set(hatch="/////")  # analytic, not an interval: striped fill
    for i in range(1, 5):  # caps only where the interval is wide
        cap = 2.2 if his[i] - los[i] > 4 else 0.0
        axB.errorbar(
            vals[i],
            ypos[i],
            xerr=[[vals[i] - los[i]], [his[i] - vals[i]]],
            fmt="none",
            ecolor=fs.INK,
            elinewidth=fs.LW_ERR,
            capsize=cap,
            capthick=fs.LW_ERR,
            zorder=3,
        )
    for i, v in enumerate(vals):
        end = v if his[i] is None else max(v, his[i])
        axB.text(
            end + 1.8,
            ypos[i],
            f"{v:.0f}",
            ha="left",
            va="center",
            fontsize=fs.BASE,
            color=fs.INK,
            bbox=fs.BACK,
        )
    for yh, text in ((6.28, "no gold labels"), (3.28, "100-row gold anchor")):
        axB.text(
            0.8, yh, text, ha="left", va="center", fontsize=fs.SMALL, color=fs.MUTED, bbox=fs.BACK
        )
    axB.axvline(95, ls=fs.DOT, color=fs.INK2, lw=fs.LW_GUIDE, zorder=1.5)
    axB.text(
        93.5,
        6.28,
        r"95\% nominal",
        ha="right",
        va="center",
        fontsize=fs.SMALL,
        color=fs.INK2,
        bbox=fs.BACK,
    )

    fs.save(fig, FIG)
    plotted = {"cells": [(k[0], k[1], v[0]) for k, v in xy.items()], "bars": vals, "n_out": n_out}
    print(
        f"wrote {FIG}: naive={naive:.1f} [{naive_lo:.1f},{naive_hi:.1f}] "
        f"classical={classical:.1f} [{cl_lo:.1f},{cl_hi:.1f}] "
        f"ppipp={ppipp:.1f} [{pp_lo:.1f},{pp_hi:.1f}] wsr={wsr_cov:.1f} [{wsr_lo:.1f},{wsr_hi:.1f}]"
    )
    return plotted


if __name__ == "__main__":
    main()
