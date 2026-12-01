"""Generate the anchor-robustness figure: non-uniform anchors and anchors with noisy labels.

Reads results/anchor_design.jsonl and results/anchor_noise.jsonl and writes
outputs/figures/anchor_robustness.pdf. The script is offline and reads only these two files;
the style comes from experiments/figstyle.py.

(a) Non-representative anchors (results/anchor_design.jsonl): PPI++ count-CI coverage at
    a 100-row anchor, mean over the 61 (condition, model) cells, when the gold anchor is
    drawn uniformly, under a prevalence skew k in {2, 4, 8}, or under the easy-row skew.
    Each sampling scheme has one pair of bars: the unweighted rectifier (orange) and the
    inverse-probability-weighted one (teal). The means mirror the summary_A record of
    run_anchor_design.py (mean of unw_cov and ipw_cov over cells) and are asserted against
    the stored record.
(b) Anchor-label noise (results/anchor_noise.jsonl): on the two Civil Comments
    conditions at n = 100, PPI++ coverage of the consensus count (teal bar) and of the
    anchor's own-convention count (blue bar) when the anchor is labeled by the multi-rater
    consensus, a majority of three simulated raters, or a single rater. The means mirror
    agg() of run_anchor_noise.write_table (mean over the 6 oracles).

Both panels are bar charts on one coverage scale that starts at zero, with every value
printed on its bar and the two series named inside the first pair of bars.

Usage:
    python -m experiments.make_anchor_robustness_figure
"""

import json
from collections import defaultdict

import numpy as np

from experiments import figstyle as fs
from mosaic import config

FIG = config.FIGURES_DIR / "anchor_robustness.pdf"
DESIGN = config.RESULTS_DIR / "anchor_design.jsonl"
NOISE = config.RESULTS_DIR / "anchor_noise.jsonl"

# Sampling scheme key -> tick label, in the order of outputs/tables/anchor_design.tex.
SCENARIOS = [
    ("uniform", "uniform"),
    ("prev_k2", r"skew $2\times$"),
    ("prev_k4", r"skew $4\times$"),
    ("prev_k8", r"skew $8\times$"),
    ("easy", "easy rows"),
]
CONDS = [("civil_comments_toxic", "civil/toxic"), ("civil_comments_threat", "civil/threat")]
ANCHORS = [100, 200]
PROTO = [("consensus", "consensus"), ("maj3", "majority\nof 3"), ("single", "single\nrater")]
UNW, IPW = fs.C["orange"], fs.ROLE["ppipp"][1]  # unweighted vs IPW-corrected rectifier
CONS, OWN = fs.ROLE["ppipp"][1], fs.C["blue"]  # (b): consensus count vs the anchor's own
NOMINAL = 95.0
BAR = 0.38  # bar width in group units (two bars per group)


def load_design():
    """Return the mean coverage (%) per scenario over the part-A cells.

    The means repeat the summary_A record of run_anchor_design.py and are asserted against it.
    """
    rows = [json.loads(l) for l in DESIGN.read_text().splitlines()]
    acc = defaultdict(lambda: {"unw": [], "ipw": []})
    for r in rows:
        if r.get("arm") == "A":
            acc[r["scenario"]]["unw"].append(r["unw_cov"])
            acc[r["scenario"]]["ipw"].append(r["ipw_cov"])
    summ = {
        s: {
            "ncell": len(d["unw"]),
            "unw": 100 * float(np.mean(d["unw"])),
            "ipw": 100 * float(np.mean(d["ipw"])),
        }
        for s, d in acc.items()
    }
    stored = next(r for r in rows if r.get("arm") == "summary_A")
    for s, d in summ.items():
        assert abs(d["unw"] - 100 * stored[s]["unw_cov"]) < 1e-9, (
            f"{s}: unw_cov drifted from summary_A"
        )
        assert abs(d["ipw"] - 100 * stored[s]["ipw_cov"]) < 1e-9, (
            f"{s}: ipw_cov drifted from summary_A"
        )
        assert d["ncell"] == stored[s]["ncell"]
    return summ


def load_noise():
    """Load the anchor-noise means per (condition, n, protocol).

    The means are computed as in agg() of run_anchor_noise.write_table.

    Returns:
        A dict (condition, n, protocol) -> mean PPI++ coverage (%) of the consensus count and of
        the anchor's own-convention count, plus mean signed bias in rows; and the number of
        replicates per cell, or None if the records disagree on it.
    """
    rows = [json.loads(l) for l in NOISE.read_text().splitlines()]
    out = {}
    for cond, _ in CONDS:
        for n in ANCHORS:
            for p, _ in PROTO:
                v = [
                    r["ppipp"]
                    for r in rows
                    if r["condition"] == cond and r["n"] == n and r["protocol"] == p
                ]
                out[(cond, n, p)] = {
                    "ncell": len(v),
                    "cov": 100 * float(np.mean([x["coverage"] for x in v])),
                    "own": 100 * float(np.mean([x["coverage_own"] for x in v])),
                    "bias": float(np.mean([x["mean_bias"] for x in v])),
                }
    reps = {r["reps"] for r in rows}
    return out, reps.pop() if len(reps) == 1 else None


def bars(ax, x, v, color):
    """Draw one filled bar per x with its value printed above it."""
    ax.bar(x, v, BAR, zorder=3, **fs.bar_style(color))
    for xi, vi in zip(x, v):
        ax.annotate(
            f"{vi:.0f}",
            (xi, vi),
            (0, 1.6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fs.SMALL,
            color=fs.INK,
            zorder=5,
            bbox=fs.BACK,
        )


def inside(ax, x, text, color):
    """Name a series inside its first bar (text reads upward from the baseline)."""
    ax.annotate(
        text,
        (x, 0),
        (0, 3.0),
        textcoords="offset points",
        ha="center",
        va="bottom",
        rotation=90,
        fontsize=fs.SMALL,
        color=color,
        zorder=6,
    )


def main():
    fs.setup()
    summ = load_design()
    noise, reps = load_noise()
    fig, (axA, axB) = fs.figure(
        "full", height=2.06, ncols=2, gridspec_kw={"width_ratios": [5.0, 6.6]}
    )
    half = BAR / 2 + 0.01

    # (a) How the anchor is sampled.
    x = np.arange(len(SCENARIOS), dtype=float)
    unw = [summ[k]["unw"] for k, _ in SCENARIOS]
    ipw = [summ[k]["ipw"] for k, _ in SCENARIOS]
    bars(axA, x - half, unw, UNW)
    bars(axA, x + half, ipw, IPW)
    inside(axA, x[0] - half, "unweighted", fs.INK)
    inside(axA, x[0] + half, "IPW-weighted", fs.INK)
    axA.set_xticks(x, [lab for _, lab in SCENARIOS])
    axA.set_xlim(-0.62, len(SCENARIOS) - 0.38)
    axA.set_xlabel("how the gold anchor is sampled")
    axA.set_ylabel(r"PPI++ coverage (\%)")
    fs.nominal(axA, NOMINAL, x=0.995, ha="right", back=True)
    fs.panel_title(axA, "(a) Skew breaks PPI++; IPW recovers most")

    # (b) Who labels the anchor.
    n = ANCHORS[0]
    xs, labels, cons, own = [], [], [], []
    for g, (cond, disp) in enumerate(CONDS):
        base = g * (len(PROTO) + 0.55)
        for i, (p, lab) in enumerate(PROTO):
            xs.append(base + i)
            labels.append(lab)
            cons.append(noise[(cond, n, p)]["cov"])
            own.append(noise[(cond, n, p)]["own"])
        axB.annotate(
            disp,
            (base + (len(PROTO) - 1) / 2, 1.0),
            (0, -1.0),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=fs.SMALL,
            color=fs.INK2,
        )
    xs = np.array(xs)
    bars(axB, xs - half, cons, CONS)
    bars(axB, xs + half, own, OWN)
    inside(axB, xs[0] - half, "consensus count", fs.INK)
    inside(axB, xs[0] + half, "anchor's own count", fs.INK)
    axB.set_xticks(xs, labels, linespacing=0.95)
    axB.set_xlim(xs[0] - 0.62, xs[-1] + 0.62)
    axB.set_xlabel(f"who labels the gold anchor ($n = {n}$)")
    axB.set_ylabel(r"PPI++ coverage (\%)")
    fs.nominal(axB, NOMINAL, label=None)
    fs.panel_title(axB, "(b) A single-rater anchor certifies its own convention")

    for ax in (axA, axB):
        ax.set_ylim(0, 116)
        ax.set_yticks(range(0, 101, 25))
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_zorder(4)  # the axis line runs over the foot of the bars
        ax.lines[0].set_zorder(4.5)  # and the nominal guide over their tops
    fs.save(fig, FIG)
    print(f"wrote {FIG}")
    print("(a) mean PPI++ coverage over cells [unweighted -> IPW]:")
    for k, _ in SCENARIOS:
        d = summ[k]
        print(f"    {k:8s} ncell={d['ncell']:<3d} {d['unw']:5.1f}% -> {d['ipw']:5.1f}%")
    print(
        f"(b) anchor noise, {reps} reps/cell, mean over oracles [consensus-count cov / own-count cov / bias rows]:"
    )
    for cond, disp in CONDS:
        for nn in ANCHORS:
            for p, _ in PROTO:
                d = noise[(cond, nn, p)]
                print(
                    f"    {disp:13s} n={nn} {p:9s} ncell={d['ncell']}  {d['cov']:5.1f}% / {d['own']:5.1f}% / {d['bias']:7.1f}"
                )
    return summ, noise


if __name__ == "__main__":
    main()
