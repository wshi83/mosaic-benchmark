"""Generate the group-by calibration figure: coverage of the group-by band by anchor size.

Reads results/groupby_calibration.jsonl and indexes it by condition and anchor size as
make_groupby_calibration_table.py does, so the figure and outputs/tables/gbcalib.tex agree.
Writes outputs/figures/gb_calibration.pdf.

The figure shows the family-wise coverage of the Gaussian max-stat band against the gold
anchor size n for the four group-by conditions (G = 6, 11, 13, 18; one shade of teal each,
light to dark by G), the 95% nominal guide, the anytime-valid WSR band at n = 50 (separate
markers), and a shaded n < 100 region marking the operating rule (use the anytime-valid band
when the anchor is that small).

Usage:
    python -m experiments.make_gb_calibration_figure
"""

import json

from experiments import figstyle as fs
from mosaic import config

RES = config.RESULTS_DIR / "groupby_calibration.jsonl"
FIG = config.FIGURES_DIR / "gb_calibration.pdf"

ORDER = ["cremad_emotion", "clinc_domain", "coco_super", "massive_scenario"]
SHORT = {
    "cremad_emotion": "cremad",
    "clinc_domain": "clinc",
    "coco_super": "coco",
    "massive_scenario": "massive",
}
# Condition -> (legend name as in outputs/tables/gbcalib.tex, modality, marker, line style).
# The colors are in SHADE; marker and line style also tell the conditions apart in grayscale.
LOOK = {
    "cremad_emotion": ("cremad/emo", "audio", "o", "-"),
    "clinc_domain": ("clinc/dom", "text", "^", "-"),
    "coco_super": ("coco/super", "image", "v", "-"),
    "massive_scenario": ("massive/scen", "text", "s", "--"),
}
MS = 3.9  # marker base size (pt): the offset markers of one n sit side by side
# Every line is the joint (max-stat) band, so all four take its teal, light to dark by G.
SHADE = {
    "cremad_emotion": fs.tint(fs.C["teal"], 0.5),
    "clinc_domain": fs.tint(fs.C["teal"], 0.78),
    "coco_super": fs.C["teal"],
    "massive_scenario": "#2E9C7A",
}
# Small horizontal display offset (in n units) so coinciding series stay visible
# (cremad and coco are identical at every n); plotted values are exact.
JITTER = {"cremad_emotion": -4.5, "clinc_domain": -1.5, "coco_super": 1.5, "massive_scenario": 4.5}
RULE_N = 100  # operating rule: anchors smaller than this -> anytime-valid band


def load():
    rows = [json.loads(l) for l in RES.read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["condition"], {})[r["n"]] = r
    ns = sorted({r["n"] for r in rows})
    return by, ns


def main():
    by, ns = load()
    fs.setup()
    fig, ax = fs.figure("col", height=2.4)

    x_lo, x_hi = 28, 222
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(85, 101.2)
    # Operating-rule region (n < 100): use the anytime-valid band. The shading stops short
    # of the n = 100 cluster, whose markers are offset to both sides of 100.
    band_hi = RULE_N + min(JITTER.values()) - 3.5
    fs.band(ax, x_lo, band_hi)
    ax.text(
        (x_lo + band_hi) / 2,
        85.5,
        "$n < 100$: use the\nanytime-valid band",
        ha="center",
        va="bottom",
        fontsize=fs.SMALL,
        color=fs.INK2,
        linespacing=1.15,
    )
    fs.nominal(ax)

    handles = []
    for cond in ORDER:
        d = by[cond]
        G = next(iter(d.values()))["G"]
        name, modality, marker, ls = LOOK[cond]
        look = dict(
            color=SHADE[cond],
            marker=marker,
            markersize=fs.ms(marker, MS),
            linestyle=ls,
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
        xs = [n + JITTER[cond] for n in ns]
        ys = [d[n]["maxstat_cov"] * 100 for n in ns]
        # Lines first, then every marker above every line, so the bundle stays readable.
        ax.plot(xs, ys, zorder=2.5, **{**look, "marker": "none"})
        ax.plot(xs, ys, zorder=3, **{**look, "linestyle": "none"})
        handles.append(fs.handle(None, f"{modality}: {name}, $G = {G}$", **look))
        # WSR band at n=50 (separate markers, shared role style).
        wsr = d[50]["wsr_cov"] * 100
        ax.plot(
            [50 + JITTER[cond]],
            [wsr],
            linestyle="none",
            zorder=4,
            **{
                **fs.style("wsrband", with_label=False, line=False),
                "markersize": fs.ms("D", 3.6),
                "markeredgewidth": 0.6,
            },
        )

    # WSR label in ink, under its markers (all four conditions cover 100% at n=50).
    wsr50 = {c: by[c][50]["wsr_cov"] * 100 for c in ORDER}
    lo, hi = min(wsr50.values()), max(wsr50.values())
    wsr_txt = f"{lo:g}\\%" if lo == hi else f"{lo:g}--{hi:g}\\%"
    ax.annotate(
        f"WSR band: {wsr_txt}\n(all four)",
        xy=(x_lo, lo),
        xytext=(4, -6),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=fs.SMALL,
        color=fs.INK2,
        linespacing=1.15,
    )

    # The four lines converge from n = 100 on, so they are keyed in the empty lower right.
    fs.legend(ax, handles=handles, loc="lower right", handlelength=2.55, borderaxespad=0.6)
    ax.set_xticks(ns)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_xlabel("gold anchor size $n$")
    ax.set_ylabel(r"simultaneous coverage (\%)")
    fs.panel_title(ax, "Gaussian band: under-covers at $n = 50$, over-covers beyond")
    fs.save(fig, FIG)

    # The numbers behind the figure and the width premium of the WSR band, printed for reference.
    print(f"wrote {FIG}")
    for cond in ORDER:
        d = by[cond]
        G = d[ns[0]]["G"]
        covs = "  ".join(f"n={n}: {d[n]['maxstat_cov'] * 100:.2f}" for n in ns)
        prem = d[50]["wsr_width"] / d[50]["maxstat_width"]
        print(
            f"{SHORT[cond]:8s} G={G:2d}  max-stat {covs}  | WSR@50 {wsr50[cond]:.2f}"
            f"  width premium@50 {prem:.2f}x"
        )
    for n in ns:
        vals = [by[c][n]["maxstat_cov"] * 100 for c in ORDER]
        print(f"max-stat range at n={n}: {min(vals):.2f}-{max(vals):.2f}")
    prems = [by[c][50]["wsr_width"] / by[c][50]["maxstat_width"] for c in ORDER]
    print(f"WSR/max-stat width premium at n=50: {min(prems):.2f}-{max(prems):.2f}x")


if __name__ == "__main__":
    main()
