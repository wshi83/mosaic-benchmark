"""Generate the convention figure: the oracle-label gap moves with the labeling convention.

Reads results/threshold.jsonl, results/human.jsonl and results/prompt_abl.jsonl and writes
outputs/figures/convention.pdf.

(a) Threshold sweep: signed oracle bias (pt) vs the gold threshold eta for three oracles, as
    two small multiples on one y-axis (civil/toxic left, civil/threat right) with the oracles
    labeled on their curves; the curves cross zero as the convention moves while PPI++
    coverage stays at nominal (results/threshold.jsonl, the loader of
    make_threshold_table.py).
(b) Where humans disagree: per oracle, accuracy vs the human-majority label on rows where
    raters agree (teal bar) and where they split (orange bar), for the two Civil Comments
    conditions (results/human.jsonl, the three oracles of make_human_table.py).
(c) Prompt wording: signed bias of the five paraphrases (dots; band = range, tick = mean)
    and of the 0/2/4-shot prompts (triangles, left to right) for the toxicity and the easy
    amazon predicate, gpt-5.4-nano oracle (results/prompt_abl.jsonl,
    run_prompt_ablations.py).

Usage:
    python -m experiments.make_convention_figure
"""

import json
from collections import defaultdict

import numpy as np

from experiments import figstyle as fs
from mosaic import config

FIG = config.FIGURES_DIR / "convention.pdf"

# Oracle -> (short label, color, marker): the model coding that figstyle gives every figure
# (hue = vendor, shape = tier), so each oracle looks as it does in outputs/figures/hero.pdf.
ORACLE = {
    "gpt-5.4-nano": ("nano", fs.ROLE["cheap"][1], fs.ROLE["cheap"][2]),
    "gpt-5.5": ("gpt-5.5", fs.ROLE["premium"][1], fs.ROLE["premium"][2]),
    "claude-opus-4-8": ("Opus", fs.ROLE["opus"][1], fs.ROLE["opus"][2]),
}
MODELS = list(ORACLE)

# (a) mirrors make_threshold_table.py.
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7]
CONDS_A = ["civil/toxic", "civil/threat"]
# (b) mirrors make_human_table.py (same three oracles, same two conditions).
CONDS_B = [("civil_comments/toxic", "civil/toxic"), ("civil_comments/threat", "civil/threat")]
# (c) mirrors run_prompt_ablations.py.
CONDS_C = [("civil_comments/toxic", "civil/toxic"), ("amazon/dissatisfied", "amazon/dissatisfied")]
SHOTS = (0, 2, 4)

YLIM_A = (-56, 52)  # leaves the header line of (a) free of curves
EDGE = 7.0  # header line / note line of (a): distance from the top / bottom
PAD = 3.0  # headers and notes start this far from the left edge
BAR = 0.38  # bar width of (b) in group units (two bars per oracle)
AGREE, SPLIT = fs.C["teal"], fs.C["orange"]  # (b): rows where raters agree / split
BACK = dict(fc="white", ec="none", pad=0.6)  # white backing: no grid line through a text


def load(name):
    return [json.loads(l) for l in (config.RESULTS_DIR / name).read_text().splitlines()]


def label_curves(ax, x, curves, y2pt, near=9.0):
    """Label the curves directly at x.

    A curve on its own is labeled above it. Two curves closer than `near` pt are labeled on
    either side of the pair, the upper one above and the lower one below, so each name sits
    next to its own curve.

    Args:
        ax: Axes that hold the curves.
        x: Data x at which the labels are placed.
        curves: The curves, as [(label, y at x)].
        y2pt: Points per data unit of the y axis.
        near: Distance in points below which two curves count as a pair.
    """
    curves = sorted(curves, key=lambda c: -c[1])
    groups = [[curves[0]]]
    for c in curves[1:]:
        if (groups[-1][-1][1] - c[1]) * y2pt < near:
            groups[-1].append(c)
        else:
            groups.append([c])
    kw = dict(textcoords="offset points", ha="center", fontsize=fs.SMALL, color=fs.INK, bbox=BACK)
    for g in groups:
        assert len(g) <= 2, "three coincident curves need another labeling rule"
        ax.annotate(g[0][0], xy=(x, g[0][1]), xytext=(0, 6.0), va="baseline", **kw)
        if len(g) == 2:
            ax.annotate(g[1][0], xy=(x, g[1][1]), xytext=(0, -4.5), va="top", **kw)


def main():
    fs.setup()
    fig = fs.plt.figure(figsize=(fs.FULL_W, 2.2), layout="constrained")
    outer = fig.add_gridspec(1, 3, width_ratios=[2.3, 1.9, 1.6])
    inner = outer[0].subgridspec(1, 2, wspace=0.03)
    axA = fig.add_subplot(inner[0])
    axA2 = fig.add_subplot(inner[1], sharey=axA)
    axB = fig.add_subplot(outer[1])
    axC = fig.add_subplot(outer[2])
    out = {}

    # Set everything that sizes the layout (titles, axis labels, tick labels), then solve it once.
    fs.panel_title(axA, "(a) Bias flips sign with the gold threshold")
    fs.panel_title(axB, "(b) Oracles fail where raters split")
    fs.panel_title(axC, "(c) Wording moves the bias")
    for ax in (axA, axA2):
        ax.set_xlim(0.27, 0.73)
        ax.set_xticks(TAUS)
        ax.set_ylim(*YLIM_A)
        ax.set_yticks(range(-40, 41, 20))
    axA.set_ylabel("signed bias (pt)")
    axA2.tick_params(axis="y", left=False, labelleft=False)
    axA2.spines["left"].set_visible(False)
    axA.set_xlabel(r"gold threshold $\eta$ (rater fraction)")
    half = BAR / 2 + 0.01
    xs = [g * (len(MODELS) + 0.5) + i for g in range(len(CONDS_B)) for i in range(len(MODELS))]
    axB.set_xticks(xs, [ORACLE[m][0] for m in MODELS] * len(CONDS_B))
    axB.set_xlim(xs[0] - 0.62, xs[-1] + 0.62)
    axB.set_ylim(0, 118)
    axB.set_yticks(range(0, 101, 25))
    axB.tick_params(axis="x", length=0)
    axB.spines["bottom"].set_zorder(4)  # the axis line runs over the foot of the bars
    axB.set_ylabel(r"accuracy vs.\ human majority (\%)")
    YC = (-36, 27)
    axC.set_ylim(*YC)
    axC.set_yticks(range(-30, 21, 10))
    axC.set_xlim(-0.62, 1.62)
    axC.set_xticks([0, 1], [disp for _, disp in CONDS_C])
    axC.tick_params(axis="x", length=0)
    axC.set_ylabel("signed bias of nano (pt)")
    fig.canvas.draw()
    fig.set_layout_engine("none")  # freeze: nothing below moves an axes
    pt = 72 / fig.dpi
    H = axA.get_window_extent().height * pt
    box, box2 = axA.get_position(), axA2.get_position()
    axA.xaxis.label.set_x(((box.x0 + box2.x1) / 2 - box.x0) / box.width)  # under the pair

    # (a) Threshold sweep, one small multiple per condition.
    bias = defaultdict(dict)
    cov = defaultdict(list)
    for r in load("threshold.jsonl"):
        bias[(r["condition"], r["model"])][r["tau"]] = r["signed_bias"]
        cov[(r["condition"], r["model"])].append(r["ppi_cov"])
    y2pt = H / (YLIM_A[1] - YLIM_A[0])  # pt per bias point
    for ax, cond in zip((axA, axA2), CONDS_A):
        fs.zero_line(ax)
        ax.annotate(
            cond,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(PAD, -EDGE),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=fs.SMALL,
            color=fs.INK2,
        )
        curves = []
        for m in MODELS:
            lab, col, mk = ORACLE[m]
            y = [bias[(cond, m)][t] * 100 for t in TAUS]
            ax.plot(
                TAUS, y, color=col, lw=fs.LW, marker=mk, markersize=fs.ms(mk), zorder=3, **fs.RING
            )
            out[f"a/{cond}/{lab}"] = [round(v, 1) for v in y]
            assert (YLIM_A[1] - max(y)) * y2pt > EDGE + 6, "a curve reaches the header line"
            curves.append((lab, y[1]))
        label_curves(ax, TAUS[1], curves, y2pt)  # on the flat part of each curve
    covs = [c for cond in CONDS_A for m in MODELS for c in cov[(cond, m)]]
    cmin, cmax = 100 * min(covs), 100 * max(covs)
    out["a/ppi_cov_range"] = (round(cmin, 1), round(cmax, 1))
    for cond in CONDS_A:  # the overall range must hold in each condition
        c = [100 * v for m in MODELS for v in cov[(cond, m)]]
        assert f"{min(c):.0f}–{max(c):.0f}" == f"{cmin:.0f}–{cmax:.0f}", (
            "range is not per-condition"
        )

    # (b) Bars: accuracy where raters agree (teal) vs split (orange).
    recs = load("human.jsonl")
    for g, (cond, disp) in enumerate(CONDS_B):
        base = g * (len(MODELS) + 0.5)
        for i, m in enumerate(MODELS):
            lab, col, _ = ORACLE[m]
            r = next(r for r in recs if r["condition"] == cond and r["model"] == m)
            agree, split = 100 * r["acc_high_agree"], 100 * r["acc_ambiguous"]
            x = base + i
            axB.bar(x - half, agree, BAR, zorder=3, **fs.bar_style(AGREE))
            axB.bar(x + half, split, BAR, zorder=3, **fs.bar_style(SPLIT))
            for xv, v in ((x - half, agree), (x + half, split)):
                axB.annotate(
                    f"{v:.0f}",
                    (xv, v),
                    (0, 1.6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=fs.SMALL,
                    color=fs.INK,
                    zorder=5,
                )
            out[f"b/{disp}/{lab}"] = (round(agree, 1), round(split, 1))
        axB.annotate(
            disp,
            (base + (len(MODELS) - 1) / 2, 1.0),
            (0, -1.0),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=fs.SMALL,
            color=fs.INK2,
        )
    kw = dict(
        textcoords="offset points",
        ha="center",
        va="bottom",
        rotation=90,
        fontsize=fs.SMALL,
        zorder=6,
    )
    axB.annotate("raters agree", (xs[0] - half, 0), (0.3, 3.0), color=fs.INK, **kw)
    axB.annotate("raters split", (xs[0] + half, 0), (0.3, 3.0), color=fs.INK, **kw)
    agrees = [100 * r["acc_high_agree"] for r in recs if r["model"] in ORACLE]
    splits = [100 * r["acc_ambiguous"] for r in recs if r["model"] in ORACLE]
    out["b/agree_range"] = (round(min(agrees), 1), round(max(agrees), 1))
    out["b/split_range"] = (round(min(splits), 1), round(max(splits), 1))

    # (c) Prompt wording: five paraphrases and the 0/2/4-shot prompts.
    pa = load("prompt_abl.jsonl")
    para = {r["condition"]: r for r in pa if r["ablation"] == "paraphrase"}
    shots = {(r["condition"], r["n_shot"]): r for r in pa if r["ablation"] == "fewshot"}
    nano = ORACLE["gpt-5.4-nano"][1]
    SHOT = dict(marker="^", color=nano, markersize=fs.ms("^"), ls="none", **fs.RING)
    fs.zero_line(axC)
    boxC = axC.get_window_extent()
    x2pt = boxC.width * pt / 2.24  # pt per x unit
    y2ptC = boxC.height * pt / (YC[1] - YC[0])  # pt per bias point
    LEFT, RIGHT = -0.17, 0.25  # wordings | few-shot prompts
    for g, (cond, disp) in enumerate(CONDS_C):
        p = para[cond]
        b = [100 * v for v in p["biases"]]
        mean, std = 100 * p["bias_mean"], 100 * p["bias_std"]
        xw = g + LEFT
        axC.plot(
            [xw, xw],
            [min(b), max(b)],
            color=fs.tint(nano, 0.32),
            lw=13,
            solid_capstyle="butt",
            zorder=1,
        )
        order = np.argsort(b)
        off = np.zeros(len(b))
        off[order] = fs.swarm([b[i] * y2ptC for i in order], d=fs.MS + 0.6)
        for v, dx in zip(b, off):
            axC.plot(
                xw + dx / x2pt,
                v,
                marker="o",
                color=nano,
                markersize=fs.ms("o"),
                ls="none",
                zorder=3,
                **fs.RING,
            )
        axC.plot(
            [xw - 8.5 / x2pt, xw + 8.5 / x2pt],
            [mean, mean],
            color=fs.INK,
            lw=fs.LW_REF,
            solid_capstyle="butt",
            zorder=4,
        )
        for k, dx in zip(SHOTS, (-0.11, 0.0, 0.11)):
            axC.plot(g + RIGHT + dx, 100 * shots[(cond, k)]["bias"], zorder=3, **SHOT)
        axC.annotate(
            f"{fs.signed(mean, 1)} ± {std:.1f}",
            (xw, max(b)),
            (0, 5.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fs.SMALL,
            color=fs.INK,
            bbox=BACK,
        )
        out[f"c/{disp}/wordings"] = [round(v, 1) for v in b]
        out[f"c/{disp}/mean_std_min_max"] = (
            round(mean, 1),
            round(std, 1),
            round(min(b), 1),
            round(max(b), 1),
        )
        out[f"c/{disp}/shots_0_2_4"] = [round(100 * shots[(cond, k)]["bias"], 1) for k in (0, 2, 4)]
    handles = [
        fs.handle(
            None, "5 wordings", ls="none", marker="o", color=nano, markersize=fs.ms("o"), **fs.RING
        ),
        fs.handle(None, "0/2/4-shot", **SHOT),
    ]
    fs.legend(
        axC,
        handles=handles,
        loc="lower right",
        handlelength=0.9,
        handletextpad=0.3,
        labelspacing=0.25,
        borderaxespad=0.3,
        back=True,
    )

    fs.save(fig, FIG)
    print(f"wrote {FIG}")
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


if __name__ == "__main__":
    main()
