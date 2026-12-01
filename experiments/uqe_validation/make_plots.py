"""Draw the sampling-variance and online-learning figures of the validation report.

The figures reproduce UQE's Figures 4 and 5 (Dai et al., 2024). Reads fig4_variance.jsonl
and retrieval.jsonl in results/uqe_validation/ and writes uqe_fig4_variance.png and
uqe_fig5_online_learning.png into docs/figures/. A figure whose input file is missing is
skipped.

Usage:
    python -m experiments.uqe_validation.make_plots
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mosaic import config

FIG_DIR = config.ROOT / "docs" / "figures"
RES_DIR = config.RESULTS_DIR / "uqe_validation"


def fig4():
    """Draw the relative error under uniform and stratified sampling as box plots.

    The boxes span the quartiles and the whiskers the median plus and minus two standard
    deviations, the lower one cut at zero.
    """
    f = RES_DIR / "fig4_variance.jsonl"
    if not f.exists():
        return
    rows = [json.loads(l) for l in open(f)]
    fig, axes = plt.subplots(1, len(rows), figsize=(3 * len(rows), 3.2))
    if len(rows) == 1:
        axes = [axes]
    for ax, r in zip(axes, rows):
        stats = []
        for m in ("uniform", "stratified"):
            d = r[m]
            stats.append(
                {
                    "med": d["median"],
                    "q1": d["q25"],
                    "q3": d["q75"],
                    "whislo": max(d["median"] - 2 * d["std"], 0),
                    "whishi": d["median"] + 2 * d["std"],
                    "label": m,
                }
            )
        ax.bxp(
            [
                {
                    "med": s["med"],
                    "q1": s["q1"],
                    "q3": s["q3"],
                    "whislo": s["whislo"],
                    "whishi": s["whishi"],
                    "label": s["label"],
                }
                for s in stats
            ],
            showfliers=False,
        )
        ax.set_title(r["condition"], fontsize=9)
        ax.set_ylabel("relative error")
    fig.suptitle("Fig 4 (repro): sampling variance, GT labels as predictor")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "uqe_fig4_variance.png", dpi=150)
    print("wrote uqe_fig4_variance.png")


def fig5(window: int = 16):
    """Draw the moving average of the oracle labels along the UQE retrieval runs.

    Each trial is a gray curve, and the median over the trials of a condition is drawn in
    color. `window` is the width of the moving average in oracle calls.
    """
    f = RES_DIR / "retrieval.jsonl"
    if not f.exists():
        return
    rows = [json.loads(l) for l in open(f)]
    curves = {}  # condition -> list of per-trial moving-average curves
    for r in rows:
        if r["method"] != "uqe" or "history" not in r:
            continue
        labels = [y for _, ls in r["history"] for y in ls]
        ma = np.convolve(labels, np.ones(window) / window, mode="valid")
        curves.setdefault(r["condition"], []).append(ma)
    if not curves:
        return
    conds = list(curves)
    fig, axes = plt.subplots(1, len(conds), figsize=(3 * len(conds), 3), squeeze=False)
    for ax, cond in zip(axes[0], conds):
        for c in curves[cond]:
            ax.plot(c, color="gray", alpha=0.4, lw=0.8)
        n = min(len(c) for c in curves[cond])
        med = np.median(np.stack([c[:n] for c in curves[cond]]), axis=0)
        ax.plot(med, color="C0", lw=2)
        ax.set_title(cond, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("iteration")
        ax.set_ylabel(f"recall (mov.avg {window})")
    fig.suptitle("Fig 5 (repro): online-learning positive rate per iteration")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "uqe_fig5_online_learning.png", dpi=150)
    print("wrote uqe_fig5_online_learning.png")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig4()
    fig5()
