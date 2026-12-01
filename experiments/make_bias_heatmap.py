"""Generate the oracle-bias heatmap: the full (condition, model) grid of signed bias.

Reads results/debias.jsonl (signed bias; same loader as make_oracle_bias_table.py) and
results/bias_ci.jsonl (bootstrap CI and native prevalence; same loader as
make_bias_ci_tables.py), so the figure agrees with outputs/tables/oracle_bias.tex and
outputs/tables/bias_ci.tex. Writes outputs/figures/bias_heatmap.pdf.

Rows are the 14 main-suite conditions grouped by modality (text / image / video /
audio; ordered by mean |bias| within a modality) with each dataset's native prevalence in a
right-hand column; columns are the 7 oracle models (OpenAI nano, mini, 5.5 | Anthropic
Haiku, Sonnet, Opus | gpt-audio). Cell color and text give the signed bias (oracle minus
label) on the balanced pool in points (blue = under-count, orange = over-count), flat gray
cells are (model, modality) pairs that were not run, and a dot marks the few cells whose 95%
stratified-bootstrap CI includes 0 (every unmarked cell's CI excludes 0).

Usage:
    python -m experiments.make_bias_heatmap
"""

import json

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from experiments import figstyle as fs
from mosaic import config

FIG = config.FIGURES_DIR / "bias_heatmap.pdf"
DB = config.RESULTS_DIR / "debias.jsonl"
CI = config.RESULTS_DIR / "bias_ci.jsonl"

# Each row is (debias key, bias_ci key, display label, modality); rows are grouped by modality.
ROWS = [
    ("civil_comments_threat", "civil_comments/threat", "civil/threat", "text"),
    ("clinc_travel", "clinc/travel", "clinc/travel", "text"),
    ("civil_comments_toxic", "civil_comments/toxic", "civil/toxic", "text"),
    ("massive_calendar_set", "massive/calendar_set", "massive/cal.", "text"),
    ("goemotions_gratitude", "goemotions/gratitude", "goemo/gratitude", "text"),
    ("goemotions_grief", "goemotions/grief", "goemo/grief", "text"),
    ("amazon_dissatisfied", "amazon/dissatisfied", "amazon/dissat.", "text"),
    ("coco_person", "coco/person", "coco/person", "image"),
    ("places_outdoor", "places/outdoor", "places/outdoor", "image"),
    ("inat_bird", "inat/bird", "inat/bird", "image"),
    ("coco_hair_drier", "coco/hair_drier", "coco/hair drier", "image"),
    ("msrvtt_music", "msrvtt/music", "msrvtt/music", "video"),
    ("k400_dancing", "k400/dancing", "k400/dancing", "video"),
    ("speech_number", "speech/number", "speech/number", "audio"),
]
MODELS = [
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "gpt-5.5",
    "claude-haiku-4-5",
    "claude-sonnet-4-6",
    "claude-opus-4-8",
    "gpt-audio-mini",
]
HDR = ["nano", "mini", "5.5", "haiku", "sonnet", "opus", "gpt-\naudio"]  # printed summary
HEAD = ["nano", "mini", "5.5", "Haiku", "Sonnet", "Opus", "audio-mini"]  # column heads
VENDOR = [("OpenAI", 0, 3), ("Anthropic", 3, 6)]  # label, first col, last col (exclusive)

VMAX = 45.0  # symmetric color range, pt (max |bias| in the data is 43.8)

# Layout, in inches on the column-width canvas (drawn at print size: nominal pt == printed pt).
X0 = 0.015  # left edge of the modality labels and the key
X_HM = 1.09  # heatmap left edge (row labels end PAD before it)
CW, RH, GAP = 0.2758, 0.16, 0.035  # cell width / height, gap between modality or vendor groups
X_PREV = fs.COL_W - 0.015  # right edge of the native-prevalence column
Y_HM = 0.51  # heatmap bottom edge (colorbar block below it)
HEAD_H = 0.52  # header band above the heatmap (column heads, vendor brackets)
PAD = 0.05
NOT_RUN = fs.BAND  # flat neutral fill of a (model, modality) pair that was not run
DOT = dict(marker="o", ms=2.0, color=fs.INK, mew=0, ls="none")  # CI-includes-0 mark


def main():
    fs.setup()
    rows = [json.loads(l) for l in DB.read_text().splitlines()]
    d = {(r["condition"], r["model"]): r for r in rows}
    ci = {
        (r["condition"], r["model"]): r
        for r in (json.loads(l) for l in CI.read_text().splitlines())
    }
    assert len(rows) == sum(1 for k, *_ in ROWS for m in MODELS if (k, m) in d), (
        "ROWS/MODELS do not cover every debias cell"
    )

    # Row order within a modality: largest mean |bias| first (predicate ambiguity reads top-down).
    def mean_abs(key):
        bs = [abs(d[(key, m)]["signed_bias"]) for m in MODELS if (key, m) in d]
        return sum(bs) / len(bs)

    order = []
    for mod in ("text", "image", "video", "audio"):
        order += sorted((r for r in ROWS if r[3] == mod), key=lambda r: -mean_abs(r[0]))

    nR, nC = len(order), len(MODELS)
    B = np.full((nR, nC), np.nan)
    sig = np.zeros((nR, nC), bool)
    prev = []
    for i, (key, ckey, _, _) in enumerate(order):
        pis = set()
        for j, m in enumerate(MODELS):
            if (key, m) not in d:
                continue
            B[i, j] = d[(key, m)]["signed_bias"] * 100
            c = ci[(ckey, m)]
            sig[i, j] = c["pool_bias_lo"] > 0 or c["pool_bias_hi"] < 0
            pis.add(c["native_prev"])
        assert len(pis) == 1, f"native prevalence differs across models for {key}"
        prev.append(pis.pop())
    n_cells, n_sig = int(np.isfinite(B).sum()), int(sig.sum())
    n_neg = int((B < 0).sum())

    # Canvas: one full-figure axes in inches, every element placed exactly.
    W = fs.COL_W
    mods = [r[3] for r in order]
    # Number of group gaps above row i and left of column j.
    r_gap = np.cumsum([i > 0 and mods[i] != mods[i - 1] for i in range(nR)])
    c_gap = np.array([sum(j >= c1 for _, _, c1 in VENDOR) for j in range(nC)])
    col_x = X_HM + np.arange(nC) * CW + c_gap * GAP  # left edge of each column
    x_end = col_x[-1] + CW  # heatmap right edge
    y_top = Y_HM + nR * RH + r_gap[-1] * GAP  # heatmap top edge
    row_top = y_top - np.arange(nR) * RH - r_gap * GAP  # top edge of each row
    row_mid = row_top - RH / 2
    H = y_top + HEAD_H
    fig, ax = fs.figure("col", height=H, layout=None)
    ax.set_position([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H), xticks=[], yticks=[])
    ax.axis("off")
    r = fig.canvas.get_renderer()

    def extent(s, size=fs.SMALL):
        """Return the (width, height above the baseline) of a typeset string, in inches."""
        w, h, dp = r.get_text_width_height_descent(s, FontProperties(size=size), "TeX")
        return w / fig.dpi, (h - dp) / fig.dpi

    digit = extent("0")[1]

    def text(x, y, s, **kw):
        """Write ink text on the baseline y."""
        kw = {"fontsize": fs.SMALL, "color": fs.INK2, "va": "baseline", **kw}
        return ax.text(x, y, s, **kw)

    def put(x, y_mid, s, **kw):
        """Write text on the baseline that centers a digit on y_mid.

        Every item of a row (label, cell values, prevalence) then sits on one baseline, whatever
        its ascenders and descenders.
        """
        return text(x, y_mid - digit / 2, s, **kw)

    # Cells: color and value; flat gray = not run; dot = CI includes 0.
    cmap = LinearSegmentedColormap.from_list("bias", [fs.C["blue"], "white", fs.C["orange"]])
    for i in range(nR):
        for j in range(nC):
            cell = dict(
                xy=(col_x[j], row_top[i] - RH), width=CW, height=RH, edgecolor="white", lw=0.7
            )
            if not np.isfinite(B[i, j]):
                ax.add_patch(Rectangle(facecolor=NOT_RUN, **cell))
                continue
            rgb = cmap((B[i, j] + VMAX) / (2 * VMAX))[:3]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.add_patch(Rectangle(facecolor=rgb, **cell))
            put(
                col_x[j] + CW / 2,
                row_mid[i],
                f"{B[i, j]:+.0f}".replace("-", "−"),
                ha="center",
                color="white" if lum < 0.5 else fs.INK,
            )
            if not sig[i, j]:
                ax.plot(col_x[j] + CW - 0.042, row_top[i] - 0.04, **DOT)

    # Row labels, bracketed modality groups (left), native prevalence (right).
    bracket = dict(color=fs.MUTED, lw=0.8, solid_capstyle="butt")
    for i, (_, _, name, _) in enumerate(order):
        put(X_HM - PAD, row_mid[i], name, ha="right")
        put(X_PREV, row_mid[i], f"{prev[i] * 100:.1f}", ha="right")
    x_br = X0 + max(extent(mod)[0] for mod in set(mods)) + 0.06
    for mod in dict.fromkeys(mods):
        idx = [i for i, m in enumerate(mods) if m == mod]
        y0, y1 = row_top[idx[0]], row_top[idx[-1]] - RH
        put(X0, (y0 + y1) / 2, mod)
        ax.plot([x_br, x_br], [y0, y1], **bracket)

    # Header: rotated model names under vendor brackets; prevalence column head.
    y_head = y_top + 0.04
    for j, name in enumerate(HEAD):  # baseline right of the column center: glyphs centered
        text(col_x[j] + CW / 2 + digit / 2, y_head, name, rotation=90, rotation_mode="anchor")
    y_br = y_head + max(extent(HEAD[j])[0] for _, c0, c1 in VENDOR for j in range(c0, c1)) + 0.04
    for name, c0, c1 in VENDOR:
        x0, x1 = col_x[c0], col_x[c1 - 1] + CW
        ax.plot([x0, x1], [y_br, y_br], **bracket)
        text((x0 + x1) / 2, y_br + 0.03, name, ha="center")
    text(X_PREV, y_head, "native\n" r"$\pi$ (\%)", ha="right", linespacing=1.05)

    # Colorbar under the grid (same width); its labels on explicit baselines.
    y_dir = Y_HM - 0.155  # baseline of the direction labels
    y_cb = y_dir - 0.09  # colorbar bottom edge
    y_tick = y_cb - 0.048 - digit  # baseline of the tick labels
    cax = fig.add_axes([X_HM / W, y_cb / H, (x_end - X_HM) / W, 0.06 / H])
    cb = fig.colorbar(
        ScalarMappable(Normalize(-VMAX, VMAX), cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[-40, -20, 0, 20, 40],
    )
    cb.outline.set(edgecolor=fs.C["light"], linewidth=0.6)
    cax.tick_params(length=2, labelbottom=False)
    for v in cb.get_ticks():
        text(
            X_HM + (v + VMAX) / (2 * VMAX) * (x_end - X_HM),
            y_tick,
            f"{v:+.0f}".replace("-", "−").replace("+0", "0"),
            ha="center",
        )
    text(
        (X_HM + x_end) / 2,
        y_tick - 0.035 - extent("l", fs.BASE)[1],
        r"signed oracle $-$ label bias (pt)",
        ha="center",
        fontsize=fs.BASE,
        color=fs.INK,
    )
    text(X_HM, y_dir, "← under-count")
    text(x_end, y_dir, "over-count →", ha="right")

    # Key for the two cell glyphs, in the free corner left of the colorbar.
    xk = X0 + 0.07
    ax.plot(xk, y_dir + digit / 2, **DOT)
    text(xk + 0.11, y_dir, r"95\% CI includes 0")
    ax.add_patch(Rectangle((xk - 0.07, y_tick + digit / 2 - 0.045), 0.14, 0.09, facecolor=NOT_RUN))
    text(xk + 0.11, y_tick, "not run")

    fs.save(fig, FIG)
    print(
        f"wrote {FIG}: {n_cells} cells, CI excludes 0 on {n_sig}, under-count on {n_neg}; "
        f"min {np.nanmin(B):+.1f} ({order[np.unravel_index(np.nanargmin(B), B.shape)[0]][2]}, "
        f"{HDR[np.unravel_index(np.nanargmin(B), B.shape)[1]]}), "
        f"max {np.nanmax(B):+.1f} ({order[np.unravel_index(np.nanargmax(B), B.shape)[0]][2]}, "
        f"{HDR[np.unravel_index(np.nanargmax(B), B.shape)[1]]}); "
        f"max |bias| among CI-includes-0 cells = {np.nanmax(np.abs(B[~sig & np.isfinite(B)])):.1f}"
    )


if __name__ == "__main__":
    main()
