"""Shared matplotlib style of the figures that the experiment scripts generate.

Every figure follows these conventions:

- Text is typeset by LaTeX (matplotlib `usetex`) in Linux Biolinum, with Linux Libertine
  math, embedded as Type 1. This needs a TeX Live installation with the packages that
  PREAMBLE loads (`libertine`, `zi4`, `newtxmath`, `pifont`) plus the `type1cm` and
  `underscore` packages. Every string passed to matplotlib is LaTeX source, so escape %, $,
  & and #, or pass data strings through `tex()`.
- Figures are drawn and saved at the exact text width (FULL_W) or column width (COL_W),
  so they are included at scale 1 and font sizes are printed sizes: 8 pt (BASE) for axis
  labels and panel titles, 7 pt (SMALL) for ticks, legends and annotations, and nothing
  below 6.5 pt (TINY).
- Text is near-black or gray (INK, INK2, MUTED); only marks carry a series color. The
  palette is ColorBrewer Set2: lines and markers take the full color, bars and bands the
  same hue at 75% saturation (`fill()`). Every series also differs from the others in
  marker, line style or position, and nothing is drawn hollow.
- ROLE maps each estimator, engine or vendor to one (label, color, marker, line style), so
  that it looks the same in every figure: teal for the anchored estimate (PPI++, the
  joint band), orange for the oracle-only answer (naive, the engine's own interval), blue
  for the anytime-valid interval (WSR), green for the anchor-only classical interval.
  `style()` scales each marker shape to the visual weight of a 5.2 pt circle.
- Axes are gray, with a light grid on the value axis only and no top spine, right spine
  or legend frame. Nominal coverage is a dotted line labeled "95% nominal" (`nominal()`),
  and a reference level of a series is drawn in that series' color (`level()`).
- A panel title is "(a)" in bold followed by a short statement (`panel_title()`).
- `swarm()` places coincident points deterministically, and `broken_y()` marks the break
  of an axis that is drawn as two stacked axes.

`save()` checks the figure (minimum font size, text inside the canvas, no overlapping
text) and writes a PDF without a creation date, so an unchanged figure is byte-identical.
Set MOSAIC_FIG_STRICT=1 to turn the warnings of that check into errors.

A generator uses the module like this:

    from experiments import figstyle as fs
    from mosaic import config

    fs.setup()
    fig, axes = fs.figure("full", height=2.3, ncols=2)  # constrained layout, exact size
    ax.plot(x, y, **fs.style("ppipp"))  # color, marker, line style, label
    fs.panel_title(ax, "(a) Gold-count coverage")
    fs.nominal(ax)  # 95% guide
    fs.save(fig, config.FIGURES_DIR / "name.pdf")

Run as a script, the module rasterizes a saved figure to a PNG for visual review (`preview()`,
which calls pdftoppm); any other invocation prints this text.

Usage:
    python -m experiments.figstyle preview outputs/figures/name.pdf [out.png]
"""

import os
import re
import subprocess
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

# Print widths of the target two-column page layout, in TeX points (72.27 per inch):
# \textwidth = 506.295pt and \columnwidth = 241.1475pt.
FULL_W, COL_W = 506.295 / 72.27, 241.1475 / 72.27  # inches
BASE, SMALL, TINY = 8.0, 7.0, 6.5  # printed pt

# Ink (words, chrome) and neutrals.
INK, INK2, MUTED = "#1A1A1A", "#4D4D4D", "#8A8A8A"
AXIS, GRID, BAND = "#595959", "#E3E3E3", "#F0F0F0"

# ColorBrewer Set2 and neutrals. Use the full color for lines and markers and fill(color) for
# bars and bands.
C = {
    "teal": "#66C2A5",
    "orange": "#FC8D62",
    "blue": "#8DA0CB",
    "pink": "#E78AC3",
    "green": "#A6D854",
    "yellow": "#FFD92F",
    "tan": "#E5C494",
    "gray": "#999999",
    "dark": "#333333",
    "light": "#BDBDBD",
    "band": BAND,
    "grid": GRID,
    "ink": INK,
    "ink2": INK2,
    "muted": MUTED,
    "axis": AXIS,
}

# Line weights (pt): data series, reference levels and fits, guides, leaders, error bars.
LW, LW_REF, LW_GUIDE, LW_LEADER, LW_ERR = 1.8, 1.4, 1.1, 0.75, 1.2
DOT = (0, (1.0, 1.9))  # dotted guide: round dots, readable at print size
DASH = (0, (4.0, 2.4))  # dashed reference (identity, analytic curve)

# Each role maps to (legend label, color, marker, line style).
ROLE = {
    # Scalar estimators: teal = gold-anchored, orange = oracle-only, blue = anytime-valid,
    # green = anchor-only, pink = exact label-only.
    "naive": ("naive (oracle only)", C["orange"], "x", ":"),
    "engine": ("engine interval", C["orange"], "D", "--"),
    "classical": ("classical (anchor-only)", C["green"], "s", "-"),
    "ppipp": ("PPI++", C["teal"], "o", "-"),
    "wsr": ("WSR (anytime-valid)", C["blue"], "^", "-"),
    "hyper": ("exact label-only", C["pink"], "v", "-"),
    # Group-by estimators.
    "maxstat": ("joint band (max-stat)", C["teal"], "o", "-"),
    "marginal": ("per-group PPI++ (no multiplicity)", C["green"], "s", "-"),
    "wsrband": ("WSR band (anytime-valid)", C["blue"], "D", "-"),
    "naiveband": ("naive (oracle only)", C["orange"], "x", ":"),
    "analytic": (r"$(1-\alpha)^g$", C["gray"], None, "--"),
    # Engines (UQE's own interval is the "engine" role above, so UQE is orange here too).
    "uqe": ("UQE", C["orange"], "o", "-"),
    "uqe_b": ("batched-UQE", C["tan"], "v", "-"),
    "mips": ("MIPS", C["blue"], "^", "-"),
    "udf": ("UDF", C["green"], "s", "-"),
    "lotus": ("LOTUS", C["pink"], "D", "-"),
    "lc": ("lc-LLM", C["gray"], "P", "-"),
    # Oracle vendors and models: hue is the vendor (OpenAI blue, Anthropic pink), shape the
    # tier (circle nano/Haiku, square mini/Sonnet, diamond gpt-5.5/Opus, triangle audio).
    # Set2 blue and pink merge under protanopia, so a vendor is never told by hue alone.
    "openai": ("OpenAI", C["blue"], "o", None),
    "anthropic": ("Anthropic", C["pink"], "o", None),
    "gpt_audio": ("gpt-audio-mini", C["blue"], "^", None),
    "premium": ("gpt-5.5", C["blue"], "D", None),
    "cheap": ("gpt-5.4-nano", C["blue"], "o", None),
    "opus": ("Opus", C["pink"], "D", None),
}

# Modality -> color, used wherever datasets or conditions are colored by modality.
MODALITY = {"text": C["blue"], "image": C["orange"], "audio": C["teal"], "video": C["pink"]}


def fill(color, sat=0.75):
    """Return the bar or band version of a series color.

    The result is the same hue at 75% saturation (`sat`), which is how seaborn draws bars.
    """
    import colorsys

    from matplotlib.colors import to_hex, to_rgb

    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    return to_hex(colorsys.hls_to_rgb(h, l, s * sat))


def tint(color, a):
    """Return `color` mixed with white, where `a` is the share of the color.

    The tint is a lighter, still filled variant of the color, for a second condition of one
    series, a shaded range, or a node of a diagram.
    """
    from matplotlib.colors import to_hex, to_rgb

    return to_hex(tuple(1 - a * (1 - c) for c in to_rgb(color)))


# Opaque backing for in-plot text, so no grid line or rule runs through a label.
BACK = {"boxstyle": "square,pad=0.12", "facecolor": "white", "edgecolor": "none"}
BACK_BAND = {**BACK, "facecolor": BAND}  # the same, for text on a shaded band

# White ring on filled markers (Line2D kwargs and scatter kwargs).
RING = {"markeredgecolor": "white", "markeredgewidth": 0.8}
SRING = {"edgecolors": "white", "linewidths": 0.7}
_UNFILLED = {"x", "+", "1", "2", "3", "4", "|", "_"}
X_EDGE = 1.6  # stroke of an x or + marker (pt)
BAR_EDGE = {"edgecolor": "white", "linewidth": 0.8}  # surface gap between adjacent fills

# Optical size matching: at one nominal size a square or diamond looks larger than a circle
# and a triangle smaller, so each shape is scaled to read as the same weight as a circle.
MS = 5.2  # circle diameter (pt)
_MS_SCALE = {
    "o": 1.0,
    "s": 0.9,
    "D": 0.8,
    "d": 0.95,
    "^": 1.18,
    "v": 1.18,
    "<": 1.18,
    ">": 1.18,
    "P": 1.1,
    "X": 1.1,
    "p": 1.08,
    "h": 1.05,
    "H": 1.05,
    "*": 1.4,
}


def ms(marker, base=MS):
    """Return the size (pt) at which `marker` looks as large as a circle of diameter `base`."""
    return base * _MS_SCALE.get(marker, 1.0)


# Fonts: Linux Libertine and Linux Biolinum (libertine), Inconsolata as the monospace font (zi4),
# and math with Libertine letters (newtxmath[libertine]). \mathsf, default tick labels, and
# digits typed in math ($n = 100$) are Biolinum, so every number matches the words around it;
# math letters and symbols stay Libertine. The digit codes are set at \begin{document} because
# newtxmath assigns its own there.
PREAMBLE = r"""
\usepackage[T1]{fontenc}
\usepackage[tt=false,type1=true]{libertine}
\usepackage[varqu]{zi4}
\usepackage[libertine]{newtxmath}
\usepackage{pifont}
\DeclareSymbolFont{figsans}{T1}{LinuxBiolinumT-TLF}{m}{n}
\SetSymbolFont{figsans}{bold}{T1}{LinuxBiolinumT-TLF}{b}{n}
\DeclareSymbolFontAlphabet{\mathsf}{figsans}
\renewcommand{\mathdefault}[1]{\mathsf{#1}}
\AtBeginDocument{%
\DeclareMathSymbol{0}{\mathalpha}{figsans}{`0}\DeclareMathSymbol{1}{\mathalpha}{figsans}{`1}%
\DeclareMathSymbol{2}{\mathalpha}{figsans}{`2}\DeclareMathSymbol{3}{\mathalpha}{figsans}{`3}%
\DeclareMathSymbol{4}{\mathalpha}{figsans}{`4}\DeclareMathSymbol{5}{\mathalpha}{figsans}{`5}%
\DeclareMathSymbol{6}{\mathalpha}{figsans}{`6}\DeclareMathSymbol{7}{\mathalpha}{figsans}{`7}%
\DeclareMathSymbol{8}{\mathalpha}{figsans}{`8}\DeclareMathSymbol{9}{\mathalpha}{figsans}{`9}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2190}{\ensuremath{\leftarrow}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}
\DeclareUnicodeCharacter{226A}{\ensuremath{\ll}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{223C}{\ensuremath{\sim}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{00B7}{\ensuremath{\cdot}}
\DeclareUnicodeCharacter{221E}{\ensuremath{\infty}}
\DeclareUnicodeCharacter{03B1}{\ensuremath{\alpha}}
\DeclareUnicodeCharacter{03B3}{\ensuremath{\gamma}}
\DeclareUnicodeCharacter{03B7}{\ensuremath{\eta}}
\DeclareUnicodeCharacter{03BB}{\ensuremath{\lambda}}
\DeclareUnicodeCharacter{03C0}{\ensuremath{\pi}}
\DeclareUnicodeCharacter{03C1}{\ensuremath{\rho}}
\DeclareUnicodeCharacter{03C4}{\ensuremath{\tau}}
"""


def _stable_subset_names():
    """Make the subset tags of the embedded Type 1 fonts reproducible.

    matplotlib tags each embedded Type 1 font subset with hash(charset), which Python salts per
    process, so two runs of one script give different bytes. This patch derives the tag from a
    CRC of the character set instead, so a re-run reproduces the PDF bit for bit.
    """
    import string
    import zlib

    from matplotlib.backends import backend_pdf

    if not hasattr(backend_pdf.PdfFile, "_get_subset_prefix"):
        return

    def prefix(charset):
        n = zlib.crc32(repr(sorted(charset, key=repr)).encode())
        tag = ""
        for _ in range(6):
            tag += string.ascii_uppercase[n % 26]
            n //= 26
        return tag + "+"

    backend_pdf.PdfFile._get_subset_prefix = staticmethod(prefix)


def setup():
    """Install the shared rcParams.

    Call it once at the top of the function that draws a figure.
    """
    _stable_subset_names()
    plt.rcParams.update(
        {
            # Typography: LaTeX with the fonts of PREAMBLE.
            "text.usetex": True,
            "text.latex.preamble": PREAMBLE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica"],
            "font.serif": ["New Century Schoolbook"],
            "font.monospace": ["Courier"],
            "font.size": BASE,
            "axes.titlesize": BASE,
            "axes.labelsize": BASE,
            "xtick.labelsize": SMALL,
            "ytick.labelsize": SMALL,
            "legend.fontsize": SMALL,
            "legend.title_fontsize": SMALL,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Ink: text, tick and axis colors.
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "axes.edgecolor": AXIS,
            # Chrome: titles, spines, ticks and grid.
            "axes.titlelocation": "left",
            "axes.titleweight": "normal",
            "axes.titlepad": 4,
            "axes.labelpad": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            # Marks: lines, markers, error bars and patches.
            "lines.linewidth": LW,
            "lines.markersize": MS,
            "lines.markeredgewidth": 0.8,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.dash_capstyle": "round",
            "lines.dash_joinstyle": "round",
            "errorbar.capsize": 0,
            "hatch.linewidth": 0.8,
            "patch.linewidth": 0.0,
            "scatter.edgecolors": "white",
            # Legend.
            "legend.frameon": False,
            "legend.fancybox": False,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.2,
            "legend.borderaxespad": 0.2,
            "legend.borderpad": 0.2,
            "legend.labelspacing": 0.3,
            "legend.labelcolor": INK,
            # Exact-size output.
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "standard",
            "savefig.pad_inches": 0.0,
            "figure.constrained_layout.w_pad": 1.5 / 72,
            "figure.constrained_layout.h_pad": 1.5 / 72,
            "figure.constrained_layout.wspace": 0.03,
            "figure.constrained_layout.hspace": 0.03,
        }
    )


def figure(width="full", height=2.5, ncols=1, nrows=1, **kw):
    """Create a figure and its axes at the exact print width.

    The figure uses constrained layout, so labels are never clipped and the canvas keeps its
    exact size; pass layout=None to place axes by hand.

    Args:
        width: "full" for the text width, "col" for the column width, or a width in inches.
        height: Height in inches.
        ncols: Number of axes columns.
        nrows: Number of axes rows.
        **kw: Passed to `plt.subplots`.

    Returns:
        The figure and its axes, as `plt.subplots` returns them.
    """
    w = FULL_W if width == "full" else COL_W if width == "col" else float(width)
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w, height), **kw)


def swarm(x_pt, d=5.4):
    """Return deterministic beeswarm offsets for markers that share a row.

    Each point, taken in x order, gets the offset of smallest magnitude that keeps it at least
    `d` from every point already placed. This replaces random jitter wherever points share a
    row.

    Args:
        x_pt: Positions of the marker centers along the row, in points.
        d: Minimum distance between two marker centers, in points.

    Returns:
        The offset of each marker across the row, in points.
    """
    import numpy as np

    x_pt = np.asarray(x_pt, float)
    order = np.argsort(x_pt, kind="stable")
    y = np.zeros(len(x_pt))
    placed = []
    for i in order:
        cands = [0.0]
        for xj, yj in placed:
            dx = abs(x_pt[i] - xj)
            if dx < d:
                dy = np.sqrt(d * d - dx * dx)
                cands += [yj + dy, yj - dy]
        ok = [
            c
            for c in cands
            if all((x_pt[i] - xj) ** 2 + (c - yj) ** 2 >= d * d - 1e-9 for xj, yj in placed)
        ]
        y[i] = min(ok, key=lambda c: (abs(c), -c))
        placed.append((x_pt[i], y[i]))
    return y


def tex(s):
    """Escape an arbitrary data string for LaTeX text mode."""
    out = []
    for ch in str(s):
        out.append(
            {
                "\\": r"\textbackslash{}",
                "&": r"\&",
                "%": r"\%",
                "$": r"\$",
                "#": r"\#",
                "_": r"\_",
                "{": r"\{",
                "}": r"\}",
                "~": r"\textasciitilde{}",
                "^": r"\textasciicircum{}",
            }.get(ch, ch)
        )
    return "".join(out)


def signed(v, digits=0, unit=""):
    """Format a signed quantity for a value label: '+7', '−19' (a real minus sign)."""
    s = f"{abs(v):.{digits}f}"
    return ("+" if v > 0 else "−" if v < 0 else "") + s + unit


def style(role, with_label=True, line=True, ring=True):
    """Return the ax.plot kwargs of a role from the ROLE map.

    Args:
        role: Key of ROLE.
        with_label: Include the legend label.
        line: Include the line style, if the role has one.
        ring: Give a filled marker a white ring.
    """
    label, color, marker, ls = ROLE[role]
    d = {"color": color}
    if marker:
        d["marker"] = marker
        d["markersize"] = ms(marker)
        if marker in _UNFILLED:
            d.update(markeredgecolor=color, markeredgewidth=X_EDGE)
        elif ring:
            d.update(RING)
    if line and ls:
        d["linestyle"] = ls
    if with_label:
        d["label"] = label
    return d


def scatter_style(role, with_label=True, ring=True):
    """Return the ax.scatter kwargs of a role from the ROLE map.

    Args:
        role: Key of ROLE; a role without a marker is drawn as a circle.
        with_label: Include the legend label.
        ring: Give a filled marker a white ring.
    """
    label, color, marker, _ = ROLE[role]
    d = {"color": color, "marker": marker or "o"}
    if ring and d["marker"] not in _UNFILLED:
        d.update(SRING)
    elif d["marker"] in _UNFILLED:
        d["linewidths"] = X_EDGE
    if with_label:
        d["label"] = label
    return d


def bar_style(color, **kw):
    """Return the ax.bar or ax.barh kwargs that draw bars in a series color.

    The bars take the 75%-saturation fill of `color`, with no outline but a thin surface gap to
    the next bar; `kw` adds or overrides entries.
    """
    return {"color": fill(color), **BAR_EDGE, **kw}


def handle(role=None, label=None, with_line=True, with_marker=True, **kw):
    """Return a legend handle for a role or for an explicit style.

    Args:
        role: Key of ROLE whose color, marker and line style the handle takes, or None for a
            plain Line2D built from `kw` (for example marker="s", color=..., ls="none").
        label: Legend label; defaults to the label of the role.
        with_line: Show the line of the role.
        with_marker: Show the marker of the role.
        **kw: Line2D properties; they override those of the role.
    """
    if role is None:
        return Line2D([], [], label=label, **kw)
    d = style(role, with_label=False, line=with_line)
    if not with_marker:
        for k in ("marker", "markeredgecolor", "markeredgewidth"):
            d.pop(k, None)
    if not with_line:
        d["linestyle"] = "none"
    d.update(kw)
    return Line2D([], [], label=label if label is not None else ROLE[role][0], **d)


def panel_title(ax, text, **kw):
    """Set a left-aligned panel title; a leading '(a)' is set in bold."""
    m = re.match(r"^\(([a-z0-9])\)\s*(.*)$", text, flags=re.S)
    if m:
        text = r"\textbf{(%s)} %s" % (m.group(1), m.group(2))
    return ax.set_title(text, loc="left", **kw)


def nominal(
    ax, y=95.0, label=r"95\% nominal", x=0.985, va="bottom", ha="right", dy=None, back=False
):
    """Draw the dotted nominal-coverage guide with a small label.

    The label is right-aligned by default; pass x=0.015, ha="left" when the right side of the
    panel is occupied, and label=None for the line alone.

    Args:
        ax: Axes to draw on.
        y: Level of the guide, in data units.
        label: Text of the label, or None for the line alone.
        x: Horizontal position of the label, as a fraction of the axes width.
        va: Vertical alignment of the label: "bottom" puts it above the line, any other value
            below.
        ha: Horizontal alignment of the label.
        dy: Gap between the line and the label, in data units; 1.2% of the y range if None.
        back: True for an opaque white backing under the label, or a bbox dict to use instead.
    """
    ax.axhline(y, ls=DOT, color=INK2, lw=LW_GUIDE, zorder=1.5)
    if label:
        lo, hi = ax.get_ylim()
        if dy is None:
            dy = 0.012 * (hi - lo)
        ax.text(
            x,
            y + (dy if va == "bottom" else -dy),
            label,
            transform=ax.get_yaxis_transform(),
            ha=ha,
            va=va,
            fontsize=SMALL,
            color=INK2,
            bbox=(BACK if back is True else back) if back else None,
        )


def level(ax, y, role, label=None, x=0.985, ha="right", va="bottom", dy=None, back=False, **kw):
    """Draw a horizontal reference level in the color and line style of a role.

    The naive mean, for example, is always dotted orange, as ROLE says. An optional ink label
    sits just above or below the line.

    Args:
        ax: Axes to draw on.
        y: Level, in data units.
        role: Key of ROLE that gives the color and the line style (solid if the role has none).
        label: Text of the label, or None for the line alone.
        x: Horizontal position of the label, as a fraction of the axes width.
        ha: Horizontal alignment of the label.
        va: Vertical alignment of the label: "bottom" puts it above the line, any other value
            below.
        dy: Gap between the line and the label, in data units; 1.5% of the y range if None.
        back: True for an opaque white backing under the label, or a bbox dict to use instead.
        **kw: Line properties that override those of the role.

    Returns:
        The line.
    """
    _, color, _, ls = ROLE[role]
    kw = {"color": color, "ls": ls or "-", "lw": LW_REF, "zorder": 1.6, **kw}
    line = ax.axhline(y, **kw)
    if label:
        lo, hi = ax.get_ylim()
        if dy is None:
            dy = 0.015 * (hi - lo)
        ax.text(
            x,
            y + (dy if va == "bottom" else -dy),
            label,
            transform=ax.get_yaxis_transform(),
            ha=ha,
            va=va,
            fontsize=SMALL,
            color=INK2,
            bbox=(BACK if back is True else back) if back else None,
        )
    return line


def zero_line(ax, axis="y", **kw):
    """Draw a solid hairline at zero, the baseline of a signed quantity.

    Args:
        ax: Axes to draw on.
        axis: "y" for a horizontal line at y = 0, any other value for a vertical line at x = 0.
        **kw: Line properties that override the defaults.
    """
    kw = {"color": AXIS, "lw": 0.9, "zorder": 1.4, **kw}
    return ax.axhline(0, **kw) if axis == "y" else ax.axvline(0, **kw)


def band(ax, lo, hi, axis="x", **kw):
    """Shade a neutral band (a region of interest, never a series).

    Args:
        ax: Axes to draw on.
        lo: Lower end of the band, in data units.
        hi: Upper end of the band, in data units.
        axis: "x" for a band between two x values, any other value for one between two y values.
        **kw: Patch properties that override the defaults.
    """
    kw = {"color": BAND, "lw": 0, "zorder": 0.5, **kw}
    return ax.axvspan(lo, hi, **kw) if axis == "x" else ax.axhspan(lo, hi, **kw)


def broken_y(ax_top, ax_bot, size=5.0):
    """Mark a y-axis break between two stacked axes that share x.

    The facing spine and ticks of the upper axes are dropped, and the two short slashes are
    drawn on the left spine.

    Args:
        ax_top: The upper axes.
        ax_bot: The lower axes.
        size: Marker size of a slash, in points.
    """
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    kw = dict(
        marker=[(-1, -0.55), (1, 0.55)],
        markersize=size,
        linestyle="none",
        color=AXIS,
        markeredgecolor=AXIS,
        markeredgewidth=0.8,
        clip_on=False,
        zorder=10,
    )
    ax_top.plot([0], [0], transform=ax_top.transAxes, **kw)
    ax_bot.plot([0], [1], transform=ax_bot.transAxes, **kw)


def note(ax, x, y, text, color=None, ha="left", va="center", size=SMALL, back=False, **kw):
    """Write a small in-panel annotation in axes coordinates, in ink.

    Args:
        ax: Axes to write on.
        x: Horizontal position, as a fraction of the axes width.
        y: Vertical position, as a fraction of the axes height.
        text: The annotation.
        color: Text color; INK2 if None.
        ha: Horizontal alignment.
        va: Vertical alignment.
        size: Font size in points.
        back: True for an opaque white backing under the text, or a bbox dict to use instead.
        **kw: Passed to `ax.text`.
    """
    if back:
        kw.setdefault("bbox", BACK if back is True else back)
    return ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=color or INK2, **kw
    )


def callout(
    ax, text, xy, xytext, ha="left", va="center", size=SMALL, textcoords="data", back=False, **kw
):
    """Write an ink label with a thin leader line from `xytext` to the data point `xy`.

    Args:
        ax: Axes to write on.
        text: The label.
        xy: The data point that the leader ends at.
        xytext: Position of the label, in the coordinates named by `textcoords`.
        ha: Horizontal alignment of the label.
        va: Vertical alignment of the label.
        size: Font size in points.
        textcoords: Coordinate system of `xytext`, as in `ax.annotate`.
        back: True for an opaque white backing under the label, or a bbox dict to use instead.
        **kw: Passed to `ax.annotate`; `arrowprops` updates the leader style and `color`
            replaces the ink.
    """
    arrow = {"arrowstyle": "-", "lw": LW_LEADER, "color": MUTED, "shrinkA": 1.5, "shrinkB": 3.0}
    arrow.update(kw.pop("arrowprops", {}))
    if back:
        kw.setdefault("bbox", BACK if back is True else back)
    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords=textcoords,
        ha=ha,
        va=va,
        fontsize=size,
        color=kw.pop("color", INK2),
        arrowprops=arrow,
        **kw,
    )


def legend(ax, *args, back=False, **kw):
    """Call ax.legend with the shared defaults (frameless, ink text, compact).

    Args:
        ax: Axes that get the legend.
        *args: Passed to `ax.legend`.
        back: True to put the legend on an opaque, edgeless white patch, so that grid lines and
            rules do not run through its text; a color uses that color for the patch.
        **kw: Passed to `ax.legend`.
    """
    kw.setdefault("fontsize", SMALL)
    if back:
        kw.update(
            frameon=True,
            facecolor="white" if back is True else back,
            edgecolor="none",
            framealpha=1.0,
        )
    return ax.legend(*args, **kw)


def fig_legend(fig, handles, labels=None, loc="outside upper center", ncol=None, **kw):
    """Add one legend for the whole figure, placed outside the panels by constrained layout.

    Args:
        fig: The figure.
        handles: Legend handles.
        labels: Their labels; the handles' own labels if None.
        loc: Legend location, as in `fig.legend`.
        ncol: Number of columns; one row of all handles if None.
        **kw: Passed to `fig.legend`.
    """
    if labels is None:
        labels = [h.get_label() for h in handles]
    kw.setdefault("fontsize", SMALL)
    return fig.legend(handles, labels, loc=loc, ncol=ncol or len(handles), **kw)


def log_dollar(ax, axis="x"):
    """Format the tick labels of a log axis as dollars: $0.01, $1, $100, $1K."""
    from matplotlib.ticker import FuncFormatter

    def fmt(v, _):
        if v >= 1000:
            return r"\$%gK" % (v / 1000)
        return r"\$%g" % v

    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(FuncFormatter(fmt))


# Lint and save.


def lint(fig, name=""):
    """Check a finished figure: font-size floor, text inside the canvas, no overlapping text.

    Args:
        fig: The finished figure.
        name: Prefix of every problem string, for example the file name.

    Returns:
        A list of problem strings, empty when the figure is clean.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    items = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t, s, bb))
    probs = []
    for t, s, bb in items:
        if t.get_fontsize() < TINY - 1e-6:
            probs.append(f"font {t.get_fontsize():.1f}pt < {TINY}: {s[:40]!r}")
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            probs.append(f"text outside the canvas: {s[:40]!r}")
    for i in range(len(items)):
        ti, si, a = items[i]
        for j in range(i + 1, len(items)):
            tj, sj, b = items[j]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.0 and oy > 1.0:  # more than a pixel in both directions
                probs.append(f"text overlap: {si[:30]!r} x {sj[:30]!r}")
    return [f"{name}: {p}" if name else p for p in probs]


def _backings(ax, r):
    """Return the opaque boxes behind the texts and legends of an axes.

    A label set at an angle is left out: its backing is not an upright rectangle.

    Args:
        ax: The axes.
        r: The renderer of the figure canvas.

    Returns:
        A list of (artist, face color, box), with the box in display pixels.
    """
    out = []
    for t in ax.texts:
        p = t.get_bbox_patch()
        if (
            p is not None
            and t.get_visible()
            and t.get_text().strip()
            and p.get_facecolor()[3] == 1
            and t.get_rotation() % 90 == 0
        ):  # upright boxes only
            out.append((t, p.get_facecolor(), p.get_window_extent(r)))
    for leg in (c for c in ax.get_children() if isinstance(c, Legend)):
        f = leg.get_frame()
        if leg.get_visible() and leg.get_frame_on() and f.get_facecolor()[3] == 1:
            out.append((leg, f.get_facecolor(), f.get_window_extent(r)))
    return out


def _low(side, edge, lines, reach):
    """Return where the left or bottom side of a blanking goes.

    When the backing ends within `reach` of that edge of the axes, the side goes to the edge, or
    to the near side of a grid line that runs along the edge in between (that line stays whole).
    Otherwise it stays at the side of the backing.

    Args:
        side: Position of the left or bottom side of the backing, in pixels.
        edge: Position of the same edge of the axes, in pixels.
        lines: Grid lines that run along the edge, as (position, half width) in pixels.
        reach: Largest gap to the edge that is closed, in pixels.
    """
    if side - edge >= reach:
        return side
    return max([edge] + [g + hw for g, hw in lines if edge - hw <= g and g + hw <= side])


def _high(side, edge, lines, reach):
    """Return where the right or top side of a blanking goes, as `_low` does for the other side."""
    if edge - side >= reach:
        return side
    return min([edge] + [g - hw for g, hw in lines if g <= edge + hw and g - hw >= side])


def seal(fig, reach=3.5):
    """Close the slivers that an opaque backing (behind a text or a legend) leaves beside it.

    Where a backing ends within `reach` pt of an edge of its axes or of another backing, the
    grid is blanked across the gap, so no stub of a grid line shows there. Where a side of a
    backing falls inside the width of a grid line that runs along it, the line is blanked
    along the backing instead of being shaved. A spine that a backing would half-cover is
    drawn on top of it. Only grid lines are hidden: the blanking sits under every mark,
    guide, and spine. Called by save().
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        A = ax.bbox
        grid = {}  # axis name -> [(position px, half width px)]
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            grid[name] = []
            for tick in axis.get_major_ticks():
                if tick.gridline.get_visible():
                    q = ax.transData.transform(
                        (tick.get_loc(), 0) if name == "x" else (0, tick.get_loc())
                    )
                    grid[name].append(
                        (q[0] if name == "x" else q[1], tick.gridline.get_linewidth() * px / 2)
                    )
        boxes = []
        for art, face, B in _backings(ax, r):
            x0, y0 = max(B.x0, A.x0), max(B.y0, A.y0)
            x1, y1 = min(B.x1, A.x1), min(B.y1, A.y1)
            if x1 <= x0 or y1 <= y0:
                continue  # the backing lies outside the axes
            for g, hw in grid["x"]:  # a grid line shaved by the left or right side
                if abs(g - x0) < hw:
                    x0 = g - hw - 0.05 * px
                if abs(g - x1) < hw:
                    x1 = g + hw + 0.05 * px
            for g, hw in grid["y"]:  # or by the bottom or top side
                if abs(g - y0) < hw:
                    y0 = g - hw - 0.05 * px
                if abs(g - y1) < hw:
                    y1 = g + hw + 0.05 * px
            boxes.append(
                (
                    _low(x0, A.x0, grid["x"], reach * px),
                    _low(y0, A.y0, grid["y"], reach * px),
                    _high(x1, A.x1, grid["x"], reach * px),
                    _high(y1, A.y1, grid["y"], reach * px),
                    face,
                )
            )
            for side, sp in ax.spines.items():  # keep a spine whole under a flush backing
                if not sp.get_visible() or sp.get_zorder() > art.get_zorder():
                    continue
                half = sp.get_linewidth() * px / 2
                if side in ("left", "right"):
                    edge, lo, hi = (A.x0 if side == "left" else A.x1), B.x0, B.x1
                else:
                    edge, lo, hi = (A.y0 if side == "bottom" else A.y1), B.y0, B.y1
                if lo < edge + half - 0.01 * px and hi > edge - half + 0.01 * px:
                    sp.set_zorder(art.get_zorder() + 0.1)
        for a in list(boxes):  # a narrow gap between two backings
            for b in boxes:
                ox0, ox1, oy0, oy1 = (
                    max(a[0], b[0]),
                    min(a[2], b[2]),
                    max(a[1], b[1]),
                    min(a[3], b[3]),
                )
                if ox1 > ox0 and 0 < b[1] - a[3] < reach * px:  # b above a
                    boxes.append((ox0, a[3], ox1, b[1], a[4]))
                if oy1 > oy0 and 0 < b[0] - a[2] < reach * px:  # b right of a
                    boxes.append((a[2], oy0, b[0], oy1, a[4]))
        inv = ax.transAxes.inverted()
        for x0, y0, x1, y1, face in boxes:
            (u0, v0), (u1, v1) = inv.transform([(x0, y0), (x1, y1)])
            patch = Rectangle(
                (u0, v0),
                u1 - u0,
                v1 - v0,
                transform=ax.transAxes,
                facecolor=face,
                edgecolor="none",
                linewidth=0,
                zorder=0.9,
            )
            patch.set_in_layout(False)
            ax.add_patch(patch)


def save(fig, path, check=True):
    """Seal the backings, lint, then write a byte-stable PDF at the figure's exact size.

    Args:
        fig: The finished figure; it is closed afterwards.
        path: Path of the PDF.
        check: Lint the figure before it is written.

    Raises:
        RuntimeError: If the lint reports a problem and MOSAIC_FIG_STRICT=1; otherwise a problem
            is only a warning.
    """
    seal(fig)
    if check:
        probs = lint(fig, os.path.basename(str(path)))
        if probs:
            msg = "figure lint:\n  " + "\n  ".join(probs)
            if os.environ.get("MOSAIC_FIG_STRICT") == "1":
                plt.close(fig)
                raise RuntimeError(msg)
            warnings.warn(msg, stacklevel=2)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def preview(pdf, png=None, dpi=220):
    """Rasterize a saved figure with pdftoppm for visual review.

    Args:
        pdf: Path of the figure.
        png: Path of the image; by default the path of the PDF with the suffix .png.
        dpi: Resolution of the image.

    Returns:
        The path of the image.
    """
    png = png or os.path.splitext(str(pdf))[0] + ".png"
    subprocess.run(
        ["pdftoppm", "-r", str(dpi), "-png", "-singlefile", str(pdf), os.path.splitext(png)[0]],
        check=True,
    )
    return png


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "preview":
        print(preview(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    else:
        print(__doc__)
