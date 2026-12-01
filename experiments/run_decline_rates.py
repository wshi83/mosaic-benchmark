"""Refused and unparseable oracle verdicts per cell.

Reads the oracle sweep (results/oracle_sweep/<condition>.jsonl; per pool row
{row_id, gold, labels: {model: 1|0|null}}, null = refused or unparseable) and reports for
every (condition, model) cell:
  - N and the number and rate of null verdicts;
  - the signed gap with null counted as negative, as in run_debias.py;
  - the signed gap on returned verdicts only (null rows dropped from both rates), i.e.
    mosaic.stats.confusion_vs_labels on the raw verdicts.
A cell belongs to the 61-cell main suite iff run_debias.py keeps it (at least 80% valid
verdicts); excluded cells are listed with their null rates. The set of cells and the
null-as-negative gap are checked against results/debias.jsonl.

Outputs:
  results/decline.jsonl       one record per cell, then a summary record
  outputs/tables/decline.tex  the cells with any null verdict, and a summary of the rest

Usage:
    python -m experiments.run_decline_rates
"""

import json

import numpy as np

from mosaic import config
from mosaic.stats import confusion_vs_labels

SWEEP = config.RESULTS_DIR / "oracle_sweep"
DEBIAS = config.RESULTS_DIR / "debias.jsonl"
OUT = config.RESULTS_DIR / "decline.jsonl"
TEX = config.TABLES_DIR / "decline.tex"
THRESH = 0.05  # 5-point threshold on |bias|
VALID_FRAC = 0.8  # run_debias.py's keep rule

# Modality of each condition slug. This is the partition of CORE in run_oracle_sweep.py, copied
# here so that this offline script never imports the module that holds the oracle client.
MODALITY = {
    **{
        s: "text"
        for s in [
            "civil_comments_toxic",
            "civil_comments_threat",
            "amazon_dissatisfied",
            "goemotions_gratitude",
            "goemotions_grief",
            "clinc_travel",
            "massive_calendar_set",
        ]
    },
    **{s: "image" for s in ["coco_person", "coco_hair_drier", "places_outdoor", "inat_bird"]},
    **{s: "audio" for s in ["speech_number", "urban_siren", "cremad_angry"]},
    **{s: "video" for s in ["msrvtt_music", "k400_dancing"]},
}
ORDER = {"text": 0, "image": 1, "video": 2, "audio": 3}


def cells():
    for path in sorted(SWEEP.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(path)]
        gold = np.array([r["gold"] for r in rows]).astype(int)
        for m in sorted({m for r in rows for m in r["labels"]}):
            lab = np.array([r["labels"].get(m) for r in rows], dtype=object)
            yield path.stem, m, gold, lab


def tex_cond(slug):
    head, _, tail = slug.partition("_")
    if head == "civil":  # civil_comments_<x>
        head, tail = "civil_comments", tail.split("_", 1)[1]
    return f"{head}/{tail}".replace("_", "\\_")


def pct(x):
    return f"${x * 100:+.1f}$" if x is not None else "--"


def main():
    recs = []
    for cond, model, gold, lab in cells():
        N = len(gold)
        valid = np.array([x is not None for x in lab])
        n_null = int((~valid).sum())
        in_panel = bool(valid.sum() >= VALID_FRAC * N)
        b0 = confusion_vs_labels(np.where(valid, lab, 0).astype(int), gold)
        bv = confusion_vs_labels(lab, gold)
        n_ret = int(valid.sum())
        rec = {
            "condition": cond,
            "model": model,
            "modality": MODALITY[cond],
            "N": N,
            "n_null": n_null,
            "null_rate": n_null / N,
            "in_panel": in_panel,
            "gold_rate_all": float(gold.mean()),
            "n_returned": n_ret,
            "gold_rate_returned": float(gold[valid].mean()) if n_ret else None,
            "null_pos": int((~valid & (gold == 1)).sum()),
            "null_neg": int((~valid & (gold == 0)).sum()),
            "signed_bias_null0": b0["signed_bias"],
            "signed_bias_returned": bv["signed_bias"] if n_ret else None,
        }
        rec["delta"] = rec["signed_bias_returned"] - rec["signed_bias_null0"] if n_ret else None
        recs.append(rec)

    # Cross-check: the main suite is the set of cells run_debias.py kept, with equal signed bias.
    deb = {(r["condition"], r["model"]): r["signed_bias"] for r in map(json.loads, open(DEBIAS))}
    panel = [r for r in recs if r["in_panel"]]
    assert {(r["condition"], r["model"]) for r in panel} == set(deb), "panel mismatch"
    for r in panel:
        assert abs(r["signed_bias_null0"] - deb[(r["condition"], r["model"])]) < 1e-12
    assert len(panel) == 61, len(panel)

    def mx(rs, key="null_rate"):
        rs = [r for r in rs if r[key] is not None]
        return max(rs, key=lambda r: abs(r[key])) if rs else None

    by_mod = {m: [r for r in panel if r["modality"] == m] for m in ORDER}
    big = mx(panel, "delta")
    summary = {
        "summary": True,
        "n_panel_cells": len(panel),
        "n_panel_cells_by_modality": {m: len(v) for m, v in by_mod.items()},
        "n_panel_cells_with_null": sum(r["n_null"] > 0 for r in panel),
        "n_panel_null_total": sum(r["n_null"] for r in panel),
        "n_panel_labels_total": sum(r["N"] for r in panel),
        "max_null_rate_by_modality": {
            m: (
                {
                    "condition": mx(v)["condition"],
                    "model": mx(v)["model"],
                    "n_null": mx(v)["n_null"],
                    "N": mx(v)["N"],
                    "null_rate": mx(v)["null_rate"],
                }
                if v
                else None
            )
            for m, v in by_mod.items()
        },
        "max_abs_delta": {
            "condition": big["condition"],
            "model": big["model"],
            "delta": big["delta"],
            "signed_bias_null0": big["signed_bias_null0"],
            "signed_bias_returned": big["signed_bias_returned"],
        },
        "sign_changes": [
            (r["condition"], r["model"])
            for r in panel
            if np.sign(r["signed_bias_null0"]) != np.sign(r["signed_bias_returned"])
        ],
        "threshold_crossings": [
            (r["condition"], r["model"])
            for r in panel
            if (abs(r["signed_bias_null0"]) >= THRESH) != (abs(r["signed_bias_returned"]) >= THRESH)
        ],
        "excluded_cells": [
            {
                "condition": r["condition"],
                "model": r["model"],
                "N": r["N"],
                "n_null": r["n_null"],
                "null_rate": r["null_rate"],
                "signed_bias_null0": r["signed_bias_null0"],
                "signed_bias_returned": r["signed_bias_returned"],
            }
            for r in recs
            if not r["in_panel"]
        ],
        "threshold": THRESH,
        "valid_frac_rule": VALID_FRAC,
    }
    with open(OUT, "w") as fo:
        for r in recs:
            fo.write(json.dumps(r) + "\n")
        fo.write(json.dumps(summary) + "\n")
    print(f"wrote {OUT}")
    write_tex(recs, panel, summary)
    print(json.dumps(summary, indent=1))


def write_tex(recs, panel, s):
    shown = sorted(
        [r for r in recs if r["n_null"] > 0],
        key=lambda r: (not r["in_panel"], ORDER[r["modality"]], r["condition"], r["model"]),
    )
    rest = [r for r in panel if r["n_null"] == 0]
    big = s["max_abs_delta"]
    ntot = f"{s['n_panel_labels_total']:,}".replace(",", "{,}")
    cap = (
        r"\caption{\textbf{Declines and unparseable verdicts are rare and flip no "
        r"main-suite bias sign.} Per cell: pool size $N$, null (refused or unparseable) "
        r"verdicts, signed bias as scored in this work (null $=0$), and signed bias on "
        r"returned verdicts only (null rows dropped from both the oracle and the gold "
        r"rate), in points. Only cells with at least one null are listed; the two cells "
        r"below the rule line fail the $80\%$-valid rule and are outside the 61-cell "
        f"main suite. Main-suite nulls: {s['n_panel_null_total']} of "
        f"{ntot} verdicts in {s['n_panel_cells_with_null']} cells. Largest change: "
        f"{tex_cond(big['condition'])}/\\texttt{{{big['model']}}} "
        f"(${big['delta'] * 100:+.1f}$ pts); "
        f"{len(s['sign_changes'])} sign changes and "
        f"{len(s['threshold_crossings'])} crossing"
        f"{'' if len(s['threshold_crossings']) == 1 else 's'} of the 5-point threshold "
        + ", ".join(f"({tex_cond(c)}/\\texttt{{{m}}})" for c, m in s["threshold_crossings"])
        + ".}"
    )
    L = [
        "% Generated by experiments/run_decline_rates.py; do not edit by hand.",
        r"\begin{table}[t]\centering\small\renewcommand\arraystretch{0.92}",
        cap,
        r"\label{tab:decline}",
        r"\adjustbox{max width=\columnwidth}{",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"\textbf{Cond.} & \textbf{mod.} & \textbf{model} & $\boldsymbol N$ & "
        r"\textbf{null} & \textbf{bias} & \textbf{bias$_\text{ret}$} \\",
        r"\midrule",
    ]
    ruled = False
    for r in shown:
        if not r["in_panel"] and not ruled:
            L.append(r"\midrule")
            ruled = True
        L.append(
            f"{tex_cond(r['condition'])} & {r['modality']} & "
            f"\\texttt{{{r['model']}}} & {r['N']} & "
            f"{r['n_null']} ({r['null_rate'] * 100:.1f}\\%) & "
            f"{pct(r['signed_bias_null0'])} & {pct(r['signed_bias_returned'])} \\\\"
        )
    L += [
        r"\midrule",
        f"\\multicolumn{{7}}{{l}}{{\\emph{{Remaining {len(rest)} main-suite cells: no null "
        f"verdicts, so the two bias columns coincide.}}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    TEX.write_text("\n".join(L))
    print(f"wrote {TEX}")


if __name__ == "__main__":
    main()
