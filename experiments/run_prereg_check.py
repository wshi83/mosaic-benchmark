"""Comparison of the study as run with its pre-registration.

The script compares docs/PREREGISTRATION.md (fixed on 2026-06-12; commit 6208405 and its
same-day amendment ced6fa6 are read from the git history) with the registries
mosaic/conditions.py and mosaic/conditions_media.py and with
outputs/tables/predicates.tex, and evaluates the registered hypotheses H1-H3 on the
tracked results as registered:

- predicates and group-by attributes: which of the 51 implemented filter predicates and
  11 group-by attributes are in the registered file, which were added later (date of
  the registry key in git against the condition's first paid oracle call in the cost
  log), which registered items were never run, and differences in wording or taxonomy;
- prevalence: registered against measured native prevalence, both parsed from
  outputs/tables/predicates.tex (`--` = none registered);
- H1 (batched UQE reduces relative error by at least 30% against UQE on vision
  aggregation at equal budget): results/aggregation.jsonl, B = 128, uqe_b16 against uqe,
  per image and video condition and pooled;
- H2 (coverage of the stratified interval within 5 points of nominal): ci90 and ci95 of
  uqe and uqe_b16 in results/aggregation.jsonl, and the perfect-oracle ablation in
  results/ablations.jsonl;
- H3 (UQE Pareto-dominates udf and lc on at least 80% of tier-1 conditions): tier 1 is
  the 13 datasets (the pre-registration names only CelebA as tier 2); error is the mean
  relative error (aggregation, B = 128) or 1 - mean budget-capped F1 (retrieval,
  B = 256), cost is the mean logged cost per query, and dominance means no worse on both
  and strictly better on one.

Result files keep one record per (condition, method, budget, trial), the last one; a
re-run served from the cache keeps the cost of the paid run it repeats. The check needs
the development history that contains the two commits; without it the script leaves the
tracked results/prereg_check.json in place.

Inputs:
    docs/PREREGISTRATION.md, the git history, mosaic/conditions.py,
    mosaic/conditions_media.py, outputs/tables/predicates.tex (written by
    experiments/make_predicates_table.py), results/aggregation.jsonl, retrieval.jsonl,
    groupby.jsonl and ablations.jsonl, and results/ledger.sqlite (opened read-only).

Outputs:
    results/prereg_check.json

Usage:
    python -m experiments.run_prereg_check
"""

import hashlib
import json
import re
import sqlite3
import subprocess
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS, TEXT_GROUPBY, WITHDRAWN
from mosaic.conditions_media import MEDIA_CONDITIONS, MEDIA_GROUPBY
from mosaic.stats import paired_bootstrap_test

ROOT = config.ROOT
OUT = config.RESULTS_DIR / "prereg_check.json"
PREREG = "docs/PREREGISTRATION.md"
# Paths of the same files in the commits that the check dates, which precede the
# reorganization of the repository for release.
PREREG_HIST = "experiments/ext/PREREGISTRATION.md"
REGISTRY_HIST = {"text": "uqe/ext_conditions.py", "media": "uqe/ext_conditions_media.py"}
FREEZE_COMMIT, AMEND_COMMIT = "6208405", "ced6fa6"
TZ = ZoneInfo("America/Chicago")
VISION = {"image", "video"}

# The registered file, transcribed item by item. The phrase is the registered wording,
# verbatim from PREREGISTRATION.md at commit 6208405; the key is the registry key that
# implements the item, or None.
REG_PRED = [
    # Columns: dataset, slot, registered phrase, registry key.
    (
        "civil_comments",
        "AGG",
        "the comment is toxic (rude or disrespectful)",
        "civil_comments/toxic",
    ),
    ("civil_comments", "AGG", "the comment insults someone", "civil_comments/insult"),
    ("civil_comments", "RETR", "severely hateful or abusive comment", "civil_comments/severe"),
    ("civil_comments", "RARE", "contains a threat of violence", "civil_comments/threat"),
    ("amazon", "AGG", "the reviewer is dissatisfied with the product", "amazon/dissatisfied"),
    ("amazon", "AGG", "fully satisfied and would recommend", "amazon/fully_satisfied"),
    ("amazon", "RETR", "reports the product broke, failed, or was unusable", "amazon/broken"),
    ("amazon", "RARE", "1-star within Gift_Cards", "amazon/onestar_giftcard"),
    ("amazon", "MIXED", 'COUNT WHERE "dissatisfied" AND verified_purchase=true', None),
    ("goemotions", "AGG", "expresses gratitude", "goemotions/gratitude"),
    ("goemotions", "AGG", "expresses anger or annoyance", "goemotions/anger"),
    ("goemotions", "RETR", "the commenter is afraid or nervous", "goemotions/fear"),
    ("goemotions", "RARE", "expresses grief or mourning", "goemotions/grief"),
    ("clinc", "AGG", "the query is about travel (flights, visas, vacation plans)", "clinc/travel"),
    ("clinc", "AGG", "about cooking, food, or restaurants", "clinc/kitchen"),
    ("clinc", "RETR", "wants to cancel, freeze, or stop something", "clinc/cancel"),
    ("clinc", "RARE", "out-of-scope queries", "clinc/oos"),
    ("massive", "AGG", "wants to create or modify a calendar entry", "massive/calendar_set"),
    ("massive", "AGG", "asks about the weather", "massive/weather"),
    ("massive", "RETR", "complains about or adjusts audio volume", "massive/audio_volume"),
    ("massive", "RARE", "asks how to cook something", "massive/cooking"),
    ("coco", "AGG", "the image contains at least one person", "coco/person"),
    ("coco", "AGG", "contains a dog", "coco/dog"),
    ("coco", "AVG", "how many distinct objects are in the image", None),
    ("coco", "RETR", "contains a traffic light", "coco/traffic_light"),
    ("coco", "RARE", "contains a hair drier", "coco/hair_drier"),
    ("inat", "AGG", "the organism is a bird", "inat/bird"),
    ("inat", "AGG", "is a plant", "inat/plant"),
    ("inat", "AGG", "is a fungus", "inat/fungus"),
    ("inat", "RETR", "shows an insect on a flower", "inat/insect"),
    ("inat", "RARE", "single rare species common-name conditions", None),
    ("places", "AGG", "an outdoor scene", "places/outdoor"),
    ("places", "AGG", "a place where food is prepared or served", "places/food"),
    ("places", "RETR", "an ice skating rink", "places/ice_rink"),
    ("speech", "AGG", "the speaker says a number word", "speech/number"),
    ("speech", "AGG", "says a movement/direction command (up/down/left/right)", "speech/movement"),
    ("speech", "RETR", "the speaker says 'stop'", "speech/stop"),
    ("speech", "RARE", "says 'forward' or 'backward'", "speech/fwd_bwd"),
    ("urban", "AGG", "a dog is barking", "urban/dog_bark"),
    ("urban", "AGG", "construction/machinery noise", "urban/construction"),
    ("urban", "RETR", "an emergency siren is sounding", "urban/siren"),
    ("urban", "RARE", "a gunshot is heard", "urban/gunshot"),
    ("cremad", "AGG", "the speaker sounds angry", "cremad/angry"),
    ("cremad", "AGG", "sounds emotionally neutral", "cremad/neutral"),
    ("cremad", "RETR", "the speaker sounds fearful", "cremad/fear"),
    ("msrvtt", "AGG", "a music video or music performance", "msrvtt/music"),
    ("msrvtt", "AGG", "about food or cooking", "msrvtt/food"),
    ("msrvtt", "RETR", "shows cooking", "msrvtt/cooking"),
    ("msrvtt", "RARE", "is an advertisement", "msrvtt/ad"),
    ("k400", "AGG", "people are dancing", "k400/dancing"),
    ("k400", "AGG", "involves a musical instrument", "k400/instrument"),
    ("k400", "RARE", "someone is playing guitar", "k400/guitar"),
]
REG_GROUPBY = [
    # Columns: dataset, registered attribute (verbatim), registered G, registry key, taxonomy note.
    (
        "civil_comments",
        "dominant toxicity subtype among toxic rows",
        5,
        "civil_comments/subtype",
        None,
    ),
    ("amazon", "what kind of product is being reviewed", 2, "amazon/category", None),
    ("goemotions", "emotion (28-way)", 28, "goemotions/emotion", None),
    ("clinc", "domain (10-way; GT via published intent->domain map)", 10, "clinc/domain", None),
    ("massive", "scenario (18-way)", 18, "massive/scenario", None),
    ("coco", "supercategory of the most prominent object (12-way)", 12, "coco/supercategory", None),
    (
        "inat",
        "taxonomic class (13-way kingdom/class level)",
        13,
        "inat/kingdom",
        "implemented at kingdom level (measured G = 3), not the registered 13-way class level",
    ),
    (
        "places",
        "16 scene super-categories (devkit hierarchy)",
        16,
        "places/in_out",
        "implemented as indoor/outdoor (G = 2), not the registered 16 super-categories",
    ),
    ("speech", "spoken word (35-way)", 35, None, None),
    ("urban", "sound source (10-way published taxonomy)", 10, "urban/source", None),
    ("cremad", "emotion (6-way)", 6, "cremad/emotion", None),
    ("msrvtt", "category (20-way)", 20, "msrvtt/category", None),
    ("k400", "coarse parent action groups (~38)", 38, None, None),
]
# Registered protocol items that were not run as registered, each with its evidence;
# main() copies them into the output.
REG_PROTOCOL = [
    (
        "methods",
        "LOTUS sem_agg and sem_topk",
        "experiments/lotus_baseline.py calls only sem_filter; no sem_agg/sem_topk call "
        "anywhere in the repository",
    ),
    ("methods", "Palimpzest (where workload maps)", "no Palimpzest code, result, or ledger tag"),
    (
        "methods",
        "lc baseline on image/audio/video conditions",
        "lc rows exist only for the 20 text predicates (results/aggregation.jsonl, "
        "results/retrieval.jsonl)",
    ),
    (
        "budgets",
        "budget sweeps B in {32,...,1024} on COCO and Speech Commands",
        "only Civil Comments (civil_comments/toxic aggregation) was swept",
    ),
    (
        "oracles",
        "oracle-sensitivity ablation with Claude Haiku 4.5",
        "ablations.jsonl oracle_sensitivity has gpt-5.5 only (6 conditions x 5 trials); "
        "no ext/ablation/oracle/*/claude-* ledger tag",
    ),
    ("datasets", "COCO train2017 (118,287 images) scale run", "no ledger tag or result"),
    (
        "metrics",
        "bootstrap CI with 1,000 resamples",
        "the runs use n_boot = 500 (run_text.py, run_media.py) and 400 for the perfect-oracle "
        "ablation (mosaic/stats.py)",
    ),
    (
        "seeds",
        "8 trials (seeds 0..7) for cheap text",
        "text aggregation at B = 128 uses 8 trials; text retrieval uses 3 (see trials_by_task)",
    ),
    (
        "methods",
        "uqe-batched default batch size 32 (frozen text)",
        "amended in the same file at ced6fa6 (2026-06-12 15:33:32 CDT) to 16 after the paid "
        "smoke probes probe/row, probe/b16, probe/b32 (15:28 CDT); H1 is evaluated on the "
        "amended default uqe_b16",
    ),
]
# Manual classification of the registered against the implemented WHERE wording. Every
# predicate not listed here differs at most cosmetically: an added subject such as "the
# comment" or "the user", or an article. "substantive" means that the implemented prompt
# adds or drops a semantic qualifier; "clarifying" means that the added text spells out the
# registered ground-truth rule.
WORDING = {
    "civil_comments/toxic": ("substantive", "adds 'or unreasonable' to 'rude or disrespectful'"),
    "clinc/kitchen": ("substantive", "'restaurants' -> 'dining'"),
    "inat/insect": (
        "substantive",
        "drops 'on a flower' (the registered GT was already approximated by Insecta)",
    ),
    "msrvtt/food": ("substantive", "adds 'drink' (GT = food/drink or cooking category)"),
    "places/food": ("substantive", "adds 'or drink'"),
    "civil_comments/insult": ("clarifying", "'someone' -> 'a person or group'"),
    "goemotions/grief": ("clarifying", "adds 'over a loss'"),
    "k400/instrument": ("clarifying", "adds 'playing'"),
    "massive/cooking": ("clarifying", "adds 'or for a recipe' (GT = cooking_query intent)"),
    "speech/number": ("clarifying", "adds '(zero through nine)'"),
    "speech/movement": (
        "clarifying",
        "'movement/direction command (up/down/left/right)' -> "
        "'movement direction (up, down, left, or right)'",
    ),
    "urban/construction": (
        "clarifying",
        "enumerates the registered GT classes (drilling, jackhammer, engine idling)",
    ),
    "clinc/oos": ("clarifying", "the registered prompt gives the 10-domain scope list"),
    "amazon/onestar_giftcard": (
        "clarifying",
        "only the label rule was registered; the prompt wording was not",
    ),
}
EXPLORATORY = [
    "the main suite of 61 cells over seven oracles (run_oracle_sweep.py, run_debias.py, "
    "run_bias_ci.py); the registered oracles are gpt-5.4-nano and gpt-audio-mini, with a "
    "gpt-5.5 + Haiku sensitivity subset",
    "the gold-anchor analyses, PPI and PPI++ (run_debias.py, run_anchor_*.py)",
    "WSR betting intervals (run_lambda_wsr.py)",
    "the simultaneous group-by band (run_groupby_band.py, run_gband_*.py)",
    "the retrieval interval (run_retrieval_ppi.py)",
    "the larger pools at native prevalence (run_largepool.py, reanalyze_largepool*.py)",
    "the two-phase estimator on a sampled pool (run_sampledpool.py)",
    "the paraphrase and few-shot prompt ablations (run_prompt_ablations.py)",
    "the decline and unparseable re-scoring (run_decline_rates.py)",
    "the cell-level coverage summaries (run_cell_coverage.py)",
    "the engine with a nested gold anchor (run_engine_anchor.py)",
    "the reasoning-on oracle control, run 2026-11-03 (run_reasoning_control.py)",
]


def git(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def dedup(name):
    """Return one record per (condition, method, budget, trial) of a result file.

    For group-by records the group-by key takes the place of the condition. The last record
    wins. A re-run served from the cache keeps the cost of the paid record it repeats,
    because its oracle calls cost what that record logged.
    """
    d = {}
    for line in (config.RESULTS_DIR / name).read_text().splitlines():
        r = json.loads(line)
        k = (r.get("condition") or r.get("config"), r["method"], r.get("budget"), r.get("trial"))
        if k in d and not r.get("cost_usd") and (d[k].get("cost_usd") or 0) > 0:
            r = dict(r, cost_usd=d[k]["cost_usd"])
        d[k] = r
    return list(d.values())


def iso(ts):
    return datetime.fromtimestamp(ts, TZ).isoformat(timespec="seconds") if ts else None


def parse_pct(cell):
    r"""Parse a prevalence cell of the predicates table.

    "8.0\%" gives lo = hi = 8.0, "$\sim$10\%" is marked approximate, "13--15\%" gives a
    range, and "--" (nothing registered) gives None.

    Returns:
        A dict with the keys lo, hi, approx and raw, or None.
    """
    c = cell.strip()
    if c == "--":
        return None
    approx = "sim" in c
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", c)]
    return {"lo": min(nums), "hi": max(nums), "approx": approx, "raw": c}


def predicates_tex():
    """Return the task and the registered and measured cells of each row of predicates.tex."""
    rows = {}
    for line in (config.TABLES_DIR / "predicates.tex").read_text().splitlines():
        if " & " not in line or line.startswith("\\textbf") or "multicolumn" in line:
            continue
        cells = [c.strip() for c in line.rstrip("\\ ").split(" & ")]
        if len(cells) < 6:
            continue
        key = cells[0].replace("\\_", "_").replace("$^\\dagger$", "")
        rows[key] = {"task": cells[1], "prereg": cells[-2], "meas": cells[-1]}
    return rows


def prevalence_audit(tex):
    out = []
    for key, r in tex.items():
        if r["task"] == "group-by":
            g_reg = int(re.findall(r"\d+", r["prereg"])[0])
            g_meas = int(re.findall(r"\d+", r["meas"])[0])
            out.append(
                {
                    "key": key,
                    "kind": "group-by",
                    "G_prereg": g_reg,
                    "G_meas": g_meas,
                    "match": g_reg == g_meas,
                }
            )
            continue
        reg, meas = parse_pct(r["prereg"]), parse_pct(r["meas"])["lo"]
        rec = {
            "key": key,
            "kind": "predicate",
            "prereg": r["prereg"],
            "meas": r["meas"],
            "meas_pct": meas,
        }
        if reg is None:
            rec.update(registered=False)
        else:
            if reg["lo"] <= meas <= reg["hi"]:
                ratio = 1.0
            else:
                ratio = max(meas / reg["hi"], reg["lo"] / meas)
            rec.update(
                registered=True,
                reg_lo=reg["lo"],
                reg_hi=reg["hi"],
                approx=reg["approx"],
                ratio_off=round(ratio, 4),
            )
        out.append(rec)
    preds = [r for r in out if r["kind"] == "predicate"]
    reg = [r for r in preds if r["registered"]]

    def beyond(t):
        return sorted([r["key"] for r in reg if r["ratio_off"] > t])

    return {
        "rule": "ratio_off = 1 if measured lies in the registered range (a point value "
        "is a degenerate range), else max(meas/hi, lo/meas); both columns are "
        "read from predicates.tex at their printed precision, so ratios <= 1.10 "
        "are within rounding of the printed values",
        "n_predicates": len(preds),
        "n_no_registered_prevalence": len(preds) - len(reg),
        "no_registered_prevalence": sorted(r["key"] for r in preds if not r["registered"]),
        "n_registered": len(reg),
        "n_within_rounding_le_1.10": sum(r["ratio_off"] <= 1.10 for r in reg),
        "off_gt_1.10": beyond(1.10),
        "n_off_gt_1.10": len(beyond(1.10)),
        "off_gt_1.25": beyond(1.25),
        "n_off_gt_1.25": len(beyond(1.25)),
        "off_ge_2x": sorted(r["key"] for r in reg if r["ratio_off"] >= 2.0),
        "max_off": max(reg, key=lambda r: r["ratio_off"]),
        "groupby_G_mismatch": [r for r in out if r["kind"] == "group-by" and not r["match"]],
        "rows": out,
    }


def accounting(ledger_rows):
    """Match the implemented predicates and group-by attributes with the registered ones.

    Args:
        ledger_rows: (timestamp, tag) of every paid call in the cost log.
    """
    implemented = {
        **{k: ("text", v) for k, v in TEXT_CONDITIONS.items()},
        **{k: (v["modality"], v) for k, v in MEDIA_CONDITIONS.items()},
    }
    gb_impl = {
        **{k: ("text", v) for k, v in TEXT_GROUPBY.items()},
        **{k: (v["modality"], v) for k, v in MEDIA_GROUPBY.items()},
    }
    src = {
        **{k: REGISTRY_HIST["text"] for k in {**TEXT_CONDITIONS, **TEXT_GROUPBY}},
        **{k: REGISTRY_HIST["media"] for k in {**MEDIA_CONDITIONS, **MEDIA_GROUPBY}},
    }
    first_paid = {}
    for k in list(implemented) + list(gb_impl):
        ts = [t for t, tag in ledger_rows if f"/{k}/" in tag + "/"]
        first_paid[k] = min(ts) if ts else None

    def added(k):
        log = git("log", "--format=%ci %h", f'-S"{k}"', "--", src[k]).strip().splitlines()
        return log[-1] if log else None

    reg_keys = {k for _, _, _, k in REG_PRED if k}
    preds = []
    for k, (mod, v) in sorted(implemented.items()):
        item = next((x for x in REG_PRED if x[3] == k), None)
        rec = {
            "key": k,
            "modality": mod,
            "task": v["task"],
            "where": v["where"],
            "in_frozen_file": k in reg_keys,
            "registry_added": added(k),
            "first_paid_oracle_call": iso(first_paid[k]),
        }
        if item:
            rec["registered_phrase"] = item[2]
            rec["wording_change"] = WORDING.get(k, ("cosmetic_or_none", None))[0]
            rec["wording_note"] = WORDING.get(k, (None, None))[1]
        preds.append(rec)
    gbs = []
    for k, (mod, v) in sorted(gb_impl.items()):
        item = next((x for x in REG_GROUPBY if x[3] == k), None)
        gbs.append(
            {
                "key": k,
                "modality": mod,
                "attribute": v["attribute"],
                "in_frozen_file": item is not None,
                "registered_attribute": item[1] if item else None,
                "taxonomy_deviation": item[4] if item else None,
                "registry_added": added(k),
                "first_paid_oracle_call": iso(first_paid[k]),
            }
        )
    never = [{"slot": f"{d} {s}", "registered": p} for d, s, p, k in REG_PRED if k is None] + [
        {"slot": f"{d} GROUPBY", "registered": a} for d, a, _, k, _ in REG_GROUPBY if k is None
    ]
    later = [r for r in preds if not r["in_frozen_file"]]

    def commit_after_call(r):
        if not (r["registry_added"] and r["first_paid_oracle_call"]):
            return False
        added_ts = datetime.strptime(r["registry_added"].rsplit(" ", 1)[0], "%Y-%m-%d %H:%M:%S %z")
        return added_ts > datetime.fromisoformat(r["first_paid_oracle_call"])

    return {
        "n_implemented_predicates": len(preds),
        "n_implemented_groupby": len(gbs),
        "n_registered_predicate_slots": len(REG_PRED),
        "n_registered_groupby_slots": len(REG_GROUPBY),
        "n_predicates_in_frozen_file": sum(r["in_frozen_file"] for r in preds),
        "predicates_added_after_freeze": later,
        "n_groupby_in_frozen_file": sum(r["in_frozen_file"] for r in gbs),
        "registered_conditions_never_run": never,
        "registry_commit_after_first_paid_call": [
            {
                "key": r["key"],
                "registry_added": r["registry_added"],
                "first_paid_oracle_call": r["first_paid_oracle_call"],
            }
            for r in preds + gbs
            if commit_after_call(r)
        ],
        "wording_changes": {
            cls: [
                {
                    "key": r["key"],
                    "registered": r["registered_phrase"],
                    "implemented": r["where"],
                    "note": r["wording_note"],
                }
                for r in preds
                if r.get("wording_change") == cls
            ]
            for cls in ("substantive", "clarifying")
        },
        "groupby_taxonomy_deviations": [
            {
                "key": g["key"],
                "registered": g["registered_attribute"],
                "note": g["taxonomy_deviation"],
            }
            for g in gbs
            if g["taxonomy_deviation"]
        ],
        "predicates": preds,
        "groupby": gbs,
    }


def modality_of(cond):
    if cond in TEXT_CONDITIONS:
        return "text"
    return MEDIA_CONDITIONS[cond]["modality"]


def h1(agg):
    """Evaluate H1: uqe_b16 against uqe on image and video aggregation at B = 128."""
    per = defaultdict(lambda: defaultdict(dict))
    for r in agg:
        if (
            r["budget"] == 128
            and r["method"] in ("uqe", "uqe_b16")
            and modality_of(r["condition"]) in VISION
        ):
            per[r["condition"]][r["method"]][r["trial"]] = r["rel_err"]
    rows = []
    for c in sorted(per):
        tr = sorted(set(per[c]["uqe"]) & set(per[c]["uqe_b16"]))
        u = float(np.mean([per[c]["uqe"][t] for t in tr]))
        b = float(np.mean([per[c]["uqe_b16"][t] for t in tr]))
        red = 1 - b / u if u > 0 else None
        rows.append(
            {
                "condition": c,
                "modality": modality_of(c),
                "n_trials": len(tr),
                "uqe_rel_err": u,
                "uqe_b16_rel_err": b,
                "rel_reduction": red,
                "meets_30pct": red is not None and red >= 0.30,
            }
        )

    def pooled(rs):
        u = np.array([r["uqe_rel_err"] for r in rs])
        b = np.array([r["uqe_b16_rel_err"] for r in rs])
        return {
            "n_conditions": len(rs),
            "n_meet_30pct": sum(r["meets_30pct"] for r in rs),
            "mean_uqe_rel_err": float(u.mean()),
            "mean_uqe_b16_rel_err": float(b.mean()),
            "pooled_rel_reduction": float(1 - b.mean() / u.mean()),
            "median_per_condition_reduction": float(np.median([r["rel_reduction"] for r in rs])),
            "paired_bootstrap_uqe_minus_b16": paired_bootstrap_test(u, b, seed=0),
        }

    img = [r for r in rows if r["modality"] == "image"]
    res = {
        "registered": "uqe-batched >= 30% rel. error reduction vs uqe on vision "
        "aggregation at equal budget",
        "operationalised": "B = 128; uqe_b16 (amended default) vs uqe; mean rel_err over "
        "matched trials per condition; vision = image + video "
        "(video frames use the vision oracle)",
        "image_and_video": pooled(rows),
        "image_only": pooled(img),
        "per_condition": rows,
    }
    res["holds_pooled"] = bool(res["image_and_video"]["pooled_rel_reduction"] >= 0.30)
    res["holds_per_condition_majority"] = bool(
        res["image_and_video"]["n_meet_30pct"] > res["image_and_video"]["n_conditions"] / 2
    )
    return res


def h2(agg, abl):
    """Evaluate H2: coverage of the stratified interval with the real and a perfect oracle."""

    def cov(rs, lv):
        k = "ci90" if lv == 0.90 else "ci95"
        hits = [int(r[k][0] <= r["true"] <= r[k][1]) for r in rs if k in r]
        return (float(np.mean(hits)) if hits else None), len(hits)

    out = {
        "registered": "stratified CI coverage within +-5pp of nominal (90/95)",
        "interval": "stratified bootstrap (mosaic.stats.stratified_bootstrap_ci; 500 "
        "resamples in the runs, 400 in the perfect-oracle ablation)",
    }
    for m in ("uqe", "uqe_b16"):
        rs = [r for r in agg if r["method"] == m]
        for scope, sub in (("all_budgets", rs), ("B128", [r for r in rs if r["budget"] == 128])):
            for lv in (0.90, 0.95):
                c, n = cov(sub, lv)
                out[f"real_oracle_{m}_{scope}_cov{int(lv * 100)}"] = {
                    "coverage": c,
                    "n_runs": n,
                    "nominal": lv,
                    "within_5pp": bool(c is not None and abs(c - lv) <= 0.05),
                }
    rs = [r for r in agg if r["method"] == "uqe" and r["budget"] == 128 and "ci95" in r]
    byc = defaultdict(list)
    for r in rs:
        byc[r["condition"]].append(int(r["ci95"][0] <= r["true"] <= r["ci95"][1]))
    out["real_oracle_uqe_B128_cov95_per_condition"] = {
        "n_conditions": len(byc),
        "n_within_5pp": int(sum(abs(np.mean(v) - 0.95) <= 0.05 for v in byc.values())),
    }
    po = {r["condition"]: r for r in abl if r["ablation"] == "ci_coverage_perfect_oracle"}
    for lv in (90, 95):
        vals = [r[f"cov{lv}"] for r in po.values()]
        out[f"perfect_oracle_cov{lv}"] = {
            "mean_coverage": float(np.mean(vals)),
            "n_conditions": len(vals),
            "nominal": lv / 100,
            "within_5pp": bool(abs(np.mean(vals) - lv / 100) <= 0.05),
            "n_conditions_within_5pp": int(sum(abs(v - lv / 100) <= 0.05 for v in vals)),
            "min": min(vals),
            "max": max(vals),
        }
    c, n = cov([r for r in agg if r["method"] in ("uqe", "uqe_b16", "uqe_b32")], 0.95)
    out["real_oracle_all_uqe_variants_cov95"] = {"coverage": c, "n_runs": n}
    raw = [
        json.loads(l)
        for l in (config.RESULTS_DIR / "aggregation.jsonl").read_text().splitlines()
        if "ci95_covers" in l
    ]
    out["raw_rows_all_uqe_variants_cov95"] = {
        "coverage": float(np.mean([r["ci95_covers"] for r in raw])),
        "n_runs": len(raw),
        "note": "every cached record of uqe, uqe_b16 and uqe_b32, without deduplication",
    }
    out["holds_real_oracle"] = bool(
        out["real_oracle_uqe_all_budgets_cov95"]["within_5pp"]
        and out["real_oracle_uqe_all_budgets_cov90"]["within_5pp"]
    )
    out["holds_perfect_oracle"] = bool(
        out["perfect_oracle_cov95"]["within_5pp"] and out["perfect_oracle_cov90"]["within_5pp"]
    )
    return out


def h3(agg, retr, gb):
    """Evaluate H3: Pareto dominance of UQE over udf and lc in error and cost."""

    def summarise(rows, task):
        acc = defaultdict(lambda: defaultdict(lambda: {"err": [], "cost": []}))
        B = 128 if task == "agg" else 256
        for r in rows:
            if r["budget"] != B:
                continue
            err = r["rel_err"] if task == "agg" else 1 - r["f1"]
            acc[r["condition"]][r["method"]]["err"].append(err)
            acc[r["condition"]][r["method"]]["cost"].append(r["cost_usd"])
        return {
            c: {
                m: {
                    "err": float(np.mean(v["err"])),
                    "cost": float(np.mean(v["cost"])),
                    "n": len(v["err"]),
                }
                for m, v in ms.items()
            }
            for c, ms in acc.items()
        }

    def dom(a, b):
        return (
            a["err"] <= b["err"]
            and a["cost"] <= b["cost"]
            and (a["err"] < b["err"] or a["cost"] < b["cost"])
        )

    cells = []
    for task, rows in (("agg", agg), ("retr", retr)):
        for c, ms in sorted(summarise(rows, task).items()):
            if c in WITHDRAWN:  # its hidden-label map is not the predicate's
                continue
            for u in ("uqe", "uqe_b16"):
                if u not in ms:
                    continue
                rec = {
                    "condition": c,
                    "task": task,
                    "modality": modality_of(c),
                    "uqe": u,
                    "metrics": {m: ms[m] for m in (u, "udf", "lc") if m in ms},
                }
                rec["dom_udf"] = dom(ms[u], ms["udf"]) if "udf" in ms else None
                rec["dom_lc"] = dom(ms[u], ms["lc"]) if "lc" in ms else None
                rec["dom_both"] = (
                    (rec["dom_udf"] and rec["dom_lc"]) if rec["dom_lc"] is not None else None
                )
                cells.append(rec)
    res = {
        "registered": "UQE Pareto-dominates udf and lc on >= 80% of tier-1 conditions",
        "tier1": "the 13 datasets of the benchmark (all registered datasets; "
        "PREREGISTRATION.md names only CelebA as tier 2)",
        "error": "aggregation: mean rel_err at B=128; retrieval: 1 - mean F1 at B=256",
        "cost": "mean ledger cost_usd per query (cost_usd field of each result row)",
        "dominance": "err <= and cost <=, one strictly",
    }
    for u in ("uqe", "uqe_b16"):
        cs = [c for c in cells if c["uqe"] == u]
        both = [c for c in cs if c["dom_both"] is not None]
        res[u] = {
            "n_cells": len(cs),
            "n_cells_with_lc": len(both),
            "n_dom_both_on_cells_with_lc": sum(c["dom_both"] for c in both),
            "frac_dom_both_on_cells_with_lc": sum(c["dom_both"] for c in both) / len(both),
            "n_dom_both_over_all_cells": sum(bool(c["dom_both"]) for c in cs),
            "frac_dom_both_over_all_cells": sum(bool(c["dom_both"]) for c in cs) / len(cs),
            "n_dom_udf": sum(bool(c["dom_udf"]) for c in cs),
            "frac_dom_udf": sum(bool(c["dom_udf"]) for c in cs) / len(cs),
            "n_dom_lc": sum(bool(c["dom_lc"]) for c in both),
            "n_lower_err_than_udf": sum(
                c["metrics"][u]["err"] < c["metrics"]["udf"]["err"]
                for c in cs
                if "udf" in c["metrics"]
            ),
            "n_cheaper_than_udf": sum(
                c["metrics"][u]["cost"] < c["metrics"]["udf"]["cost"]
                for c in cs
                if "udf" in c["metrics"]
            ),
        }
    gbm = defaultdict(lambda: defaultdict(lambda: {"err": [], "cost": []}))
    for r in gb:
        gbm[r["config"]][r["method"]]["err"].append(r["emd"])
        gbm[r["config"]][r["method"]]["cost"].append(r["cost_usd"])
    gcells = []
    for c, ms in sorted(gbm.items()):
        m = {
            k: {"err": float(np.mean(v["err"])), "cost": float(np.mean(v["cost"]))}
            for k, v in ms.items()
        }
        if "uqe" in m and "lc" in m:
            gcells.append({"config": c, "metrics": m, "dom_lc": dom(m["uqe"], m["lc"])})
    res["groupby_vs_lc_supplementary"] = {
        "n": len(gcells),
        "n_dom_lc": int(sum(g["dom_lc"] for g in gcells)),
        "note": "group-by has no udf baseline; error = mean EMD",
        "cells": gcells,
    }
    res["holds"] = bool(res["uqe"]["frac_dom_both_over_all_cells"] >= 0.80)
    res["holds_on_cells_with_lc"] = bool(res["uqe"]["frac_dom_both_on_cells_with_lc"] >= 0.80)
    res["cells"] = cells
    return res


def trials_by_task(agg, retr):
    """Return the distinct numbers of uqe trials per condition, by task and modality."""
    out = {}
    for name, rows, B in (("agg_B128", agg, 128), ("retr_B256", retr, 256)):
        t = defaultdict(set)
        for r in rows:
            if r["budget"] == B and r["method"] == "uqe":
                t[modality_of(r["condition"])].add((r["condition"], r["trial"]))
        out[name] = {
            m: sorted({len([1 for c2, _ in v if c2 == c]) for c, _ in v}) for m, v in t.items()
        }
    return out


def history_available():
    """Return whether the git history contains the freeze commit.

    The check dates commits with `git log -S`, so it needs the development history. A
    squashed export does not have it; the committed results/prereg_check.json is then the
    record.
    """
    r = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{FREEZE_COMMIT}^{{commit}}"],
        capture_output=True,
    )
    return r.returncode == 0


def main():
    if not history_available():
        print(
            f"[skip] run_prereg_check needs the git history that contains the freeze commit "
            f"{FREEZE_COMMIT}; the committed results/prereg_check.json is the record."
        )
        return
    frozen = git("show", f"{FREEZE_COMMIT}:{PREREG_HIST}")
    current = (ROOT / PREREG).read_text()
    con = sqlite3.connect(f"file:{config.LEDGER_DB}?mode=ro", uri=True)
    ledger = con.execute("SELECT ts, tag FROM calls WHERE cached = 0").fetchall()
    first_any = con.execute(
        "SELECT MIN(ts) FROM calls WHERE cached = 0 AND tag NOT LIKE "
        "'agg/%' AND tag NOT LIKE 'retr/%' AND tag NOT LIKE 'groupby/%' "
        "AND tag NOT LIKE 'probe/clevr%' AND tag NOT LIKE 'probe2%' "
        "AND tag NOT LIKE 'probe3%' AND tag NOT IN "
        "('embed/imdb','embed/abcd','embed/airdialog')"
    ).fetchone()[0]
    first_oracle = con.execute(
        "SELECT MIN(ts) FROM calls WHERE cached = 0 AND tag LIKE 'ext/%'"
    ).fetchone()[0]
    con.close()
    agg = dedup("aggregation.jsonl")
    retr = dedup("retrieval.jsonl")
    gb = dedup("groupby.jsonl")
    abl = [json.loads(l) for l in (config.RESULTS_DIR / "ablations.jsonl").read_text().splitlines()]
    freeze_ci = git("log", "-1", "--format=%ci", FREEZE_COMMIT).strip()
    amend_ci = git("log", "-1", "--format=%ci", AMEND_COMMIT).strip()
    res = {
        "generated_by": "experiments/run_prereg_check.py",
        "prereg_file": {
            "path": PREREG,
            "freeze_commit": FREEZE_COMMIT,
            "freeze_commit_time": freeze_ci,
            "amendment_commit": AMEND_COMMIT,
            "amendment_commit_time": amend_ci,
            "amendment": "batch sizes {1,8,32,50}; default 32 -> batch-size ablation "
            "{1,8,16,32,50}; default 16 (smoke-gate calibration)",
            "sha256_frozen": hashlib.sha256(frozen.encode()).hexdigest(),
            "sha256_current": hashlib.sha256(current.encode()).hexdigest(),
            "edited_since_amendment": git("show", f"{AMEND_COMMIT}:{PREREG_HIST}") != current,
            "first_paid_mosaic_call": iso(first_any),
            "first_paid_mosaic_oracle_call": iso(first_oracle),
            "frozen_file_mentions": {
                w: bool(re.search(rf"\\b{w}", frozen, re.I))
                for w in (
                    "paraphrase",
                    "anchor",
                    "PPI",
                    "panel",
                    "few-shot",
                    "Holm",
                    "WSR",
                    "band",
                    "two-phase",
                )
            },
        },
        "accounting": accounting(ledger),
        "protocol_items_not_run_as_registered": [
            {"area": a, "registered": r, "evidence": e} for a, r, e in REG_PROTOCOL
        ],
        "trials_by_task": trials_by_task(agg, retr),
        "prevalence": prevalence_audit(predicates_tex()),
        "H1": h1(agg),
        "H2": h2(agg, abl),
        "H3": h3(agg, retr, gb),
        "exploratory_analyses": EXPLORATORY,
    }
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"wrote {OUT}")
    a, p = res["accounting"], res["prevalence"]
    print(
        f"predicates: {a['n_implemented_predicates']} implemented, "
        f"{a['n_predicates_in_frozen_file']} in frozen file; added later: "
        f"{[r['key'] for r in a['predicates_added_after_freeze']]}"
    )
    print(
        f"group-bys: {a['n_implemented_groupby']} implemented, "
        f"{a['n_groupby_in_frozen_file']} in frozen file"
    )
    print("never run:", [x["slot"] for x in a["registered_conditions_never_run"]])
    print(
        f"prevalence: {p['n_no_registered_prevalence']} unregistered; "
        f">1.10x off: {p['n_off_gt_1.10']} {p['off_gt_1.10']}; "
        f">1.25x: {p['n_off_gt_1.25']}; >=2x: {p['off_ge_2x']}"
    )
    h = res["H1"]["image_and_video"]
    print(
        f"H1: {h['n_meet_30pct']}/{h['n_conditions']} meet 30%; pooled "
        f"{h['pooled_rel_reduction']:.1%}; image-only "
        f"{res['H1']['image_only']['n_meet_30pct']}/{res['H1']['image_only']['n_conditions']}"
    )
    h2r = res["H2"]
    print(
        "H2:",
        {
            k: (v["coverage"], v["n_runs"])
            for k, v in h2r.items()
            if k.startswith("real_oracle_uqe_") and "coverage" in v
        },
        h2r["perfect_oracle_cov90"]["mean_coverage"],
        h2r["perfect_oracle_cov95"]["mean_coverage"],
    )
    for u in ("uqe", "uqe_b16"):
        print("H3", u, {k: v for k, v in res["H3"][u].items()})


if __name__ == "__main__":
    main()
