"""Split the logged API spend by study and write results/cost_summary.json.

Reads the cost log results/ledger.sqlite read-only (table `calls`: ts, model, tag,
input_tokens, output_tokens, cost_usd, cached) and assigns every row to one part by its tag
and date:

  uqe_reproduction  the validation of the reimplementation of UQE (Dai et al., 2024) on
                    UQE's own datasets: agg/*, retr/*, groupby/* on imdb, abcd, airdialog
                    and clevr, the CLEVR reasoning probes (probe/clevr/*, probe2/*,
                    probe3/*), and their embeddings
  mosaic            every other tag logged before November 2026, except control/*
  control           control/*, the reasoning-on oracle control run in November 2026
  later_reruns      every other row logged from November 2026 on (a re-run of
                    run_retrieval_ppi.py that saved its query vectors)
  ledger_total      all rows

For each part the summary gives the total cost, paid calls (cached = 0), logged rows (cache
hits included), the date range of the paid calls, the tag prefixes, and a breakdown by model.

Usage:
    python -m experiments.make_cost_summary
"""

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from mosaic import config

OUT = config.RESULTS_DIR / "cost_summary.json"
TZ = ZoneInfo("America/Chicago")
REPRO_DATASETS = {"imdb", "abcd", "airdialog", "clevr"}
REPRO_EMBED = {f"embed/{d}" for d in REPRO_DATASETS}


LATER_START = datetime(2026, 11, 1, tzinfo=ZoneInfo("America/Chicago")).timestamp()


def partition(tag, ts):
    parts = tag.split("/")
    if parts[0] == "control":
        return "control"
    if ts >= LATER_START:
        return "later_reruns"
    if parts[0] in ("agg", "retr", "groupby") and len(parts) > 1 and parts[1] in REPRO_DATASETS:
        return "uqe_reproduction"
    if tag in REPRO_EMBED:
        return "uqe_reproduction"
    if parts[0] in ("probe2", "probe3") or (
        parts[0] == "probe" and len(parts) > 1 and parts[1] in REPRO_DATASETS
    ):
        return "uqe_reproduction"
    return "mosaic"


def stamp(ts):
    if ts is None:
        return None
    return {
        "local": datetime.fromtimestamp(ts, TZ).isoformat(timespec="seconds"),
        "utc": datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds"),
    }


def empty():
    return {
        "cost_usd": 0.0,
        "paid_calls": 0,
        "logged_rows": 0,
        "cache_replays": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "paid_ts_min": None,
        "paid_ts_max": None,
        "logged_ts_min": None,
        "logged_ts_max": None,
    }


def add(acc, ts, inp, out, cost, cached):
    acc["cost_usd"] += cost
    acc["logged_rows"] += 1
    acc["input_tokens"] += inp
    acc["output_tokens"] += out
    acc["logged_ts_min"] = ts if acc["logged_ts_min"] is None else min(acc["logged_ts_min"], ts)
    acc["logged_ts_max"] = ts if acc["logged_ts_max"] is None else max(acc["logged_ts_max"], ts)
    if cached:
        acc["cache_replays"] += 1
    else:
        acc["paid_calls"] += 1
        acc["paid_ts_min"] = ts if acc["paid_ts_min"] is None else min(acc["paid_ts_min"], ts)
        acc["paid_ts_max"] = ts if acc["paid_ts_max"] is None else max(acc["paid_ts_max"], ts)


def finish(acc):
    out = dict(acc)
    out["cost_usd"] = round(acc["cost_usd"], 6)
    for k in ("paid_ts_min", "paid_ts_max", "logged_ts_min", "logged_ts_max"):
        out[k] = stamp(acc[k])
    return out


def main():
    con = sqlite3.connect(f"file:{config.LEDGER_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT ts, model, tag, input_tokens, output_tokens, cost_usd, cached FROM calls"
    ).fetchall()
    con.close()
    tot = defaultdict(empty)
    per_model = defaultdict(lambda: defaultdict(empty))
    prefixes = defaultdict(lambda: defaultdict(empty))
    for ts, model, tag, inp, out, cost, cached in rows:
        p = partition(tag, ts)
        for key in (p, "ledger_total"):
            add(tot[key], ts, inp, out, cost, cached)
            add(per_model[key][model], ts, inp, out, cost, cached)
        add(prefixes[p][tag.split("/")[0]], ts, inp, out, cost, cached)
    order = ["ledger_total", "uqe_reproduction", "mosaic", "control", "later_reruns"]
    res = {
        "source": "results/ledger.sqlite (read-only)",
        "generated_by": "experiments/make_cost_summary.py",
        "partition_rule": {
            "uqe_reproduction": "agg|retr|groupby/{imdb,abcd,airdialog,clevr}/*, "
            "probe/clevr/*, probe2/*, probe3/*, "
            "embed/{imdb,abcd,airdialog,clevr}",
            "mosaic": "all other tags except control/*, logged before 2026-11-01",
            "control": "control/*",
            "later_reruns": "all other rows logged on or after 2026-11-01",
            "ledger_total": "all rows",
        },
        "mosaic_plus_reproduction_cost_usd": round(
            tot["uqe_reproduction"]["cost_usd"] + tot["mosaic"]["cost_usd"], 6
        ),
        "partitions": {},
    }
    for k in order:
        res["partitions"][k] = {
            **finish(tot[k]),
            "by_model": {
                m: finish(v)
                for m, v in sorted(per_model[k].items(), key=lambda kv: -kv[1]["cost_usd"])
            },
            **(
                {"by_tag_prefix": {t: finish(v) for t, v in sorted(prefixes[k].items())}}
                if k != "ledger_total"
                else {}
            ),
        }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT}")
    for k in order:
        t = res["partitions"][k]
        rng = (
            (t["paid_ts_min"]["local"][:16], t["paid_ts_max"]["local"][:16])
            if t["paid_ts_min"]
            else None
        )
        print(
            f"{k:18s} ${t['cost_usd']:9.4f}  paid={t['paid_calls']:7d}  "
            f"rows={t['logged_rows']:7d}  paid range={rng}"
        )
        for m, v in t["by_model"].items():
            print(
                f"   {m:24s} ${v['cost_usd']:9.4f}  paid={v['paid_calls']:7d}  "
                f"rows={v['logged_rows']:7d}"
            )


if __name__ == "__main__":
    main()
