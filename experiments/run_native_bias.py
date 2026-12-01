"""Oracle-label gap at each dataset's native prevalence, from cached verdicts.

The UDF runs in results/aggregation.jsonl draw a uniform sample of B rows (seed = trial)
from the full table and ask the per-row oracle about each row (cost-log tags
ext/agg/<cond>/udf). Those prompts are deterministic and the response cache is keyed by
(model, sha256(payload)), so each verdict can be read back from the cache and paired with
its gold label. This measures the gap at native prevalence directly, where run_bias_ci.py
transports the TPR and FPR of a balanced pool.

No API call can be made:

- no client is constructed; a stand-in derives the cache key as OpenAIClient.chat does
  and opens results/llm_cache.sqlite read-only;
- a single cache miss aborts the run;
- every replayed trial must reproduce the UDF estimate logged in results/aggregation.jsonl
  to 1e-6, which shows that the sampled rows and the prompts are the same.

The video conditions (msrvtt/*, k400/*) put ffmpeg-extracted frames into the prompt, and
without ffmpeg their verdicts cannot be paired with rows. Their oracle positive count per
trial is still exact (estimate * B / N, which must be an integer) and the gold count is
recomputed from the seeded sample, so the point estimate of the gap is exact; its interval
is the unpaired normal interval, marked with a dagger in the table.

As in run_bias_ci.py and run_debias.py, declined or unparseable verdicts count as
negative, the gap is the oracle's positive rate minus the gold rate on the same draws, and
the paired interval is a percentile bootstrap over draws (NBOOT replicates).

Reads results/aggregation.jsonl, the response cache, the datasets and, when it exists,
results/bias_ci.jsonl (the transported gap of the same cells). Writes
results/native_bias.jsonl, one record per condition and a summary record, and
outputs/tables/native_bias.tex, the table of the measured gap per condition next to the
transported one.

Usage:
    python -m experiments.run_native_bias
"""

import asyncio
import json
import sqlite3
import zlib

import numpy as np

from experiments.run_media import MediaBench, model_for
from experiments.run_text import MosaicBench
from mosaic import config
from mosaic.conditions import TEXT_CONDITIONS
from mosaic.conditions_media import MEDIA_CONDITIONS
from mosaic.llm.cache import request_key

AGG = config.RESULTS_DIR / "aggregation.jsonl"
BIAS_CI = config.RESULTS_DIR / "bias_ci.jsonl"
OUT = config.RESULTS_DIR / "native_bias.jsonl"
TBL = config.TABLES_DIR / "native_bias.tex"
BUDGET = config.B_AGG  # only the UDF trials at the default aggregation budget, B = 128
NBOOT = 5000
Z95 = 1.959964


class CacheMiss(RuntimeError):
    """Raised when a request is not in the response cache."""

    pass


class FakeClient:
    """Read-only stand-in for OpenAIClient that answers from the response cache.

    It derives the same cache key, makes no network call, and raises CacheMiss on a miss,
    which aborts the run.
    """

    def __init__(self):
        """Open the response cache read-only."""
        self.con = sqlite3.connect(f"file:{config.CACHE_DB}?mode=ro", uri=True)
        self.hits = 0

    async def chat(
        self,
        messages,
        tag,
        reasoning_effort="none",
        max_completion_tokens=2000,
        use_cache=True,
        model=None,
    ):
        """Return the cached reply to a request, with the signature of OpenAIClient.chat.

        Raises:
            CacheMiss: If the cache does not hold the request.
        """
        model = model or config.CHAT_MODEL  # mirrors OpenAIClient.chat's payload
        payload = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        key = request_key(model, payload)
        row = self.con.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        if row is None:
            raise CacheMiss(f"cache miss for tag={tag} model={model}: refusing to call the API")
        self.hits += 1
        return row[0]


def uniform_sample(n, trial):
    """Return exactly the rows that udf_aggregate_count (mosaic/baselines/udf.py) draws."""
    rng = np.random.default_rng(trial)
    return rng.choice(n, size=min(BUDGET, n), replace=False)


def logged_udf_estimates():
    """Return the logged UDF estimate at B = BUDGET for each (condition, trial).

    Of the records that a re-run duplicated, the last one is kept: the current data files
    reproduce it, which the replay checks for every trial.
    """
    est = {}
    for line in AGG.read_text().splitlines():
        r = json.loads(line)
        if r["method"] == "udf" and r["budget"] == BUDGET:
            est[(r["condition"], r["trial"])] = r["estimate"]
    return est


def transported_predictions():
    """Return the results/bias_ci.jsonl record of each (condition, oracle) cell.

    A record holds the gap on the pool and the gap transported to the native prevalence pi.
    The result is empty when the file does not exist.
    """
    if not BIAS_CI.exists():
        return {}
    out = {}
    for line in BIAS_CI.read_text().splitlines():
        r = json.loads(line)
        # On cremad/angry, gpt-audio-mini declines 274 of the 300 pool clips. The cell is
        # degenerate (its transported gap is just -pi) and is dropped by name, exactly as
        # in make_bias_ci_tables.py.
        if r["condition"] == "cremad/angry":
            continue
        out[(r["condition"], r["model"])] = r
    return out


def paired_bootstrap_ci(d, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(NBOOT, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def replay_condition(key, c, modality, bench, oracle, est, client):
    """Read the verdict of every sampled row of a condition back from the cache.

    Returns:
        The gold mask of the full table; the gold labels, the verdicts and the row ids of
        all draws, concatenated over trials; and one summary dict per trial.

    Raises:
        SystemExit: If a replayed UDF estimate differs from the logged one.
    """
    gold_full = bench.gt_mask_text(key) if modality == "text" else bench.gt_mask_media(key)
    golds, verdicts, per_trial, rows = [], [], [], []
    trials = sorted(t for (k, t) in est if k == key)
    for trial in trials:
        sample = uniform_sample(bench.n, trial)
        f = asyncio.run(oracle(sample.tolist()))
        valid = np.array([x is not None for x in f])
        replay_est = float(np.mean([x for x in f if x is not None]) * bench.n)
        if abs(replay_est - est[(key, trial)]) > 1e-6:
            raise SystemExit(
                f"{key} trial {trial}: replayed UDF estimate {replay_est:.3f} != "
                f"logged {est[(key, trial)]:.3f}; prompts/sample drifted, aborting"
            )
        g = gold_full[sample].astype(int)
        v = np.array([0 if x is None else int(x) for x in f])  # decline scored negative
        golds.append(g)
        verdicts.append(v)
        rows.append(sample)
        per_trial.append(
            {
                "trial": trial,
                "n": int(len(sample)),
                "n_pos_gold": int(g.sum()),
                "n_pos_oracle": int(v.sum()),
                "n_declined": int((~valid).sum()),
                "logged_estimate": est[(key, trial)],
            }
        )
    return (
        gold_full,
        np.concatenate(golds),
        np.concatenate(verdicts),
        np.concatenate(rows),
        per_trial,
    )


def counts_only_condition(key, bench, est):
    """Recover the per-trial counts of a video condition, whose verdicts cannot be paired.

    The number of oracle positives in a trial is estimate * B / N, which is exact when it
    is an integer.

    Returns:
        The gold mask of the full table, the row ids of all draws, and one summary dict per
        trial.

    Raises:
        SystemExit: If a count is not an integer, which means that some verdicts were
            declined.
    """
    gold_full = bench.gt_mask_media(key)
    per_trial, rows = [], []
    for trial in sorted(t for (k, t) in est if k == key):
        sample = uniform_sample(bench.n, trial)
        pos = est[(key, trial)] * len(sample) / bench.n
        if abs(pos - round(pos)) > 1e-6:
            raise SystemExit(
                f"{key} trial {trial}: estimate*B/N={pos:.4f} not integral -> "
                "declined verdicts present, counts not exact; aborting"
            )
        rows.append(sample)
        per_trial.append(
            {
                "trial": trial,
                "n": int(len(sample)),
                "n_pos_gold": int(gold_full[sample].sum()),
                "n_pos_oracle": int(round(pos)),
                "n_declined": 0,
                "logged_estimate": est[(key, trial)],
            }
        )
    return gold_full, np.concatenate(rows), per_trial


def main():
    est = logged_udf_estimates()
    pred = transported_predictions()
    client = FakeClient()
    benches = {}
    recs = []

    conds = [(k, c, "text") for k, c in TEXT_CONDITIONS.items() if "agg" in c["task"]]
    for mod in ("image", "video", "audio"):
        conds += [
            (k, c, mod)
            for k, c in MEDIA_CONDITIONS.items()
            if "agg" in c["task"] and c["modality"] == mod
        ]

    for key, c, modality in conds:
        ds = c["dataset"]
        if ds not in benches:
            benches[ds] = MosaicBench(ds) if modality == "text" else MediaBench(ds)
        bench = benches[ds]
        oracle_model = config.NANO_MODEL if modality == "text" else model_for(modality)[0]
        tag = f"ext/agg/{key}/udf"
        if modality == "video":
            gold_full, rows, per_trial = counts_only_condition(key, bench, est)
            n = sum(t["n"] for t in per_trial)
            g_rate = sum(t["n_pos_gold"] for t in per_trial) / n
            o_rate = sum(t["n_pos_oracle"] for t in per_trial) / n
            bias = o_rate - g_rate
            se = np.sqrt(o_rate * (1 - o_rate) / n + g_rate * (1 - g_rate) / n)
            lo, hi = bias - Z95 * se, bias + Z95 * se
            ci_method = "unpaired-normal"
            n_declined = 0
            tpr_s = fpr_s = None
        else:
            oracle = (
                bench.make_oracle_text(key, client, tag)
                if modality == "text"
                else bench.make_oracle_media(key, client, tag)
            )
            try:
                gold_full, g, v, rows, per_trial = replay_condition(
                    key, c, modality, bench, oracle, est, client
                )
            except CacheMiss as e:
                raise SystemExit(f"ABORT: {e}")
            n = len(g)
            g_rate, o_rate = float(g.mean()), float(v.mean())
            bias = o_rate - g_rate
            lo, hi = paired_bootstrap_ci((v - g).astype(float), zlib.crc32(key.encode()))
            ci_method = "paired-bootstrap"
            n_declined = sum(t["n_declined"] for t in per_trial)
            # Oracle TPR and FPR on the uniform draws, to compare with those of the pool.
            tpr_s = float(v[g == 1].mean()) if (g == 1).any() else None
            fpr_s = float(v[g == 0].mean()) if (g == 0).any() else None
        p = pred.get((key, oracle_model))
        rec = {
            "condition": key,
            "oracle": oracle_model,
            "modality": modality,
            "N": int(bench.n),
            "native_prev": float(gold_full.mean()),
            "budget": BUDGET,
            "trials": len(per_trial),
            "n_draws": int(n),
            "n_unique_rows": int(len(np.unique(rows))),
            "gold_rate": float(g_rate),
            "oracle_rate": float(o_rate),
            "n_declined": int(n_declined),
            "bias": float(bias),
            "bias_lo": lo,
            "bias_hi": hi,
            "ci_method": ci_method,
            "tpr_sample": tpr_s,
            "fpr_sample": fpr_s,
            "pool_tpr": None if p is None else p["tpr"],
            "pool_fpr": None if p is None else p["fpr"],
            "pool_bias": None if p is None else p["pool_bias"],
            "transported_bias": None if p is None else p["native_bias"],
            "transported_lo": None if p is None else p["native_bias_lo"],
            "transported_hi": None if p is None else p["native_bias_hi"],
            "per_trial": per_trial,
        }
        recs.append(rec)
        flag = "*" if (lo > 0 or hi < 0) else " "
        print(
            f"{key:24s} {oracle_model:14s} N={bench.n:<8d} pi={rec['native_prev']:.3f} "
            f"n={n:<5d} gold={g_rate:.3f} oracle={o_rate:.3f} bias={bias:+.3f} "
            f"[{lo:+.3f},{hi:+.3f}]{flag} {ci_method}"
            + (f" pred={p['native_bias']:+.3f}" if p else "")
            + (f" decl={n_declined}" if n_declined else ""),
            flush=True,
        )

    # Pooled summary over the nano cells with a paired interval (text and image).
    core = [
        r for r in recs if r["oracle"] == config.NANO_MODEL and r["ci_method"] == "paired-bootstrap"
    ]
    withpred = [r for r in recs if r["transported_bias"] is not None]
    summary = {
        "condition": "__summary__",
        "n_conditions": len(recs),
        "n_paired_nano": len(core),
        "nano_mean_bias": float(np.mean([r["bias"] for r in core])),
        "nano_mean_abs_bias": float(np.mean([abs(r["bias"]) for r in core])),
        "nano_ci_excludes_zero": int(sum(r["bias_lo"] > 0 or r["bias_hi"] < 0 for r in core)),
        "nano_n_over": int(sum(r["bias"] > 0 for r in core)),
        "nano_n_under": int(sum(r["bias"] < 0 for r in core)),
        "nano_pooled_draws": int(sum(r["n_draws"] for r in core)),
        "nano_pooled_bias": float(
            sum(r["bias"] * r["n_draws"] for r in core) / sum(r["n_draws"] for r in core)
        ),
        "n_with_prediction": len(withpred),
        "pred_mean_abs_gap": float(
            np.mean([abs(r["bias"] - r["transported_bias"]) for r in withpred])
        ),
        "pred_inside_measured_ci": int(
            sum(r["bias_lo"] <= r["transported_bias"] <= r["bias_hi"] for r in withpred)
        ),
        "pred_sign_agree": int(
            sum(np.sign(r["bias"]) == np.sign(r["transported_bias"]) for r in withpred)
        ),
        "cache_hits": client.hits,
    }
    with open(OUT, "w") as f:
        for r in recs + [summary]:
            f.write(json.dumps(r) + "\n")
    write_table(recs, summary)
    print(
        f"wrote {OUT.name} ({len(recs)} conditions, {client.hits} cache hits, 0 API calls) "
        f"and native_bias.tex"
    )
    print(
        "summary:",
        {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in summary.items()
            if k != "condition"
        },
    )


def fmt_n(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


ORACLE_SHORT = {config.NANO_MODEL: "nano", "gpt-audio-mini": "audio-mini"}


def write_table(recs, s):
    core = [
        r for r in recs if r["oracle"] == config.NANO_MODEL and r["ci_method"] == "paired-bootstrap"
    ]
    withpred = [r for r in recs if r["transported_bias"] is not None]
    caption = (
        r"\caption{\textbf{Native-prevalence bias, measured directly rather than transported.} "
        r"The UDF baseline's uniform samples ($B{=}128$ rows per trial, seed $=$ trial, from the "
        r"full hidden-label table) are evaluated from the response cache at \$0, pairing each "
        r"cached verdict with its gold label. \emph{bias} = oracle positive rate minus gold rate "
        rf"on the same $n$ draws (declines scored negative), with a 95\% paired-bootstrap CI "
        rf"({NBOOT} replicates); \emph{{pred.}} is the balanced-pool TPR/FPR transport of "
        r"Table~\ref{tab:bias_ci} for the same (condition, oracle) cell where one exists. "
        rf"Over the {len(core)} per-row \texttt{{nano}} cells (text and image) the CI excludes "
        rf"$0$ on {s['nano_ci_excludes_zero']}, mean $|\text{{bias}}|$ is "
        rf"{s['nano_mean_abs_bias'] * 100:.1f}\%, and {s['nano_n_over']} over-count vs.\ "
        rf"{s['nano_n_under']} under-count; on the {len(withpred)} cells with a transported "
        rf"prediction the measured value agrees in sign on {s['pred_sign_agree']} and lies "
        rf"within {s['pred_mean_abs_gap'] * 100:.1f} points of it on average. "
        r"$\dagger$video: the frame-embedding prompts cannot be regenerated offline, so only the "
        r"per-trial counts are recovered (exact point estimate; unpaired normal CI, "
        r"conservative). nano and audio-mini denote \texttt{gpt-5.4-nano} and "
        r"\texttt{gpt-audio-mini}. $N$, $\pi$, "
        r"$n$, and oracle denote the full hidden-label population, its native prevalence, the "
        r"number of evaluated draws, and the oracle positive rate on them; decl.\ counts "
        r"content-filter declines, which the canonical convention scores as negative.}"
    )
    L = [
        "% Generated by experiments/run_native_bias.py; do not edit by hand.",
        r"\begin{table*}[t]\centering\small\renewcommand\arraystretch{0.92}",
        caption,
        r"\label{tab:native_bias}",
        r"\begin{tabular}{llrrrr r@{\,}l rr}",
        r"\toprule",
        r"\textbf{Cond.} & \textbf{Oracle} & $\boldsymbol N$ & $\boldsymbol\pi$ & "
        r"$\boldsymbol n$ & \textbf{oracle} & \multicolumn{2}{c}{\textbf{native bias}} & "
        r"\textbf{pred.} & \textbf{decl.} \\",
        r"\midrule",
    ]
    last_mod = None
    for r in recs:
        if last_mod is not None and r["modality"] != last_mod:
            L.append(r"\midrule")
        last_mod = r["modality"]
        cn = r["condition"].replace("_", r"\_")
        if r["ci_method"] != "paired-bootstrap":
            cn += r"$^\dagger$"
        ci = rf"{{\scriptsize [{r['bias_lo'] * 100:+.1f}, {r['bias_hi'] * 100:+.1f}]}}"
        pr = "--" if r["transported_bias"] is None else f"{r['transported_bias'] * 100:+.1f}\\%"
        L.append(
            f"{cn} & {ORACLE_SHORT[r['oracle']]} & {fmt_n(r['N'])} & "
            f"{r['native_prev'] * 100:.1f}\\% & {r['n_draws']} & {r['oracle_rate'] * 100:.1f}\\% & "
            f"{r['bias'] * 100:+.1f}\\% & {ci} & {pr} & {r['n_declined']} \\\\"
        )
    L += [
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{mean over {len(core)} paired \texttt{{nano}} cells "
        rf"(CI excludes 0: {s['nano_ci_excludes_zero']}/{len(core)})}} & "
        rf"{s['nano_mean_bias'] * 100:+.1f}\% & {{\scriptsize $|\text{{bias}}|$ "
        rf"{s['nano_mean_abs_bias'] * 100:.1f}\%}} & & \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    TBL.write_text("\n".join(L))


if __name__ == "__main__":
    main()
