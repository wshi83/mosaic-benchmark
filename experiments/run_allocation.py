"""Neyman allocation of the gold anchor across oracle strata, measured on cached predictions.

Neyman allocation assigns the anchor by n_k proportional to N_k S_{D,k} (S_{D,k} the
standard deviation of the rectifier in stratum k). It minimizes the variance of the
stratified rectifier estimator, and the variance ratio of a uniform allocation to it is
1 + CV^2 of the per-stratum allocation weights. The script measures both statements and
writes results/allocation.jsonl. Both parts use the library estimators
(groupby_joint_band, strat_ppi).

Part A, group-by strata. On results/groupby_band/*.jsonl the oracle's group assignment is
  the stratum and the anchor has 150 rows in total, allocated three ways:
    uniform       n_k = n/G
    proportional  n_k proportional to N_k
    neyman        n_k proportional to N_k S_{D,k}, with S_{D,k} the standard deviation of
                  d = 1[assign = k] - 1[gold = k] over the rows of oracle stratum k
  Each anchor is drawn stratum by stratum without replacement and passed to
  groupby_joint_band. Over the replicates (1000 by default) the script records the variance
  of the stratified count estimate under each allocation, the band's largest interval width
  and its width on the worst group, and compares the variance ratio of uniform to Neyman
  allocation with 1 + CV^2 for two definitions of CV:
    over {w_k S_{D,k}}      equals the analytic Var(uniform)/Var(Neyman)
    over {w_k N_k S_{D,k}}  carries an extra factor N_k and over-predicts

Part B, two strata by oracle verdict. For each of the 61 cells of results/oracle_sweep and
  for the native-prevalence pools of results/largepool, the pool is stratified by the
  oracle verdict f in {0, 1}, the three rules allocate the anchor, and strat_ppi gives the
  interval; the width reduction is tabulated against prevalence, Youden's J, and the size
  of the oracle's signed gap (from results/debias.jsonl).

Usage:
    python -m experiments.run_allocation [--reps 1000] [--anchor 150]
"""

import argparse
import glob
import json
import zlib
from pathlib import Path

import numpy as np

from mosaic import config
from mosaic.ppi import groupby_joint_band, strat_ppi

GBBAND = config.RESULTS_DIR / "groupby_band"
SWEEP = config.RESULTS_DIR / "oracle_sweep"
LARGEPOOL = config.RESULTS_DIR / "largepool"
DEBIAS = config.RESULTS_DIR / "debias.jsonl"
OUT = config.RESULTS_DIR / "allocation.jsonl"


# Allocation helpers.


def allocate(weights, n_total):
    """Return the largest-remainder integer allocation n_k proportional to weights.

    The allocation sums to n_total, with a floor of one row per nonempty stratum (a stratum
    of positive weight), so that every such stratum gets a rectifier.
    """
    w = np.asarray(weights, float)
    w = np.where(w > 0, w, 0.0)
    G = len(w)
    if w.sum() <= 0:
        base = np.zeros(G, int)
        base[:] = n_total // G
        base[: n_total - base.sum()] += 1
        return base
    nz = w > 0
    n_floor = int(nz.sum())  # one per nonempty stratum
    rem = max(n_total - n_floor, 0)
    target = w / w.sum() * rem
    base = np.floor(target).astype(int)
    frac = target - base
    short = rem - int(base.sum())
    if short > 0:
        order = np.argsort(-frac)
        base[order[:short]] += 1
    alloc = np.zeros(G, int)
    alloc[nz] = 1
    alloc += base
    return alloc


def draw_stratified_anchor(rng, strata, alloc):
    """Draw alloc[k] rows without replacement from each stratum k, capped at the stratum size.

    Returns:
        The indices of the drawn rows in the whole pool.
    """
    idx = []
    for k, m in enumerate(alloc):
        members = np.where(strata == k)[0]
        take = min(int(m), len(members))
        if take > 0:
            idx.append(rng.choice(members, take, replace=False))
    return np.concatenate(idx) if idx else np.array([], int)


def cv_squared(vals):
    """Return CV^2 over the strictly positive entries (empty strata are dropped)."""
    v = np.asarray(vals, float)
    v = v[v > 0]
    if len(v) == 0 or v.mean() == 0:
        return 0.0
    return float((v.std() / v.mean()) ** 2)


def cv_squared_over(vals, mask):
    """Return CV^2 over the masked (nonempty) strata, including zero-variance strata.

    This is the exact calibration factor: for uniform allocation spread over the G_ne
    nonempty strata, Var(uniform)/Var(Neyman) = 1 + CV^2 of {w_k S_{D,k}} taken over all
    nonempty strata (zeros included). Dropping the dead strata (S_{D,k} = 0, where the oracle
    is perfect) under-predicts, because uniform allocation still spends budget on them while
    Neyman allocation does not.
    """
    v = np.asarray(vals, float)[np.asarray(mask, bool)]
    if len(v) == 0 or v.mean() == 0:
        return 0.0
    return float((v.std() / v.mean()) ** 2)


# Part A: group-by strata.


def arm_a(reps, anchor):
    results = []
    for path in sorted(glob.glob(str(GBBAND / "*.jsonl"))):
        cond = Path(path).stem
        rows = [json.loads(l) for l in open(path)]
        gold_all = np.array([r["gold"] for r in rows])
        models = sorted({m for r in rows for m in r["assign"]})
        G = int(gold_all.max()) + 1
        for model in models:
            assign = np.array([r["assign"].get(model) for r in rows], dtype=object)
            valid = np.array([x is not None for x in assign])
            if valid.sum() < 0.8 * len(assign):
                continue
            gold = gold_all[valid]
            a = assign[valid].astype(int)
            N = len(gold)
            true_counts = np.bincount(gold, minlength=G)
            # The worst group is the one with the largest absolute naive bias (oracle count
            # minus gold count), the group the band struggles with most. Its band width is
            # tracked.
            naive_counts = np.bincount(a, minlength=G)
            worst_g = int(np.argmax(np.abs(naive_counts - true_counts)))

            # Oracle-stratum sizes and the per-stratum standard deviation S_{D,k} of the
            # rectifier.
            Nk = np.bincount(a, minlength=G)
            wk = Nk / N
            Sdk = np.zeros(G)
            for k in range(G):
                mk = a == k
                if mk.sum() > 1:
                    d = 1.0 - (gold[mk] == k).astype(float)  # 1[assign=k]-1[gold=k] on stratum k
                    Sdk[k] = d.std()
            # Predicted variance-ratio factors under the two definitions of CV. cv2_wS is taken
            # over all nonempty strata, including the dead ones (S = 0), and gives the exact
            # 1 + CV^2 calibration.
            cv2_wS = cv_squared_over(wk * Sdk, Nk > 0)  # exact: matches the analytic ratio
            cv2_wNS = cv_squared(wk * Nk * Sdk)  # with the extra factor N_k (over-predicts)

            alloc_unif = allocate(np.ones(G) * (Nk > 0), anchor)
            alloc_prop = allocate(Nk.astype(float), anchor)
            alloc_ney = allocate((Nk * Sdk).astype(float), anchor)

            # Analytic variance ratio of the stratified estimator: a closed form, as a second
            # derivation of the ratio. The estimator is the stratified diagonal count
            #   chat = sum_k N_k * mean_{stratum-k anchor}(1[gold=k]),
            # whose per-stratum standard deviation is exactly S_{D,k}. Its variance under an
            # allocation {n_k} is V = sum_k w_k^2 S_{D,k}^2 / n_k * N^2, which Neyman
            # allocation (n_k proportional to N_k S_{D,k}) minimizes.
            def Vanalytic(alloc):
                al = np.where(alloc > 0, alloc, 1e9).astype(float)
                return float(np.sum((wk**2) * (Sdk**2) / al))

            ratio_analytic = Vanalytic(alloc_unif) / max(Vanalytic(alloc_ney), 1e-30)

            # Monte Carlo: the realized variance of the stratified diagonal count estimator
            # (the variance that Neyman allocation minimizes) and the largest width of the
            # joint band, per allocation.
            est = {"uniform": [], "proportional": [], "neyman": []}
            mw = {"uniform": [], "proportional": [], "neyman": []}
            wwg = {"uniform": [], "proportional": [], "neyman": []}
            allocs = {"uniform": alloc_unif, "proportional": alloc_prop, "neyman": alloc_ney}
            for r in range(reps):
                for name, alloc in allocs.items():
                    rng = np.random.default_rng(1000 + r + zlib.crc32(name.encode()) % 997)
                    ai = draw_stratified_anchor(rng, a, alloc)
                    # Stratified diagonal count estimate from this anchor.
                    chat = 0.0
                    for k in range(G):
                        mk = a[ai] == k
                        if mk.sum() > 0:
                            chat += Nk[k] * float((gold[ai][mk] == k).mean())
                    est[name].append(chat)
                    # The joint band, which is what a practitioner would report.
                    band = groupby_joint_band(
                        a,
                        a[ai],
                        gold[ai],
                        G,
                        N,
                        method="maxstat",
                        mass_conserve=True,
                        seed=1000 + r,
                    )
                    mw[name].append(float(band["width"].max()))
                    wwg[name].append(float(band["width"][worst_g]))
            var_unif = float(np.var(est["uniform"], ddof=1))
            var_prop = float(np.var(est["proportional"], ddof=1))
            var_ney = float(np.var(est["neyman"], ddof=1))
            ratio_realized = var_unif / max(var_ney, 1e-12)
            ratio_prop_ney = var_prop / max(var_ney, 1e-12)

            rec = {
                "arm": "A",
                "condition": cond,
                "model": model,
                "G": G,
                "N": N,
                "anchor": anchor,
                "reps": reps,
                "worst_group": worst_g,
                "true_count_worst": int(true_counts[worst_g]),
                "cv2_wS": cv2_wS,
                "pred_ratio_wS": 1 + cv2_wS,
                "cv2_wNS": cv2_wNS,
                "pred_ratio_wNS": 1 + cv2_wNS,
                "ratio_analytic": ratio_analytic,
                "var_uniform": var_unif,
                "var_proportional": var_prop,
                "var_neyman": var_ney,
                "ratio_unif_ney_realized": ratio_realized,
                "ratio_prop_ney_realized": ratio_prop_ney,
                "maxwidth_uniform": float(np.mean(mw["uniform"])),
                "maxwidth_proportional": float(np.mean(mw["proportional"])),
                "maxwidth_neyman": float(np.mean(mw["neyman"])),
                "worstwidth_uniform": float(np.mean(wwg["uniform"])),
                "worstwidth_proportional": float(np.mean(wwg["proportional"])),
                "worstwidth_neyman": float(np.mean(wwg["neyman"])),
                "alloc_uniform": alloc_unif.tolist(),
                "alloc_proportional": alloc_prop.tolist(),
                "alloc_neyman": alloc_ney.tolist(),
            }
            results.append(rec)
            print(
                f"[A] {cond:18s}/{model:18s} G={G:2d} "
                f"realized unif/ney={ratio_realized:5.2f} "
                f"analytic={ratio_analytic:5.2f} 1+CV2(wS)={1 + cv2_wS:5.2f} "
                f"1+CV2(wNS)={1 + cv2_wNS:5.2f} "
                f"maxW {rec['maxwidth_uniform']:.1f}->{rec['maxwidth_neyman']:.1f}",
                flush=True,
            )
    return results


# Part B: two strata by oracle verdict (f in {0, 1}).


def youden_j(f, gold):
    """Return Youden's J (sensitivity + specificity - 1) of the binary oracle f against gold."""
    f = np.asarray(f, int)
    g = np.asarray(gold, int)
    pos = g == 1
    neg = g == 0
    sens = f[pos].mean() if pos.any() else 0.0
    spec = (1 - f[neg]).mean() if neg.any() else 0.0
    return float(sens + spec - 1.0)


def arm_b_cell(cond, model, gold, f, reps, anchor, signed_bias, source):
    """Evaluate one cell of Part B: two strata by oracle verdict, three allocations, strat_ppi.

    Returns:
        A record with the mean interval width per allocation and the cell's metadata.
    """
    N = len(gold)
    truth = int(gold.sum())
    prev = truth / N
    j = youden_j(f, gold)
    strata = f.astype(int)  # 2 strata: f=0, f=1
    G = 2
    Nk = np.bincount(strata, minlength=G)
    wk = Nk / N
    Sdk = np.zeros(G)
    for k in range(G):
        mk = strata == k
        if mk.sum() > 1:
            d = f[mk].astype(float) - gold[mk].astype(float)  # rectifier d = f - y
            Sdk[k] = d.std()
    cv2_wS = cv_squared_over(wk * Sdk, Nk > 0)
    alloc_unif = allocate(np.ones(G) * (Nk > 0), anchor)
    alloc_prop = allocate(Nk.astype(float), anchor)
    alloc_ney = allocate((Nk * Sdk).astype(float), anchor)
    allocs = {"uniform": alloc_unif, "proportional": alloc_prop, "neyman": alloc_ney}
    widths = {k: [] for k in allocs}
    hits = {k: 0 for k in allocs}
    for r in range(reps):
        for name, alloc in allocs.items():
            rng = np.random.default_rng(1000 + r + zlib.crc32(name.encode()) % 997)
            ai = draw_stratified_anchor(rng, strata, alloc)
            res = strat_ppi(
                f.astype(float), strata, f[ai].astype(float), gold[ai].astype(float), strata[ai], N
            )
            widths[name].append(res["hi"] - res["lo"])
            hits[name] += int(res["lo"] <= truth <= res["hi"])
    w_unif = float(np.mean(widths["uniform"]))
    w_prop = float(np.mean(widths["proportional"]))
    w_ney = float(np.mean(widths["neyman"]))
    return {
        "arm": "B",
        "source": source,
        "condition": cond,
        "model": model,
        "N": N,
        "truth": truth,
        "prevalence": prev,
        "youden_j": j,
        "signed_bias": signed_bias,
        "abs_bias": abs(signed_bias) if signed_bias is not None else None,
        "anchor": anchor,
        "reps": reps,
        "Nk": Nk.tolist(),
        "Sdk": [float(x) for x in Sdk],
        "cv2_wS": cv2_wS,
        "pred_ratio_wS": 1 + cv2_wS,
        "width_uniform": w_unif,
        "width_proportional": w_prop,
        "width_neyman": w_ney,
        "width_reduction_ney_vs_unif": (w_unif - w_ney) / max(w_unif, 1e-12),
        "varratio_unif_ney": (w_unif / max(w_ney, 1e-12)) ** 2,  # width ratio^2 ~ var ratio
        "cov_uniform": hits["uniform"] / reps,
        "cov_proportional": hits["proportional"] / reps,
        "cov_neyman": hits["neyman"] / reps,
        "alloc_uniform": alloc_unif.tolist(),
        "alloc_proportional": alloc_prop.tolist(),
        "alloc_neyman": alloc_ney.tolist(),
    }


def load_bias_map():
    """Return {(condition, model): signed_bias} from results/debias.jsonl."""
    m = {}
    for line in open(DEBIAS):
        r = json.loads(line)
        m[(r["condition"], r["model"])] = r["signed_bias"]
    return m


def arm_b(reps, anchor):
    results = []
    bias_map = load_bias_map()
    # The 61 cells of results/oracle_sweep.
    for path in sorted(glob.glob(str(SWEEP / "*.jsonl"))):
        cond = Path(path).stem
        rows = [json.loads(l) for l in open(path)]
        gold = np.array([r["gold"] for r in rows])
        models = sorted({m for r in rows for m in r["labels"]})
        N = len(gold)
        for model in models:
            f = np.array([r["labels"].get(model) for r in rows], dtype=object)
            valid = np.array([x is not None for x in f])
            if valid.sum() < 0.8 * N:
                continue
            ff = np.where(valid, f, 0).astype(int)
            sb = bias_map.get((cond, model))
            rec = arm_b_cell(cond, model, gold, ff, reps, anchor, sb, "sweep")
            results.append(rec)
            print(
                f"[B-sweep] {cond:22s}/{model:16s} prev={rec['prevalence']:.1%} "
                f"J={rec['youden_j']:.2f} CV2={rec['cv2_wS']:.3f} "
                f"W ney/unif={rec['width_neyman'] / rec['width_uniform']:.3f} "
                f"(red {rec['width_reduction_ney_vs_unif']:+.1%})",
                flush=True,
            )
    # The native-prevalence pools of results/largepool, with a single oracle each.
    for path in sorted(glob.glob(str(LARGEPOOL / "*.jsonl"))):
        cond = Path(path).stem
        if cond.endswith("_quick"):
            continue
        rows = [json.loads(l) for l in open(path)]
        gold = np.array([r["gold"] for r in rows])
        orc = np.array([r["oracle"] for r in rows], dtype=object)
        valid = np.array([o is not None for o in orc])
        if valid.sum() < 0.8 * len(gold):
            continue
        gold = gold[valid]
        ff = orc[valid].astype(int)
        rec = arm_b_cell(cond, "largepool-oracle", gold, ff, reps, anchor, None, "largepool")
        results.append(rec)
        print(
            f"[B-large] {cond:22s} prev={rec['prevalence']:.1%} "
            f"J={rec['youden_j']:.2f} CV2={rec['cv2_wS']:.3f} "
            f"W ney/unif={rec['width_neyman'] / rec['width_uniform']:.3f} "
            f"(red {rec['width_reduction_ney_vs_unif']:+.1%})",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--anchor", type=int, default=150)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    print("=== Part A: group-by strata ===", flush=True)
    res_a = arm_a(args.reps, args.anchor)
    print("\n=== Part B: two strata by oracle verdict ===", flush=True)
    res_b = arm_b(args.reps, args.anchor)
    with open(OUT, "w") as fo:
        for r in res_a + res_b:
            fo.write(json.dumps(r) + "\n")
    print(f"\ndone -> {OUT}  ({len(res_a)} part-A + {len(res_b)} part-B rows)", flush=True)


if __name__ == "__main__":
    main()
