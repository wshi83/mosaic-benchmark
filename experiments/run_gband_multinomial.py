"""Anchor-only simultaneous multinomial intervals as baselines for the group-by band.

Uses the cached group assignments in results/groupby_band/*.jsonl. Three baselines,
implemented here, estimate the vector of group proportions from the anchor's gold counts
and scale it to the pool size N; they ignore the oracle:

  (a) sison_glaz         Sison and Glaz (1995): equal-width intervals p_i +/- (c+gamma)/n,
        with c the smallest integer whose joint coverage reaches 1-alpha (truncated-Poisson
        approximation of Levin (1981) with an Edgeworth correction) and gamma the
        interpolation.
  (b) goodman            Goodman (1965) / Quesenberry-Hurst: Wilson-score intervals per
        group with the Bonferroni chi-square constant A = chi2_{1-alpha/G, 1}.
  (c) anchor_bonferroni  Wald binomial intervals per group at level 1-alpha/G.

They are compared with the PPI joint band (mosaic.ppi.groupby_joint_band,
method='maxstat', mass_conserve=True), which uses the oracle's census of the N rows and
the anchor rectifier.

Metric, as in run_gband_frontier.py and run_groupby_band.py: simultaneous coverage of the
true count vector with an exact Clopper-Pearson interval, and the mean per-group interval
width. Grid: four conditions (cremad G=6, clinc G=11, coco G=13, massive G=18), anchor
sizes {50, 100, 150, 200}, at least 400 replicates. For the text and image conditions the
PPI band is also run with gpt-5.4-nano as a weaker oracle, where its advantage over the
multinomial intervals shrinks.

Writes results/gband_multinomial.jsonl, one record per condition, anchor size and method (for
the PPI band, also per oracle).

Usage:
    python -m experiments.run_gband_multinomial [--reps 500] [--anchors 50 100 150 200]
"""

import argparse
import json

import numpy as np
from scipy.stats import beta, chi2, norm, poisson

from mosaic import config
from mosaic.ppi import groupby_joint_band

GB = config.RESULTS_DIR / "groupby_band"
OUT = config.RESULTS_DIR / "gband_multinomial.jsonl"
TBL = config.TABLES_DIR

# The strong representative oracle of each condition, the same picks as in
# outputs/tables/joint_band.tex and outputs/tables/gbcalib.tex.
PICK = {
    "cremad_emotion": "gpt-audio-mini",
    "clinc_domain": "gpt-5.5",
    "coco_super": "gpt-5.5",
    "massive_scenario": "gpt-5.5",
}
# A weaker oracle, where available, to show where the width advantage ends.
WEAK = {
    "clinc_domain": "gpt-5.4-nano",
    "coco_super": "gpt-5.4-nano",
    "massive_scenario": "gpt-5.4-nano",
}
MOD = {
    "cremad_emotion": "audio",
    "clinc_domain": "text",
    "coco_super": "image",
    "massive_scenario": "text",
}
LABEL = {
    "cremad_emotion": "cremad/emo",
    "clinc_domain": "clinc/dom",
    "coco_super": "coco/super",
    "massive_scenario": "massive/scen",
}
ORDER = ["cremad_emotion", "clinc_domain", "coco_super", "massive_scenario"]
ALPHA = 0.05


# Data loading.


def load(cond, model):
    """Load the gold groups and the group assignments of `model` for a condition.

    Rows whose oracle assignment is null are dropped (cremad has 17/300 null for
    gpt-audio-mini).

    Returns:
        (gold, assign, N, G).
    """
    rows = [json.loads(l) for l in (GB / f"{cond}.jsonl").read_text().splitlines()]
    gold = np.array([r["gold"] for r in rows])
    assign = np.array([r["assign"].get(model) for r in rows], dtype=object)
    valid = np.array([x is not None for x in assign])
    gold, assign = gold[valid], assign[valid].astype(int)
    G = int(gold.max() + 1)
    return gold, assign, len(gold), G


def clopper_pearson(k, n, level=0.95):
    """Return the exact (Clopper-Pearson) two-sided interval for a binomial proportion."""
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


# (a) Sison-Glaz simultaneous multinomial intervals (anchor only).


def _cdf(q, lam):
    return float(poisson.cdf(q, lam)) if q >= 0 else 0.0


def _sg_moments(c, lam):
    """Return the moments of a Poisson(lam) restricted to [lam-c, lam+c].

    The result holds the first four central moments and, last, the truncation probability.
    The factorial moments are E[T_(r)] = lam^r [F(a-r)-F(b-r-1)]/den (Levin).
    """
    a = lam + c
    b = max(lam - c, 0)
    den = _cdf(a, lam) - _cdf(b - 1, lam)
    mu = np.zeros(4)
    if den > 0:
        for r in range(1, 5):
            mu[r - 1] = (lam**r) * (_cdf(a - r, lam) - _cdf(b - r - 1, lam)) / den
    m1, m2, m3, m4 = mu
    mom = np.zeros(5)
    mom[0] = m1
    mom[1] = m2 + m1 - m1**2
    mom[2] = m3 + m2 * (3 - 3 * m1) + (m1 - 3 * m1**2 + 2 * m1**3)
    mom[3] = (
        m4
        + m3 * (6 - 4 * m1)
        + m2 * (7 - 12 * m1 + 6 * m1**2)
        + (m1 - 4 * m1**2 + 6 * m1**3 - 3 * m1**4)
    )
    mom[4] = den
    return mom


def _sg_truncpoi(c, x, n):
    """Approximate P(all |X_i - x_i| <= c) under multinomial(n, x/n).

    Uses the Levin / Sison-Glaz Edgeworth approximation of the conditioned sum of truncated
    Poissons.
    """
    m = np.array([_sg_moments(c, int(xi)) for xi in x])
    m[:, 3] = m[:, 3] - 3 * m[:, 1] ** 2  # 4th central -> 4th cumulant
    s = m.sum(0)
    s1, s2, s3, s4 = s[0], s[1], s[2], s[3]
    if s2 <= 0:
        return 0.0
    probn = 1.0 / (poisson.cdf(n, n) - poisson.cdf(n - 1, n))  # 1/dpois(n; mean=n)
    z = (n - s1) / np.sqrt(s2)
    g1 = s3 / s2**1.5
    g2 = s4 / s2**2
    poly = (
        1
        + g1 * (z**3 - 3 * z) / 6
        + g2 * (z**4 - 6 * z**2 + 3) / 24
        + g1**2 * (z**6 - 15 * z**4 + 45 * z**2 - 15) / 72
    )
    f = poly * np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)  # local density at n
    return float(probn * np.prod(m[:, 4]) * f / np.sqrt(s2))


def sison_glaz(x, n, level=0.95):
    """Compute the equal-width simultaneous Sison-Glaz intervals for multinomial proportions.

    Returns:
        (lo, hi) proportion vectors.
    """
    a = 1.0 - level
    c, pold, pnew, found = 0, 0.0, 0.0, False
    for cc in range(1, n + 1):
        pnew = _sg_truncpoi(cc, x, n)
        if pnew > 1 - a and pold < 1 - a:
            c, found = cc, True
            break
        pold = pnew
    if not found:  # never crossed (degenerate)
        c, pnew = n, 1.0
    delta = (1 - a - pold) / (pnew - pold) if pnew > pold else 0.0
    half = (c - 1 + delta) / n
    p = np.asarray(x, float) / n
    return np.maximum(p - half, 0.0), np.minimum(p + half, 1.0)


# (b) Goodman / Quesenberry-Hurst simultaneous intervals (anchor only).


def goodman(x, n, level=0.95):
    """Compute Wilson-score intervals with the Bonferroni chi-square constant.

    The constant is A = chi2_{1-alpha/G, df=1}.

    Returns:
        (lo, hi) proportion vectors.
    """
    x = np.asarray(x, float)
    G = len(x)
    A = chi2.ppf(1 - (1 - level) / G, df=1)
    denom = 2.0 * (n + A)
    disc = np.sqrt(A * (A + 4.0 * x * (n - x) / n))
    lo = np.maximum((A + 2.0 * x - disc) / denom, 0.0)
    hi = np.minimum((A + 2.0 * x + disc) / denom, 1.0)
    return lo, hi


# (c) Classical anchor-only Bonferroni Wald multinomial band.


def anchor_bonferroni(x, n, level=0.95):
    """Compute plain Bonferroni Wald binomial intervals per group at level 1-alpha/G.

    Returns:
        (lo, hi) proportion vectors.
    """
    x = np.asarray(x, float)
    G = len(x)
    z = norm.ppf(1 - (1 - level) / (2 * G))
    p = x / n
    se = np.sqrt(np.clip(p * (1 - p), 0, None) / n)
    return np.maximum(p - z * se, 0.0), np.minimum(p + z * se, 1.0)


# Evaluation.


def eval_multinomial(method_fn, gold, N, G, true_counts, n, reps):
    """Measure family-wise coverage and mean per-group count width of a multinomial method.

    The method sees the gold anchor only, and its proportion intervals are scaled to N.
    """
    hits, wsum = 0, 0.0
    for r in range(reps):
        rng = np.random.default_rng(1000 + r)
        idx = rng.choice(N, n, replace=False)  # gold anchor, without replacement
        x = np.bincount(gold[idx], minlength=G)
        lo, hi = method_fn(x, n)
        clo, chi = N * lo, N * hi
        hits += int(np.all((clo <= true_counts) & (true_counts <= chi)))
        wsum += float(np.mean(chi - clo))
    clo_cp, chi_cp = clopper_pearson(hits, reps)
    return {"cov": hits / reps, "cov_lo": clo_cp, "cov_hi": chi_cp, "mean_width": wsum / reps}


def eval_ppi(gold, assign, N, G, true_counts, n, reps):
    """Measure family-wise coverage and mean width of the PPI joint band.

    The band uses the max-statistic rule with mass conservation, on the oracle census and the
    gold-anchor rectifier.
    """
    hits, wsum = 0, 0.0
    for r in range(reps):
        rng = np.random.default_rng(1000 + r)
        idx = rng.choice(N, n, replace=False)
        b = groupby_joint_band(
            assign,
            assign[idx],
            gold[idx],
            G,
            N,
            method="maxstat",
            mass_conserve=True,
            seed=1000 + r,
        )
        hits += int(np.all((b["lo"] <= true_counts) & (true_counts <= b["hi"])))
        wsum += float(np.mean(b["width"]))
    clo_cp, chi_cp = clopper_pearson(hits, reps)
    return {"cov": hits / reps, "cov_lo": clo_cp, "cov_hi": chi_cp, "mean_width": wsum / reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--anchors", nargs="*", type=int, default=[50, 100, 150, 200])
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    multinomial = [
        ("sison_glaz", sison_glaz),
        ("goodman", goodman),
        ("anchor_bonferroni", anchor_bonferroni),
    ]

    for cond in ORDER:
        pick = PICK[cond]
        gold, assign, N, G = load(cond, pick)
        true_counts = np.bincount(gold, minlength=G)
        acc = float((assign == gold).mean())
        print(f"\n=== {cond} (G={G}, N={N}, {pick} acc={acc:.0%}) ===", flush=True)
        # The weak oracle exists for the text and image conditions only.
        weak = WEAK.get(cond)
        if weak:
            goldw, assignw, Nw, Gw = load(cond, weak)
            tcw = np.bincount(goldw, minlength=Gw)
            accw = float((assignw == goldw).mean())
        for n in args.anchors:
            if n > N:
                continue
            recs = []
            for mname, mfn in multinomial:
                r = eval_multinomial(mfn, gold, N, G, true_counts, n, args.reps)
                r.update({"method": mname, "oracle": "none"})
                recs.append(r)
            rp = eval_ppi(gold, assign, N, G, true_counts, n, args.reps)
            rp.update({"method": "ppi_maxstat", "oracle": pick})
            recs.append(rp)
            if weak and n <= Nw:
                rw = eval_ppi(goldw, assignw, Nw, Gw, tcw, n, args.reps)
                rw.update({"method": "ppi_maxstat", "oracle": weak})
                recs.append(rw)
            for r in recs:
                r.update(
                    {
                        "condition": cond,
                        "modality": MOD[cond],
                        "G": G,
                        "N": N,
                        "n": n,
                        "reps": args.reps,
                        "oracle_acc": acc
                        if r["oracle"] == pick
                        else (accw if r.get("oracle") == weak else None),
                    }
                )
                with open(OUT, "a") as fo:
                    fo.write(json.dumps(r) + "\n")
            sg, gd, bf, pp = recs[0], recs[1], recs[2], recs[3]
            line = (
                f"  n={n:3d} | SG cov={sg['cov']:.0%} w={sg['mean_width']:5.1f} | "
                f"Good cov={gd['cov']:.0%} w={gd['mean_width']:5.1f} | "
                f"Bonf cov={bf['cov']:.0%} w={bf['mean_width']:5.1f} | "
                f"PPI({pick}) cov={pp['cov']:.0%} w={pp['mean_width']:5.1f}"
            )
            if weak and n <= Nw:
                line += f" | PPI({weak}) cov={recs[4]['cov']:.0%} w={recs[4]['mean_width']:5.1f}"
            print(line, flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
