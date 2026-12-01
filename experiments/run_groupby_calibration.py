"""Coverage of the group-by band by anchor size.

The Gaussian max-statistic band (groupby_joint_band) is valid asymptotically in the
per-group anchor count: it over-covers at n = 150 and under-covers with many groups and a
small anchor. For four group-by conditions with G in {6, 11, 13, 18} groups, one oracle
each (PICK), the script draws 400 anchors at each anchor size n in {50, 100, 150, 200} and
records:

- the family-wise coverage and the mean per-group width of the max-statistic band;
- the same for the per-group WSR band (groupby_wsr_band), which keeps family-wise coverage
  at or above nominal at every n at a larger width;
- the width of the bounding box of the chi-square ellipsoid (Chatzi et al., 2024) relative
  to the max-statistic band, computed as the ratio of the two critical values: the box is
  1.3-1.8x wider.

Reads the gold group and the oracle's group assignment of every pool row from
results/groupby_band/<cond>.jsonl, drops the rows that the oracle did not assign, and
writes results/groupby_calibration.jsonl, one record per condition and anchor size.

Usage:
    python -m experiments.run_groupby_calibration
"""

import json

import numpy as np
from scipy import stats as sps

from mosaic import config
from mosaic.ppi import groupby_joint_band, groupby_wsr_band

GB = config.RESULTS_DIR / "groupby_band"
OUT = config.RESULTS_DIR / "groupby_calibration.jsonl"
PICK = {
    "cremad_emotion": "gpt-audio-mini",
    "clinc_domain": "gpt-5.5",
    "coco_super": "gpt-5.5",
    "massive_scenario": "gpt-5.5",
}
ORDER = ["cremad_emotion", "clinc_domain", "coco_super", "massive_scenario"]


def load(cond, model):
    rows = [json.loads(l) for l in (GB / f"{cond}.jsonl").read_text().splitlines()]
    gold = np.array([r["gold"] for r in rows])
    assign = np.array([r["assign"].get(model) for r in rows], dtype=object)
    v = np.array([x is not None for x in assign])
    return gold[v], assign[v].astype(int)


def main():
    if OUT.exists():
        OUT.unlink()
    for cond in ORDER:
        gold, assign = load(cond, PICK[cond])
        G = int(gold.max() + 1)
        N = len(gold)
        tc = np.bincount(gold, minlength=G)
        for n in [50, 100, 150, 200]:
            if n > N:
                continue
            reps = 400
            mx_hit = wsr_hit = 0
            mx_w = wsr_w = 0.0
            ell_ratio = 0.0
            for r in range(reps):
                a = np.random.default_rng(r).choice(N, n, replace=False)
                mx = groupby_joint_band(
                    assign, assign[a], gold[a], G, N, method="maxstat", mass_conserve=True, seed=r
                )
                ws = groupby_wsr_band(assign, assign[a], gold[a], G, N, mass_conserve=True)
                mx_hit += int(np.all((mx["lo"] <= tc) & (tc <= mx["hi"])))
                wsr_hit += int(np.all((ws["lo"] <= tc) & (tc <= ws["hi"])))
                mx_w += float(mx["width"].mean())
                wsr_w += float(ws["width"].mean())
                # Before mass conservation, the bounding box of the ellipsoid has half-width
                # q_ell * se and the max-statistic band q * se, so the ratio of the widths
                # is q_ell / q.
                q_ell = np.sqrt(sps.chi2.ppf(0.95, G))
                ell_ratio += q_ell / mx["q"]
            rec = {
                "condition": cond,
                "G": G,
                "N": N,
                "n": n,
                "maxstat_cov": mx_hit / reps,
                "wsr_cov": wsr_hit / reps,
                "maxstat_width": mx_w / reps,
                "wsr_width": wsr_w / reps,
                "ellipsoid_ratio": ell_ratio / reps,
            }
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"{cond:16s} G={G:2d} n={n:3d}: maxstat cov={rec['maxstat_cov']:.0%} "
                f"WSR cov={rec['wsr_cov']:.0%} (w {rec['maxstat_width']:.1f}->{rec['wsr_width']:.1f}) "
                f"ellipsoid {rec['ellipsoid_ratio']:.2f}x maxstat",
                flush=True,
            )
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
