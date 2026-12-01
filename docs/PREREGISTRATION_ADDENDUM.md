# Pre-Registration Addendum: deviations and outcomes of the registered hypotheses

Dated 2026-11-03; updated 2026-11-13, when one predicate was withdrawn (§2).

This addendum goes with `docs/PREREGISTRATION.md` and leaves that file
unedited. Every count below is computed by `experiments/run_prereg_check.py` and
recorded in `results/prereg_check.json` (offline: it reads the tracked results,
opens the cost log read-only, and reads the git history). Times are America/Chicago (CDT).

File paths follow the current layout of the repository. At the time of the commits cited
below, the registries `mosaic/conditions.py` and `mosaic/conditions_media.py` were
`uqe/ext_conditions.py` and `uqe/ext_conditions_media.py`, the pre-registration was
`experiments/ext/PREREGISTRATION.md`, and the result files carried the prefix `ext_`.

## 1. What was frozen, and when

- **Freeze commit.** `6208405`, 2026-06-12 14:41:00. The file says it was frozen
  "before any paid run". The first MOSAIC oracle call came later, at 15:23:11.
  MOSAIC's paid embedding calls (`embed/ext/*`, text-embedding-3-large) began earlier,
  at 14:39:07, 1 min 53 s before the commit. Embeddings are not oracle verdicts, but they
  are paid calls, so "before any paid run" is accurate only for MOSAIC's oracle calls.
  The validation of the UQE reimplementation on UQE's own datasets (IMDB, ABCD, AirDialog, CLEVR;
  paid gpt-5.5 and embedding calls, 2026-06-11 17:57 to 2026-06-12 10:18) also preceded
  the freeze; it is not part of the benchmark.
- **One in-file amendment.** `ced6fa6`, 2026-06-12 15:33:32. It changed "batch sizes
  {1,8,32,50}; default 32" to "batch-size ablation {1,8,16,32,50}; default 16". The
  change followed the paid test probes that the pre-registration calls the smoke gate
  (`probe/row`, `probe/b16`, `probe/b32`, gpt-5.4-nano, 15:28) and test runs of
  clinc/travel, clinc/cancel and the five text group-bys (15:23–15:26). The file has not
  changed since this amendment. H1 below is
  evaluated on the amended default (`uqe_b16`).
- **What the frozen file does not contain.** It has no paraphrase sets, anchor splits,
  PPI/PPI++, WSR, simultaneous group-by band, two-phase estimator, or multi-oracle
  main suite. It names no multiple-comparison correction: "Holm" does not appear in it.
- **Registry commits.** The registries were committed after the freeze:
  `mosaic/conditions.py` in `ced6fa6` (15:33:32), `mosaic/conditions_media.py` in
  `d20a0d4` (18:53:02), the iNat conditions in `7c7e30d` (22:58:11), and the COCO
  supercategory group-by in `c997852` (23:07:22). For 10 keys, the commit landed
  minutes after that key's first test-run oracle call: civil_comments/toxic,
  clinc/cancel, clinc/travel, coco/person, speech/stop, and the group-bys
  amazon/category, civil_comments/subtype, clinc/domain, goemotions/emotion and
  massive/scenario. All 10 are in the frozen file, so their definitions predate the
  calls. The commit times only bound when the registry code was committed.

- **Provenance.** The freeze is commit
  `6208405ac16a0329306cda037e162fe8c4262b85` (2026-06-12 14:41:00 −05:00) and the
  amendment is `ced6fa602993f1cd7c089a74b5df1495ec4ed873` (15:33:32 −05:00). The public
  repository (https://github.com/wshi83/mosaic-benchmark) is an export of the development
  repository without its history, so it contains neither commit; there
  `run_prereg_check.py` does nothing and the tracked `results/prereg_check.json` is the
  record. The file as committed at `6208405` is `docs/PREREGISTRATION_ORIGINAL.md`, next to
  the amended `docs/PREREGISTRATION.md`, and their SHA-256 digests are the fields
  `sha256_frozen` and `sha256_current` of `results/prereg_check.json`. The survey file that
  both versions cite for their occurrence estimates (`docs/extension_research.json`) is a
  planning note that is not part of the release; the estimates it supplied are the
  `occurrence` fields of `mosaic/conditions*.py`. The file they call
  `experiments/ext/occurrence_actual.json` is now `results/occurrence_actual.json`. The
  timestamped development history is available from the author on request. The call
  times above can be checked against the released cost ledger, which timestamps every
  call.

## 2. Predicate and group-by accounting

**Filter predicates.** 51 are implemented. 49 are in the frozen file. Two were added
after the freeze, and each was committed before its own first oracle call. One implemented
predicate, `massive/cooking`, was withdrawn on 2026-11-13: its label map keeps the
`cooking_query` intent (4 of 11,514 rows) and omits `cooking_recipe` (207 rows), which its
wording asks for. The entry stays in `mosaic/conditions.py` and is listed in `WITHDRAWN`; no
reported result uses it, and the benchmark counts 50 filter predicates. §3 and §4
count these 50. The two later additions:

| key | registry commit | first paid oracle call |
|---|---|---|
| `k400/water` (agg) | `d20a0d4` 2026-06-12 18:53 | 2026-06-12 23:25 |
| `inat/fungus_retr` (retr) | `7c7e30d` 2026-06-12 22:58 | 2026-06-13 01:51 |

**Group-by attributes.** All 11 implemented attributes are registered. Two were
implemented with a taxonomy other than the registered one:

- `inat/kingdom`: registered as "taxonomic class (13-way kingdom/class level)". It was
  implemented at kingdom level, and the measured G is 3, not 13.
- `places/in_out`: registered as "16 scene super-categories". It was implemented as
  indoor/outdoor, with G = 2.

The registered and measured group counts also differ for `clinc/domain` (10 vs 11) and
`coco/supercategory` (12 vs 13).

**Registered conditions that were never run (5):**

- Amazon mixed predicate: COUNT WHERE "dissatisfied" AND verified_purchase=true
- COCO AVG: "how many distinct objects are in the image"
- iNaturalist RARE: single rare-species common-name conditions
- Speech Commands group-by: spoken word, 35-way
- Kinetics-400 group-by: about 38 parent action groups

**Registered protocol items that were not run as registered:**

- LOTUS `sem_agg` and `sem_topk`. Only `sem_filter` is used
  (`experiments/lotus_baseline.py`).
- Palimpzest. There is no code, result or ledger tag for it.
- The `lc` baseline on image, audio and video. It ran only on the text predicates.
- Budget sweeps B ∈ {32,…,1024} on COCO and Speech Commands. Only Civil Comments
  (civil_comments/toxic aggregation) was swept.
- The oracle-sensitivity ablation with Claude Haiku 4.5. Only gpt-5.5 ran on the
  six-condition subset.
- The COCO train2017 scale run (118,287 images).
- Bootstrap CIs with 1,000 resamples. The runs used 500 resamples, and the
  perfect-oracle ablation used 400.
- 8 trials for cheap text. Text aggregation at B = 128 has 8 trials, but text
  retrieval has 3.
- Speech Commands v2. The file registers 99,720 clips. The released table uses the
  84,848-clip train split (`outputs/tables/datasets.tex`).

**Prompt wording.** No committed WHERE string or γ(y) has been edited since it was
first committed: the history of the two registry files contains no deleted lines. The
implemented prompts do, however, reword five registered predicates in substance:

| key | change |
|---|---|
| civil_comments/toxic | adds "or unreasonable" |
| clinc/kitchen | "restaurants" becomes "dining" |
| inat/insect | drops "on a flower"; the registered GT was already approximated by Insecta |
| msrvtt/food | adds "drink" |
| places/food | adds "or drink" |

Nine more add text that spells out the registered GT rule (the list is in the JSON),
and the rest differ only cosmetically.

## 3. Registered prevalence vs. measured prevalence

Both columns are read from `outputs/tables/predicates.tex`, which has a "π pre-reg."
column and a "π meas." column.

**No registered prevalence (10 of 50):** civil_comments/insult, amazon/fully_satisfied,
clinc/kitchen, places/food, inat/bird, inat/plant, inat/fungus, inat/insect,
inat/fungus_retr, k400/water.

**Registered prevalence (40 of 50).** We measure the distance as ratio_off: 1 if the
measured value lies inside the registered range, else max(meas/hi, lo/meas).

- 23 are within the printed rounding (ratio_off ≤ 1.10).
- 17 are off by more than 1.10×. Of these, 10 are off by more than 1.25×, and 3 are
  off by 2× or more.

The 17 cells off by more than 1.10×, as registered → measured (ratio_off):

| key | registered → measured | ratio_off |
|---|---|---|
| k400/guitar | ~0.25% → 1.0% | 4.00 |
| msrvtt/music | ~15% → 7.3% | 2.05 |
| places/ice_rink | 0.27% → 0.55% | 2.04 |
| coco/hair_drier | ~0.3% → 0.18% | 1.67 |
| amazon/onestar_giftcard | 2–4% → 1.4% | 1.43 |
| coco/dog | ~5% → 3.5% | 1.43 |
| amazon/broken | 8–10% → 13.4% | 1.34 |
| coco/traffic_light | ~5% → 3.8% | 1.32 |
| speech/movement | ~11% → 14.3% | 1.30 |
| k400/dancing | ~2.5% → 3.2% | 1.28 |
| amazon/dissatisfied | 13–15% → 18.7% | 1.25 |
| coco/person | ~45% → 53.9% | 1.20 |
| speech/fwd_bwd | ~2.6% → 3.1% | 1.19 |
| msrvtt/cooking | ~4–5% → 3.4% | 1.18 |
| k400/instrument | ~5% → 5.8% | 1.16 |
| goemotions/anger | ~10% → 8.7% | 1.15 |
| places/outdoor | ~50% → 55.9% | 1.12 |

The pre-registration says registered rates "are re-computed exactly from labels at
normalization time … conditions do not change based on what we observe, only the
recorded denominator". So these gaps are differences between the registered priors and
the measured prevalence, not changes to any γ(y). No committed γ(y) has been edited (see the prompt
wording paragraph in §2).

## 4. Registered hypotheses H1–H3, evaluated as registered

The frozen file registers each hypothesis as a threshold and names no significance
test or multiplicity correction. Accordingly no Holm correction is applied; the
exploratory under-coverage tests use Benjamini–Hochberg FDR at q = 0.05. The results below
are measured on the deduplicated
cached results: duplicates are collapsed on (condition, method, budget, trial), and the
last row wins.

**H1: "uqe-batched ≥30% rel. error reduction vs uqe on vision aggregation at equal
budget."** Holds pooled, not per condition. The registration does not say which
reading applies, so H1 is not counted as supported.

- **Setup.** B = 128, `uqe_b16` vs. `uqe`, mean relative error over 3 matched trials,
  on 12 vision conditions (7 image and 5 video).
- **Per condition.** 5 of 12 meet the 30% bar (image only: 4 of 7). The 5 that meet it
  are coco/dog, inat/bird, inat/fungus, places/food and msrvtt/music. k400/instrument
  narrowly misses, at 29.8%. Four conditions get worse: coco/person, inat/plant,
  k400/dancing and places/outdoor.
- **Pooled.** Pooled over conditions, the reduction is 34.0% (image only: 44.7%). The
  per-condition median is 20.6%. The pooled figure is driven by the conditions with the
  largest errors.
- **Exploratory test, not registered.** A paired bootstrap (seed 0) of the error
  difference gives 0.553 (95% CI 0.140–1.029, p = 0.013, n = 12).

**H2: "stratified CI coverage within ±5pp of nominal."**

- **Real gpt-5.4-nano oracle: not supported.**
  - `uqe` covers 42.6% at nominal 95% (n = 176 runs) and 39.7% at nominal 90%
    (n = 121).
  - At B = 128 alone, it covers 46.3% at 95% and 48.8% at 90%. None of the 28
    conditions is within ±5 pp at 95%.
  - `uqe_b16` covers 20.0% at 95% and 7.5% at 90%.
- **Perfect hidden-label oracle: supported on average.** The ablation covers 10 text
  conditions. Mean coverage is 92.1% at 95% (range 88.5–96.0%) and 86.3% at 90%
  (range 84.0–89.0%). Seven of 10 conditions are within ±5 pp at 95%, and 6 of 10 at
  90%.
- **Interval type.** The interval is the stratified bootstrap
  (`mosaic.stats.stratified_bootstrap_ci`, 500 resamples), not a CLT interval. Pooling
  `uqe`, `uqe_b16` and `uqe_b32` gives 31.3% over the 352 deduplicated runs (35.5% over
  all 462 cached records, which include 110 duplicates); per-row `uqe` alone covers
  42.6% over 176 runs (43% in `outputs/tables/coverage.tex`).

**H3: "UQE Pareto-dominates udf and lc on ≥80% of tier-1 conditions."** Not
supported.

- **Definitions.**
  - *Tier 1* is the 13 datasets of the benchmark (`outputs/tables/datasets.tex`), the 13 the
    frozen file lists under "Per-dataset conditions". The frozen file names only CelebA as tier 2.
  - *Error* is mean relative error for aggregation (B = 128) and 1 − mean
    budget-capped F1 for retrieval (B = 256).
  - *Cost* is the mean logged cost per query. A run that was logged again from the cache
    at zero cost keeps the cost of its paid record, since it reuses those calls.
  - *Dominance* means no worse on both error and cost, and strictly better on one.
- **`uqe`.** Over the 51 condition × task cells (50 predicates; civil_comments/toxic
  runs both tasks), `uqe` dominates both baselines on 0 of 51. `lc` ran only on the 20
  text cells, and on those 20 the count is also 0: `lc` is cheaper than `uqe` on every
  text cell. `uqe` dominates `udf` alone on 23 of 51 cells (45%).
- **`uqe_b16`** (batched UQE) dominates both baselines on 6 of 20 text
  cells (30%). It dominates `udf` on 33 of 51 cells (65%).
- **Group-by** (supplementary; there is no `udf`). `uqe` dominates `lc` on mean EMD and
  cost on 1 of 11 configurations (cremad/emotion).

## 5. Exploratory analyses added after registration

The following analyses were all added after 2026-06-12 and are **exploratory**. None of
them appears in the frozen file. They re-analyze oracle verdicts collected under the frozen
conditions or, for the main suite, verdicts from additional oracles on the same frozen
predicates and fixed gold-stratified pools. No condition, threshold or γ(y) was changed
for them:

- the main suite of 61 cells over seven oracles: `run_oracle_sweep.py`, `run_debias.py`,
  `run_bias_ci.py`
- the gold-anchor analyses, PPI and PPI++: `run_debias.py`, `run_anchor_*.py`
- WSR betting intervals: `run_lambda_wsr.py`
- the simultaneous group-by band: `run_groupby_band.py`, `run_gband_*.py`
- the retrieval interval: `run_retrieval_ppi.py`
- the larger pools at native prevalence: `run_largepool.py`, `reanalyze_largepool*.py`
- the two-phase estimator on a sampled pool: `run_sampledpool.py`
- the paraphrase and few-shot prompt ablations: `run_prompt_ablations.py`
- the decline and unparseable re-scoring: `run_decline_rates.py`
- the cell-level coverage summaries: `run_cell_coverage.py`
- the engine with a nested gold anchor: `run_engine_anchor.py`
- the reasoning-on oracle control, run 2026-11-03: `run_reasoning_control.py`

The frozen file registers gpt-5.4-nano (text and vision) and gpt-audio-mini as the
oracles, with a gpt-5.5 + Claude Haiku 4.5 sensitivity subset; the other oracles of the main suite,
the anchor sizes (n = 25–200) and the Monte-Carlo anchor seeds were all chosen after the
freeze.

**Registered data outside the 13 datasets.** The frozen file's exclusions section also
names TAG-Bench and UDA-Bench. Neither is one of MOSAIC's 13 datasets. A UDA-Bench
Player probe (3 conditions × `uqe`/`udf` × 5 trials, `results/uda.jsonl`,
committed 2026-06-13, $0.11) is not part of the reported results; its spend is inside
MOSAIC's $61.38.

The only confirmatory claims are H1–H3, with the outcomes in §4.
