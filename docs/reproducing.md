# Reproducing the results

## Requirements

- Python 3.11 with the packages of `environment.yml`.
- TeX Live for the figures, which typeset their text with LaTeX (Linux Libertine and
  Inconsolata): the packages `libertine`, `inconsolata`, `newtx`, `psnfss`, `type1cm` and
  `underscore`. The results were produced with TeX Live 2026.

## What `scripts/reproduce_all.sh` does

1. Runs the unit tests.
2. Recomputes the analyses of the stored oracle verdicts that take seconds
   (`experiments/run_debias.py` and others).
3. Recomputes the cost summary, the pre-registration check and the UQE validation report
   (`docs/uqe_validation.md`).
4. Regenerates every table (LaTeX, in `outputs/tables/`) and figure (PDF, in
   `outputs/figures/`).

It never calls a model. Every step reads the tracked files in `results/`; some also need the
inputs below and are skipped, with a message, when those are missing. A skipped step leaves
the tracked result files as they are, and the tables and figures that only it writes are not
produced: without the datasets, `benchmark_overview.pdf`, `predicates.tex`, `prompts.tex`,
`rater_balance.tex`, `anchor_noise.tex`, `native_bias.tex` and `engine_anchor.tex`; without the
cost log, also `crossover.tex`. Without the datasets the script takes about 15 minutes on one
CPU node.

| Input | Where it comes from | Steps that need it |
|---|---|---|
| `results/ledger.sqlite` (cost log) | release asset, `--fetch-cache` | cost summary, per-call prices of the cost tables, pre-registration check, UQE validation report |
| `results/llm_cache.sqlite` (oracle responses) | release asset, `--fetch-cache` | the gap at native prevalence (`run_native_bias.py`), which also needs the datasets |
| the 13 datasets, `data/processed/ext/<name>.parquet` | `mosaic.data.download`, `mosaic.data.normalize` | rater-agreement analyses (`run_rater_balance.py` also reads the per-rater GoEmotions file that the download puts in `data/raw/ext/go_emotions/raw/`), label-only retrieval intervals, anchor-noise study, predicate tables, benchmark overview figure |
| `embeddings/ext/` | `mosaic.embed.text`, `mosaic.embed.media` | nested-anchor study (`run_engine_anchor.py`: the embeddings of its five datasets, and the cost log) |
| development git history | not public | pre-registration check (`run_prereg_check.py`); `results/prereg_check.json` is its record |

The steps that read the datasets run only when all 13 are present (see [Datasets](#datasets)).
Setting the environment variable `MOSAIC_OUTPUT_DIR` writes the tables and figures to another
directory.

Fifteen longer analyses are not repeated by default; the tables are built from their tracked
outputs. `--recompute` re-runs them (fourteen in step 2, `run_gband_frontier.py` in step 4),
which adds about an hour and a half on 32 cores (`run_baselines.py` alone takes 50 minutes):

| Script | Writes | Also needs |
|---|---|---|
| `run_baselines.py` | `baselines.jsonl` | |
| `run_lambda_wsr.py` | `lambda_validation.jsonl`, `wsr_buckets.jsonl` | |
| `run_allocation.py` | `allocation.jsonl` | |
| `run_sampledpool.py` | `sampledpool.jsonl` | |
| `run_decision_payoff.py` | `decision.jsonl` | |
| `run_gband_multinomial.py` | `gband_multinomial.jsonl` | |
| `run_gband_frontier.py` | `gband_frontier.jsonl` | |
| `run_groupby_calibration.py` | `groupby_calibration.jsonl` | |
| `run_guarantee_gap.py` | `guarantee_gap.jsonl` | |
| `reanalyze_largepool.py` | `largepool.jsonl` | |
| `run_bias_ci.py` | `bias_ci.jsonl`, `pool_accounting.jsonl` | the datasets |
| `run_threshold_sweep.py` | `threshold.jsonl` | the datasets |
| `run_convention_split.py` | `convention_split.jsonl` | the datasets |
| `run_goemotions_ambiguity.py` | `goemotions_ambiguity.jsonl` | the datasets |
| `run_efficiency.py` | `efficiency.jsonl` | the engine's k-means strata, `embeddings/ext/<dataset>/clusters.npy`, which the first engine run on a dataset writes |

Seeds are fixed in each script. In the pinned environment a run rewrites every tracked result
file with identical content, and the tables and figures come out byte for byte the same on
every run. With other versions of NumPy or TeX, the last digits of some result files and the
bytes of the figure PDFs can differ; the numbers in the tables do not.

The response cache stores, for every oracle request, the model, a SHA-256 of the request and
the response, but not the prompt. The oracle verdicts come from provider model aliases that
can change over time, so the cache is what keeps the study replayable.

## Scripts

`experiments/run_*.py` write the files in `results/`, and `experiments/make_*.py` turn them
into tables and figures. Eleven scripts call a model:

| Script | Writes |
|---|---|
| `run_text.py`, `run_media.py` | engine runs: `aggregation.jsonl`, `retrieval.jsonl`, `groupby.jsonl` |
| `lotus_baseline.py` | LOTUS rows of the same files |
| `run_oracle_sweep.py` | `oracle_sweep/`: one pool per predicate, labeled by every oracle |
| `run_largepool.py` | `largepool/`: larger pools at native prevalence |
| `run_groupby_band.py` | `groupby_band/`: group assignments for the group-by band; `groupby_band_results.jsonl` |
| `run_retrieval_ppi.py` | `retrieval_ppi.jsonl`, `retrieval_ppi_ranked.npz` |
| `run_ablations.py`, `run_prompt_ablations.py` | `ablations.jsonl`, `prompt_abl.jsonl` |
| `run_reasoning_control.py` | `reasoning_control.jsonl`, `reasoning_control_summary.json` |
| `run_uda.py` | `uda.jsonl` (a probe on UDA-Bench documents, recorded in the pre-registration addendum) |

All other scripts work from those files.

## Tables and figures

Each output is written by one script. The two figures in the README are rasterized from
`outputs/figures/pipeline.pdf` and `outputs/figures/hero.pdf` with `pdftoppm -r 220 -png`.

<details>
<summary>The 18 figures (<code>outputs/figures/</code>)</summary>

| File | Shows | Script |
|---|---|---|
| `example.pdf` | one count query answered by the engine at three budgets and with a nested gold anchor | `make_example_figure.py` |
| `hero.pdf` | the signed oracle–label gap of the 61 (predicate, model) pairs; coverage with and without a 100-row anchor | `make_hero_figure.py` |
| `pipeline.pdf` | the four steps of the benchmark: construct, execute, calibrate, evaluate | `make_figures.py` |
| `benchmark_overview.pdf` | the datasets, query types and prevalences of the benchmark | `make_benchmark_overview.py` |
| `engine_vs_mosaic.pdf` | coverage of the engine's interval as its budget grows, against anchored intervals | `run_engine_endtoend.py` |
| `convention.pdf` | the gap as the labeling threshold moves, and where human raters disagree | `make_convention_figure.py` |
| `cost_trust.pdf` | coverage against dollars spent on oracle calls and on gold labels | `run_cost_pareto.py` |
| `tau.pdf` | variance reduction of PPI++ against the oracle–label correlation | `make_figures.py` |
| `tau_fit.pdf` | fit and residuals of that relation | `run_efflaw_fit.py` |
| `anchor_curve.pdf` | coverage of PPI++ and of the oracle-only interval against anchor size | `make_figures.py` |
| `anchor_robustness.pdf` | anchors that are not a uniform sample, and anchors with noisy labels | `make_anchor_robustness_figure.py` |
| `baselines.pdf` | coverage and width of the anchor-based estimators | `make_baselines_table.py` |
| `bias_heatmap.pdf` | the signed gap of every (predicate, model) cell | `make_bias_heatmap.py` |
| `gband_frontier.pdf` | joint coverage of per-group intervals and of the joint band as the number of groups grows | `run_gband_frontier.py` |
| `gb_calibration.pdf` | coverage of the group-by band by anchor size | `make_gb_calibration_figure.py` |
| `deployment.pdf` | anchor calibration with a sampled oracle, for threshold decisions, and for retrieval | `make_deployment_figure.py` |
| `frontier.pdf` | retrieval quality against predicate prevalence | `make_figures.py` |
| `native_transport.pdf` | the gap measured at native prevalence against the gap on balanced pools | `make_native_figure.py` |

</details>

<details>
<summary>The 44 tables (<code>outputs/tables/</code>)</summary>

| File | Shows | Script |
|---|---|---|
| `datasets.tex` | the 13 datasets and the hidden label behind their predicates | `make_datasets_table.py` |
| `sources.tex` | dataset sources and licenses | `make_sources_table.py` |
| `predicates.tex`, `prompts.tex` | the predicate registry with registered and measured prevalences; the oracle prompt templates | `make_predicates_table.py` |
| `label_contracts.tex` | predicates whose dataset label is a proxy for the asked property, and the results without them | `make_label_contracts.py` |
| `pool_accounting.tex`, `bias_ci.tex` | pool sizes and valid verdicts; the gap of every cell with its confidence interval | `make_bias_ci_tables.py` |
| `coverage.tex` | coverage of the engine's bootstrap interval under a perfect and a real oracle; error by oracle | `make_coverage_table.py` |
| `restore.tex` | coverage with and without a 100-row gold anchor | `make_restore_table.py` |
| `sixmethod.tex` | uncorrected aggregation error by engine | `make_sixmethod_table.py` |
| `batch.tex` | aggregation error by oracle batch size | `make_batch_table.py` |
| `baselines_dual.tex`, `baselines.tex` | interval estimators at a 100-row anchor, short and full | `make_baselines_table.py` |
| `oracle_bias.tex` | the gap by model family and size | `make_oracle_bias_table.py` |
| `percond.tex` | detail of all 61 (predicate, model) cells | `make_percond_table.py` |
| `decline.tex` | rates of declined and unparseable verdicts | `run_decline_rates.py` |
| `guarantee_measured.tex` | how often an oracle-relative tolerance band holds the true count | `run_engine_endtoend.py` |
| `human.tex` | oracle accuracy on Civil Comments where annotators agree and where they split | `make_human_table.py` |
| `rater_balance.tex` | the same contrast with the class composition balanced | `run_rater_balance.py` |
| `convention.tex`, `retrppi.tex`, `frontier.tex` | the gap on rater-agreement subsets; coverage of the retrieval intervals; retrieval quality by prevalence | `make_retrieval_convention_tables.py` |
| `goemo.tex`, `wsr_buckets.tex`, `largepool.tex` | the rater-agreement split on GoEmotions; width of the betting interval by prevalence; the anchor-size sweep on native-prevalence pools | `make_robustness_tables.py` |
| `reasoning_control.tex` | the gap with reasoning enabled | `make_reasoning_table.py` |
| `threshold.tex` | the gap as the labeling threshold moves | `make_threshold_table.py` |
| `ensemble.tex` | the gap of majority-vote ensembles | `run_ensemble.py` |
| `cov_significance.tex` | Monte Carlo intervals and under-coverage tests of every reported coverage | `run_mc_ci.py` |
| `cell_coverage.tex` | per-cell coverage of PPI++ by anchor size | `run_cell_coverage.py` |
| `efflaw_fit.tex` | fit of the variance-reduction relation 1 / (1 - rho^2) | `run_efflaw_fit.py` |
| `crossover.tex` | pool size at which an oracle census costs more than the gold anchor | `run_cost_pareto.py` |
| `allocation.tex` | Neyman allocation of the anchor across strata | `make_allocation_table.py` |
| `anchor_design.tex` | skewed anchors and inverse-probability weighting | `run_anchor_design.py` |
| `anchor_noise.tex` | anchors labeled by a single rater against the consensus | `run_anchor_noise.py` |
| `joint_band.tex` | simultaneous coverage and width of the group-by bands | `make_joint_band_table.py` |
| `gbcalib.tex` | calibration of the group-by bands by anchor size | `make_groupby_calibration_table.py` |
| `gband_ablation.tex` | the joint band without its multiplicity correction, max statistic or mass conservation | `run_gband_frontier.py` |
| `gband_multinomial.tex` | the joint band against multinomial confidence regions | `make_gband_multinomial_table.py` |
| `retrieval.tex` | budget-capped retrieval across the four modalities | `make_retrieval_table.py` |
| `decision.tex` | accuracy of threshold decisions by estimator and anchor size | `make_decision_table.py` |
| `native_bias.tex` | the gap measured at native prevalence | `run_native_bias.py` |
| `sampledpool.tex` | two-phase PPI on a sampled pool | `make_sampledpool_table.py` |
| `engine_anchor.tex` | the gold anchor nested inside the engine's sample | `run_engine_anchor.py` |

</details>

## Running the experiments that call the models

These runs need the datasets, their embeddings, and the packages of
`requirements-media.txt` in a separate environment (see the header of that file). API keys
are read from a git-ignored `.env` file in the repository root: `OPENAI_API_KEY` and
`ANTHROPIC_API_KEY`; the UQE validation, which ran on Azure, also reads
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`.

```bash
python -m mosaic.embed.text ext/<dataset>      # text embeddings (API)
python -m mosaic.embed.media ext/<dataset>     # CLIP and CLAP embeddings (GPU)

python -m experiments.run_text --task agg --trials 8 --budget 128
python -m experiments.run_text --task retr --trials 3 --budget 256
python -m experiments.run_text --task groupby --trials 3
python -m experiments.run_media
python -m experiments.run_media --task groupby
python -m experiments.lotus_baseline --task both
python -m experiments.run_oracle_sweep --modality text image audio video
```

Every oracle call goes through the response cache first, so with the released cache in place
a run pays only for requests the cache does not hold. Cache hits are appended to the cost log
as rows flagged `cached`, at no cost, and embedding requests are logged but not cached.
`BUDGET_CAP_USD` in `mosaic/config.py` is a hard limit on the total logged spend. The API
calls of the study cost $61.38; `results/cost_summary.json` gives the breakdown.

`run_retrieval_ppi.py` embeds each predicate text with one request that bypasses the cache
and the cost log and stores the vector in `retrieval_ppi_ranked.npz`. With `--offline` it
uses the stored vectors, refuses any request the cache cannot answer, and reproduces
`retrieval_ppi.jsonl` exactly; like the other runs it needs the datasets and embeddings.

## Datasets

Dataset keys carry the prefix `ext/` (`ext/civil_comments`, and likewise the directories
`data/processed/ext/` and `embeddings/ext/` and the cost-log tags `ext/...`). The prefix
separates the 13 MOSAIC datasets from the four datasets of the UQE validation.

`python -m mosaic.data.download` exits with status 1 when a dataset could not be fetched;
`python -m mosaic.data.normalize` then processes the datasets that are complete. After
normalization, `python -m mosaic.data.audio_standardize` converts the extracted audio
to mono 16-bit WAV at 16 kHz, which the audio oracle requires (it needs `soundfile` and
`librosa`, from `requirements-media.txt`).

### Speech Commands

The copy of Speech Commands v0.02 (Warden, 2018) used here is the Hugging Face Hub's parquet
conversion of `google/speech_commands`, which the Hub has since removed, so its pinned commit
no longer resolves. The six training shards used (2.5 GB) are
[release assets](https://github.com/wshi83/mosaic-benchmark/releases/tag/v1.0-pvldb) of this
repository, redistributed unchanged under the license of the dataset,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
`python -m mosaic.data.download speech_commands` fetches them from there and checks each by
SHA-256.

## Pre-registration

`docs/PREREGISTRATION_ORIGINAL.md` is the pre-registration as committed on June 12, 2026,
before the first oracle call of MOSAIC, and `docs/PREREGISTRATION.md` includes the one
amendment made later that day. `docs/PREREGISTRATION_ADDENDUM.md` lists every deviation and
the outcome of the three registered hypotheses. File paths inside the two pre-registration
files are those of the repository at that time. `results/occurrence_actual.json` is the file
they cite for measured occurrence rates: eleven checks on the five text datasets from the
day of the freeze, and the row counts of the datasets normalized afterwards.

## UQE validation

UQE has no public code, so the engine in `mosaic/kernels/` and `mosaic/uql/` is a
reimplementation from its published description. [uqe_validation.md](uqe_validation.md)
compares it with the published tables on UQE's own datasets; `experiments/uqe_validation/`
holds the scripts.
