#!/bin/bash
# Regenerate every table and figure from the per-trial results in results/: tables (LaTeX)
# in outputs/tables/, figures (PDF) in outputs/figures/. Makes no API calls.
#
#   bash scripts/reproduce_all.sh [--fetch-cache] [--recompute]
#
# --recompute also re-runs the Monte Carlo analyses whose outputs are tracked in results/
# (about an hour and a half on 32 cores); without it the tables are built from those files.
#
# Four inputs are optional. A step that needs a missing one is skipped and the tracked
# output it would rewrite is kept:
#   results/ledger.sqlite      the cost log and
#   results/llm_cache.sqlite   the oracle-response cache, both release assets;
#                              --fetch-cache downloads them
#   data/processed/ext/        the 13 datasets (python -m mosaic.data.download, then
#                              python -m mosaic.data.normalize); used only if all are present
#   embeddings/ext/            their embeddings (python -m mosaic.embed.text, mosaic.embed.media)
set -euo pipefail
cd "$(dirname "$0")/.."

FETCH=0
RECOMPUTE=0
for a in "$@"; do
  case "$a" in
    --fetch-cache) FETCH=1 ;;
    --recompute) RECOMPUTE=1 ;;
    *) echo "usage: $0 [--fetch-cache] [--recompute]" >&2; exit 2 ;;
  esac
done

python -c "import mosaic, numpy, pandas, scipy, matplotlib" 2>/dev/null || {
  echo "Python environment not active: conda env create -f environment.yml && conda activate mosaic" >&2
  exit 1; }

RELEASE=https://github.com/wshi83/mosaic-benchmark/releases/download/v1.0-pvldb
LEDGER=results/ledger.sqlite
CACHE=results/llm_cache.sqlite
DATA=data/processed/ext
RATERS=data/raw/ext/go_emotions/raw      # per-rater GoEmotions annotations, part of the download
EMB=embeddings/ext
DATASETS="civil_comments amazon_reviews go_emotions clinc150 massive coco places365 inat2021
          speech_commands urbansound8k cremad msrvtt kinetics400"
skip() { echo "[skip] $1"; }
# have_emb NAME...: every dataset has embeddings; have_strata NAME...: and k-means strata
have_emb() { local d; for d in "$@"; do compgen -G "$EMB/$d/shard_*.npy" > /dev/null || return 1; done; }
have_strata() { local d; for d in "$@"; do [[ -f "$EMB/$d/clusters.npy" ]] || return 1; done; }

if (( FETCH )); then
  echo "[0/4] download the cost log and the response cache (only if missing)"
  for f in "$LEDGER" "$CACHE"; do
    [[ -f "$f" ]] && { echo "  have $f"; continue; }
    curl -fL --retry 3 -o "$f.gz" "$RELEASE/$(basename "$f").gz" && gunzip "$f.gz"
  done
fi
[[ -f "$LEDGER" ]] && HAVE_LEDGER=1 || HAVE_LEDGER=0
[[ -f "$CACHE" ]] && HAVE_CACHE=1 || HAVE_CACHE=0
HAVE_DATA=1
for d in $DATASETS; do [[ -f "$DATA/$d.parquet" ]] || HAVE_DATA=0; done
HAVE_RATERS=0
(( HAVE_DATA )) && compgen -G "$RATERS/*.parquet" > /dev/null && HAVE_RATERS=1
echo "inputs: ledger=$HAVE_LEDGER cache=$HAVE_CACHE datasets=$HAVE_DATA"

echo "[1/4] unit tests"
python -m pytest tests -q -p no:cacheprovider

echo "[2/4] analyses of the stored oracle verdicts"
python -m experiments.run_debias                       # results/debias.jsonl
python -m experiments.reanalyze_largepool_anchor       # results/largepool_anchor.jsonl
if (( RECOMPUTE )); then
  if (( HAVE_DATA )); then
    python -m experiments.run_bias_ci                  # results/bias_ci.jsonl, pool_accounting.jsonl
    python -m experiments.run_threshold_sweep          # results/threshold.jsonl
    python -m experiments.run_convention_split         # results/convention_split.jsonl
  else skip "run_bias_ci, run_threshold_sweep, run_convention_split need the 13 datasets in $DATA"; fi
  if (( HAVE_RATERS )); then
    python -m experiments.run_goemotions_ambiguity     # results/goemotions_ambiguity.jsonl
  else skip "run_goemotions_ambiguity needs the 13 datasets and $RATERS"; fi
  if have_strata amazon_reviews civil_comments go_emotions clinc150 massive coco inat2021 \
                 cremad kinetics400 msrvtt; then
    python -m experiments.run_efficiency               # results/efficiency.jsonl
  else skip "run_efficiency needs the engine's k-means strata, $EMB/<dataset>/clusters.npy"; fi
  python -m experiments.run_baselines                  # results/baselines.jsonl
  python -m experiments.run_lambda_wsr                 # results/lambda_validation.jsonl, wsr_buckets.jsonl
  python -m experiments.run_allocation                 # results/allocation.jsonl
  python -m experiments.run_sampledpool                # results/sampledpool.jsonl
  python -m experiments.run_decision_payoff            # results/decision.jsonl
  python -m experiments.run_gband_multinomial          # results/gband_multinomial.jsonl
  python -m experiments.run_groupby_calibration        # results/groupby_calibration.jsonl
  python -m experiments.run_guarantee_gap              # results/guarantee_gap.jsonl
  python -m experiments.reanalyze_largepool            # results/largepool.jsonl
fi
if (( HAVE_DATA )); then
  python -m experiments.run_human                      # results/human.jsonl
  python -m experiments.run_retrppi_labelonly          # results/retrppi_labelonly.json
else skip "run_human, run_retrppi_labelonly need the 13 datasets in $DATA"; fi
if (( HAVE_RATERS )); then
  python -m experiments.run_rater_balance              # rater_balance.tex
else skip "run_rater_balance needs the 13 datasets and $RATERS"; fi

echo "[3/4] summaries that read the cost log"
if (( HAVE_LEDGER )); then
  python -m experiments.make_cost_summary              # results/cost_summary.json
  python -m experiments.run_prereg_check               # results/prereg_check.json
  python -m experiments.uqe_validation.make_report     # docs/uqe_validation.md
else skip "make_cost_summary, run_prereg_check, uqe_validation.make_report need $LEDGER"; fi

echo "[4/4] tables and figures"
# analyses that write their own table or figure
python -m experiments.run_mc_ci                        # cov_significance.tex
if (( HAVE_LEDGER )); then
  python -m experiments.run_cost_pareto                # crossover.tex, cost_trust.pdf
else
  skip "run_cost_pareto needs $LEDGER for per-call prices; redrawing cost_trust.pdf from results/cost_pareto.jsonl"
  python -m experiments.run_cost_pareto --figure-only
fi
python -m experiments.run_anchor_design                # anchor_design.tex
python -m experiments.run_ensemble                     # ensemble.tex
python -m experiments.run_efflaw_fit                   # efflaw_fit.tex, tau_fit.pdf
python -m experiments.run_engine_endtoend              # guarantee_measured.tex, engine_vs_mosaic.pdf
if (( RECOMPUTE )); then
  python -m experiments.run_gband_frontier             # gband_ablation.tex, gband_frontier.pdf
else
  python -m experiments.run_gband_frontier --figure-only
fi
python -m experiments.run_decline_rates                # decline.tex
python -m experiments.run_cell_coverage                # cell_coverage.tex
if (( HAVE_DATA )); then
  python -m experiments.run_anchor_noise               # anchor_noise.tex
else skip "run_anchor_noise needs the 13 datasets in $DATA"; fi
if (( HAVE_LEDGER )) && have_emb amazon_reviews civil_comments go_emotions inat2021 speech_commands; then
  python -m experiments.run_engine_anchor              # engine_anchor.tex
else skip "run_engine_anchor needs $LEDGER (per-call costs) and the embeddings of its five datasets in $EMB"; fi
if (( HAVE_CACHE && HAVE_DATA )); then
  python -m experiments.run_native_bias                # native_bias.tex
else skip "run_native_bias needs $CACHE and the 13 datasets in $DATA"; fi
# tables
python -m experiments.make_baselines_table             # baselines_dual.tex, baselines.tex, baselines.pdf
python -m experiments.make_sampledpool_table           # sampledpool.tex
python -m experiments.make_allocation_table            # allocation.tex
python -m experiments.make_bias_ci_tables              # bias_ci.tex, pool_accounting.tex
python -m experiments.make_oracle_bias_table           # oracle_bias.tex
python -m experiments.make_percond_table               # percond.tex
python -m experiments.make_threshold_table             # threshold.tex
python -m experiments.make_joint_band_table            # joint_band.tex
python -m experiments.make_groupby_calibration_table   # gbcalib.tex
python -m experiments.make_gband_multinomial_table     # gband_multinomial.tex
python -m experiments.make_robustness_tables           # wsr_buckets.tex, goemo.tex, largepool.tex
python -m experiments.make_restore_table               # restore.tex
python -m experiments.make_coverage_table              # coverage.tex
python -m experiments.make_human_table                 # human.tex
python -m experiments.make_decision_table              # decision.tex
python -m experiments.make_datasets_table              # datasets.tex
python -m experiments.make_batch_table                 # batch.tex
python -m experiments.make_sixmethod_table             # sixmethod.tex
python -m experiments.make_reasoning_table             # reasoning_control.tex
python -m experiments.make_label_contracts             # label_contracts.tex
python -m experiments.make_sources_table               # sources.tex
python -m experiments.make_retrieval_table             # retrieval.tex
python -m experiments.make_retrieval_convention_tables # retrppi.tex, convention.tex, frontier.tex
if (( HAVE_DATA )); then
  python -m experiments.make_predicates_table          # predicates.tex, prompts.tex
else skip "make_predicates_table needs the 13 datasets in $DATA (prevalences from the hidden labels)"; fi
# figures
python -m experiments.make_figures                     # anchor_curve.pdf, frontier.pdf, pipeline.pdf, tau.pdf
python -m experiments.make_hero_figure                 # hero.pdf
python -m experiments.make_example_figure              # example.pdf
python -m experiments.make_native_figure               # native_transport.pdf
python -m experiments.make_bias_heatmap                # bias_heatmap.pdf
python -m experiments.make_gb_calibration_figure       # gb_calibration.pdf
python -m experiments.make_deployment_figure           # deployment.pdf
python -m experiments.make_convention_figure           # convention.pdf
python -m experiments.make_anchor_robustness_figure    # anchor_robustness.pdf
if (( HAVE_DATA )); then
  python -m experiments.make_benchmark_overview        # benchmark_overview.pdf
else skip "make_benchmark_overview needs the 13 datasets in $DATA (prevalences from the hidden labels)"; fi
echo "done: tables and figures are in $(python -c 'from mosaic import config; print(config.OUTPUT_DIR)')"
