#!/bin/bash
# Run the UQE reimplementation on UQE's own datasets (IMDB, ABCD, AirDialog, CLEVR): the
# published aggregation, retrieval and group-by tables, the budget sweep on IMDB, and
# the sampling-variance ablation. Needs the datasets (download_data.sh, normalize_data.py),
# their embeddings, and API keys; every call goes through the response cache and the cost cap.
set -euo pipefail
cd "$(dirname "$0")/../.."

TEXT="imdb/positive abcd/account_access abcd/single_item_query airdialog/book airdialog/cancel airdialog/no_flight airdialog/no_reservation"
CLEVR="clevr/obj_count_lt_4 clevr/spheres_gt_3"

python -m experiments.uqe_validation.run_fig4
python -m experiments.uqe_validation.run_aggregation --conditions $TEXT $CLEVR --trials 8 --budget 128
python -m experiments.uqe_validation.run_retrieval --conditions $TEXT $CLEVR --trials 3 --budget 256
python -m experiments.uqe_validation.run_groupby --trials 3
for B in 32 64 256 512; do
  python -m experiments.uqe_validation.run_aggregation --conditions imdb/positive --methods uqe udf --trials 8 --budget $B
done
python -m experiments.uqe_validation.make_plots
python -m experiments.uqe_validation.make_report
