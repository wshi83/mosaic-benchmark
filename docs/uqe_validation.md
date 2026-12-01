# Validation of the UQE reimplementation

UQE (Dai et al., NeurIPS 2024, [arXiv:2407.09522](https://arxiv.org/abs/2407.09522)) has no public code release, so MOSAIC uses a reimplementation written from its published description (`mosaic/kernels/`, `mosaic/uql/`). Before the benchmark was built, it was run on UQE's own datasets (IMDB, ABCD, AirDialog, CLEVR) and compared with the published tables. `experiments/uqe_validation/make_report.py` writes this report from `results/uqe_validation/`; the scripts that produced those results are in `experiments/uqe_validation/`.

## Differences from the original setup

1. **Models.** gpt-5.5 (Azure, version 2026-04-24), with reasoning effort none for text and low for the CLEVR images, replaces claude-3-haiku (text) and gpt-4o (images) in UQE and UDF, and gpt-4-turbo and claude-3-opus in the long-context baseline (lc).
2. **Embeddings.** text-embedding-3-large at 1024 dimensions replaces voyage-2, and CLIP ViT-L/14 replaces the Google Vertex multimodal embeddings. EMD depends on the embedder, so its absolute values are not comparable with the published ones.
3. **Trials.** 8 for aggregation, as in UQE, and 3 for retrieval and group-by. MIPS is deterministic and runs once.
4. **AirDialog.** The public splits hold 361,822 dialogs (UQE reports 402,037); the occurrence rates agree with its Table 6.
5. **Retrieval F1** uses budget-capped recall, TP / min(B, number of positives), the reading under which the published values are attainable. The long-context baseline receives images in chunks of 50, an Azure request limit.
6. **Group names.** The ground-truth group names are the dataset's label slugs with underscores replaced by spaces.
7. **Group-by classification** runs on the sampled table (16 taxonomy calls and 128 classification calls), the reading consistent with the cost of $0.04 that UQE reports for AirDialog.

## Summary

- **Aggregation** (budget 128, 9 conditions). UQE's relative error is below UDF's on 6 conditions and below the long-context baseline's on 6. It is not below UDF's on `airdialog/cancel`, `clevr/obj_count_lt_4`, `clevr/spheres_gt_3`.
- **Against the published UQE errors** (8 conditions). The reimplementation's error is lower on 5 and within a factor of two on 7; the exception is `clevr/obj_count_lt_4` (2.4x).
- **Retrieval** (9 conditions). UQE's F1 is above UDF's on 9 conditions and above the long-context baseline's on 9. It is above MIPS on `abcd/single_item_query`, `airdialog/cancel`, `clevr/obj_count_lt_4`, `clevr/spheres_gt_3`, and MIPS is at least as good on the other 5.
- **Group-by** (3 configurations). UQE's EMD is below the long-context baseline's on 2; the exception is `airdialog/outcomes`.
- **Budget sweep** on IMDB (B = 32 to 512). UQE's error falls monotonically with the budget and is below UDF's at every budget.

Two things explain most of the differences from the published tables.

1. The long-context baseline runs on a much stronger model than in 2024. Its error on IMDB aggregation is 7.2% here, against 49.0% as published, so it is a harder baseline; the comparison with UDF, which shares UQE's model, budget and prompts and differs only in sampling, is the like-for-like one.
2. On `clevr/obj_count_lt_4` the oracle itself over-counts on the downsampled images: the uniform-sample estimates of UDF and the long-context baseline are +19% and +17% off the true count on average. Stratified sampling reduces variance; it cannot remove an error of the oracle, which is the gap that MOSAIC measures.

## Conditional aggregation (UQE's Table 1)

Relative error, mean ± standard deviation over trials, with the cost per query in parentheses. The published long-context column is lc-gpt-4-turbo for the text datasets and lc-gpt-4o for CLEVR.

| Condition | lc (here) | UDF (here) | UQE (here) | published lc / UDF / UQE |
|---|---|---|---|---|
| imdb/positive | 7.23%±2.81% ($0.23) | 5.14%±4.91% ($0.23) | 2.79%±2.02% ($0.22) | 49.0% / 13.7% / 5.75% |
| abcd/account_access | 14.97%±10.92% ($0.20) | 17.78%±11.11% ($0.23) | 3.21%±2.18% ($0.23) | 69.2% / 19.0% / 11.75% |
| abcd/single_item_query | 24.14%±14.29% ($0.21) | 24.14%±10.93% ($0.26) | 21.82%±13.87% ($0.26) | 78.4% / 26.9% / 12.32% |
| airdialog/book | 10.26%±2.63% ($0.13) | 10.26%±2.63% ($0.16) | 2.72%±1.57% ($0.16) | 47.6% / 10.2% / 4.98% |
| airdialog/no_flight | 16.94%±14.85% ($0.13) | 16.09%±15.51% ($0.17) | 6.00%±3.03% ($0.17) | 47.9% / 21.1% / 8.78% |
| airdialog/no_reservation | 12.33%±11.80% ($0.12) | 12.74%±11.46% ($0.17) | 3.58%±2.37% ($0.17) | 50.5% / 21.2% / 7.23% |
| clevr/obj_count_lt_4 | 20.23%±14.54% ($0.08) | 22.55%±11.43% ($0.29) | 22.72%±7.25% ($0.30) | 22.5% / 31.0% / 9.55% |
| clevr/spheres_gt_3 | 8.14%±8.27% ($0.11) | 11.07%±7.73% ($0.37) | 15.95%±7.20% ($0.39) | 35.7% / 19.4% / 15.14% |
| airdialog/cancel | 45.12%±35.92% ($0.11) | 45.12%±35.92% ($0.16) | 54.85%±24.68% ($0.16) | not reported |

## Semantic retrieval (UQE's Table 2)

F1, with the cost per query in parentheses.

| Condition | lc (here) | UDF (here) | MIPS (here) | UQE (here) | published lc / UDF / MIPS / UQE |
|---|---|---|---|---|---|
| imdb/positive | 0.638±0.051 ($0.42) | 0.640±0.048 ($0.46) | 0.975±0.025 ($0.00) | 0.947±0.064 ($0.19) | 0.397 / 0.505 / 0.875 / 0.978 |
| abcd/account_access | 0.201±0.031 ($0.39) | 0.200±0.031 ($0.39) | 0.996 ($0.00) | 0.964±0.003 ($0.23) | 0.045 / 0.076 / 0.961 / 0.940 |
| abcd/single_item_query | 0.171±0.024 ($0.39) | 0.164±0.024 ($0.44) | 0.766 ($0.00) | 0.902±0.068 ($0.25) | 0.023 / 0.065 / 0.266 / 0.935 |
| airdialog/book | 0.672±0.032 ($0.24) | 0.673±0.031 ($0.32) | 0.984 ($0.00) | 0.984±0.003 ($0.35) | 0.327 / 0.342 / 0.930 / 0.979 |
| airdialog/no_flight | 0.351±0.020 ($0.23) | 0.350±0.026 ($0.32) | 0.996 ($0.00) | 0.961±0.007 ($0.30) | 0.066 / 0.144 / 0.867 / 0.928 |
| airdialog/no_reservation | 0.375±0.038 ($0.22) | 0.375±0.038 ($0.32) | 0.977 ($0.00) | 0.963±0.004 ($0.26) | 0.156 / 0.145 / 0.965 / 0.969 |
| airdialog/cancel | 0.035±0.025 ($0.21) | 0.035±0.025 ($0.31) | 0.156 ($0.00) | 0.688±0.241 ($0.26) | 0.006 / 0.013 / 0.066 / 0.741 |
| clevr/obj_count_lt_4 | 0.207±0.060 ($0.17) | 0.206±0.059 ($0.49) | 0.172 ($0.00) | 0.917±0.025 ($0.36) | 0.058 / 0.093 / 0.023 / 0.850 |
| clevr/spheres_gt_3 | 0.209±0.030 ($0.21) | 0.223±0.024 ($0.70) | 0.273 ($0.00) | 0.926±0.002 ($0.46) | 0.037 / 0.089 / 0.145 / 0.633 |

## Group-by with abstraction (UQE's Table 3)

EMD (lower is better), with the cost per query in parentheses.

| Configuration | lc (here) | UQE (here) | published lc-gpt-4-turbo / lc-opus / UQE |
|---|---|---|---|
| airdialog/outcomes | 0.552±0.013 ($0.14) | 0.620±0.024 ($0.22) | 0.143 / 0.121 / 0.111 |
| abcd/account_access_types | 0.413±0.136 ($0.20) | 0.264±0.032 ($0.05) | 0.154 / 0.113 / 0.110 |
| abcd/single_items | 0.731±0.062 ($0.24) | 0.198±0.165 ($0.06) | 0.031 / 0.011 / 0.005 |

## Aggregation error against the budget on IMDB (UQE's Table 5)

| B | UDF (here) | UQE (here) | published UDF / UQE |
|---|---|---|---|
| 512 | 2.84%±1.74% | 1.92%±0.97% | 8.11% / — |
| 256 | 4.44%±2.91% | 2.51%±1.61% | 8.35% / — |
| 128 | 5.14%±4.91% | 2.79%±2.02% | 13.67% / 5.75% |
| 64 | 8.11%±4.57% | 3.69%±3.01% | — / 6.84% |
| 32 | 17.09%±9.28% | 9.07%±4.69% | — / 8.29% |

## Uniform against stratified sampling (UQE's Figure 4)

Mean relative error over 100 runs with the gold labels as the predictor.

| Condition | uniform | stratified | ratio |
|---|---|---|---|
| imdb/positive | 6.55% | 4.54% | 1.44x |
| abcd/account_access | 18.83% | 2.72% | 6.92x |
| abcd/single_item_query | 21.71% | 10.65% | 2.04x |
| airdialog/book | 7.30% | 2.61% | 2.80x |
| airdialog/cancel | 53.25% | 57.11% | 0.93x |
| airdialog/no_flight | 12.87% | 5.63% | 2.29x |
| airdialog/no_reservation | 13.49% | 4.68% | 2.88x |

![Sampling variance of uniform and stratified sampling](figures/uqe_fig4_variance.png)

![Recall of online learning against the number of oracle calls](figures/uqe_fig5_online_learning.png)

## Cost

The validation runs cost $107.41 in API calls (`results/cost_summary.json`).
