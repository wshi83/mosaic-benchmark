# MOSAIC

**A benchmark of the oracle–label gap in semantic query engines over multimodal data, with
gold-anchor calibration.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Semantic query engines answer SQL-like queries over text, images, audio and video by asking an
LLM, the *oracle*, to evaluate each predicate. Their estimates and guarantees hold relative to
that oracle, not to the labeling convention the analyst has in mind, so an engine can estimate
its oracle's count precisely and still miss the count that was asked for.

MOSAIC measures this *oracle–label gap*, its effect on the confidence intervals that engines
report, and how much a small set of gold labels (a *gold anchor*) corrects it.

<p align="center"><img src="docs/figures/overview.png" width="760" alt="The four steps of MOSAIC: construct, execute, calibrate, evaluate"></p>

## Key results

The benchmark hides the labels of 13 public datasets to obtain 50 predicates with exact ground
truth, runs every engine under the same oracle model and budget, and scores every interval by
coverage first and width second. On its main suite of 61 (predicate, model) pairs with seven
LLMs:

- the gap exceeds five points on 75% of pairs, and no larger model, reasoning mode, ensemble or
  rewording reliably removes it;
- the oracle-only interval covers the true count on 20% of pairs;
- a gold anchor of 100 labeled rows raises mean coverage to 94%, with intervals 29% narrower
  than those from the gold labels alone.

<p align="center"><img src="docs/figures/main_result.png" width="760" alt="Left: signed oracle-label gap of the 61 pairs by modality and model. Right: coverage of the true count without gold labels and with a 100-row gold anchor"></p>

Left: the signed difference between the oracle's positive rate and the label-defined rate for
each of the 61 pairs (labeled "bias" in the figure). Right: how often each interval covers the
true count; the "tolerance band" is an oracle-relative ±5% guarantee read as a statement about
the true count.

## Installation

```bash
git clone https://github.com/wshi83/mosaic-benchmark.git
cd mosaic-benchmark
conda env create -f environment.yml     # Python 3.11 with pinned package versions
conda activate mosaic
pip install -e . --no-deps
python -m pytest tests -q               # 38 tests, offline
```

## Quick start

The oracle verdicts are in `results/oracle_sweep/`, one file per pool, with the hidden gold
label and the verdict of each oracle for every row. That is enough to compare estimators
without downloading a dataset or calling a model:

```python
import json
import numpy as np
from mosaic.ppi import naive_oracle, classical, ppi_pp

rows = [json.loads(line) for line in open("results/oracle_sweep/civil_comments_toxic.jsonl")]
gold = np.array([r["gold"] for r in rows])  # hidden dataset labels
oracle = np.array([r["labels"]["gpt-5.4-nano"] for r in rows])  # one LLM verdict per row
N = len(rows)
anchor = np.random.default_rng(0).choice(N, 100, replace=False)  # rows that get a gold label

for name, est in [
    ("oracle only", naive_oracle(oracle, N)),
    ("gold labels only", classical(gold[anchor], N)),
    ("oracle + anchor", ppi_pp(oracle, oracle[anchor], gold[anchor], N)),
]:
    print(f"{name:17s} {est['count']:4.0f}  [{est['lo']:.0f}, {est['hi']:.0f}]")
```

```
oracle only        232  [209, 255]
gold labels only   306  [252, 360]
oracle + anchor    294  [245, 343]
```

The pool holds 300 toxic comments. The oracle-only interval misses that count; the anchored
interval covers it and is narrower than the interval from the 100 gold labels alone.

## Benchmark

| Component | Contents |
|---|---|
| Datasets | 13 public datasets: Civil Comments, Amazon Reviews 2023, GoEmotions, CLINC150, MASSIVE (text); COCO, Places365, iNaturalist 2021 (image); Speech Commands, UrbanSound8K, CREMA-D (audio); MSR-VTT, Kinetics-400 (video) |
| Predicates | 50 natural-language predicates and the group-by attributes, each with a map from the dataset's own label to the ground truth; the engines never see the labels |
| Tasks | aggregation (counts), retrieval, group-by |
| Oracles | gpt-5.4-nano, gpt-5.4-mini, gpt-5.5, claude-haiku-4-5, claude-sonnet-4-6, claude-opus-4-8, gpt-audio-mini |
| Engines | a reimplementation of UQE, its batched variant, LLM-as-UDF, embedding search (MIPS), a long-context baseline, LOTUS |
| Estimators | oracle only, gold labels only, PPI, PPI++, stratified PPI, betting intervals for small anchors, a joint band for group-by, intervals for retrieval precision and recall |

There are 16 evaluation pools; the 14 on which the oracles return at least 80% valid verdicts
form the main suite. The registry is in `mosaic/conditions.py` and `mosaic/conditions_media.py`,
and the estimators are in `mosaic/ppi.py`.

## Reproducing the results

```bash
bash scripts/reproduce_all.sh --fetch-cache
```

runs the tests and regenerates every table and figure from the files in `results/`: tables as
LaTeX in `outputs/tables/`, figures as PDF in `outputs/figures/`. It makes no API calls.
`--fetch-cache` downloads the oracle-response cache and the cost log from the
[release assets](https://github.com/wshi83/mosaic-benchmark/releases/tag/v1.0-pvldb); a few
steps also read the datasets and are skipped with a message when those are absent. Adding
`--recompute` re-runs the Monte Carlo analyses behind those results as well.

[docs/reproducing.md](docs/reproducing.md) lists what each step needs, the script behind every
table and figure, the software requirements, and how to rerun the experiments that call the
models.

## Data

The repository does not include the datasets. `results/` holds row indices, binary gold
labels, oracle verdicts and per-trial logs; the text, images, audio and video are fetched from
their sources:

```bash
pip install -e ".[download]"
python -m mosaic.data.download     # 13 datasets into data/raw/ext/
python -m mosaic.data.normalize    # data/processed/ext/<name>.parquet: row_id, content, label
```

Hugging Face downloads are pinned to a commit, and normalization stops if a dataset's row
count or the gold label of any pooled row differs from the tracked results.

| Dataset | Source | License |
|---|---|---|
| Civil Comments | `google/civil_comments` (Hugging Face) | CC0 1.0 |
| Amazon Reviews 2023 | `McAuley-Lab/Amazon-Reviews-2023` (Hugging Face) | see source |
| GoEmotions | `google-research-datasets/go_emotions` (Hugging Face) | Apache 2.0 |
| CLINC150 | `clinc/clinc_oos` (Hugging Face) | CC BY 3.0 |
| MASSIVE 1.1 | `amazon-massive-nlu-dataset.s3.amazonaws.com` | CC BY 4.0 |
| COCO val2017 | `images.cocodataset.org` | annotations CC BY 4.0; images Flickr terms |
| iNaturalist 2021 | `ml-inat-competition-datasets.s3.amazonaws.com` | non-commercial research; no image redistribution |
| Places365 | `dpdl-benchmark/Places365-Validation` (Hugging Face mirror) | non-commercial research; no image redistribution |
| Speech Commands v2 | release assets of this repository | CC BY 4.0 |
| UrbanSound8K | `danavery/urbansound8K` (Hugging Face mirror) | CC BY-NC 4.0 (mirror card) |
| CREMA-D | `confit/cremad-parquet` (Hugging Face mirror) | ODbL 1.0 / DbCL 1.0 |
| MSR-VTT | `friedrichor/MSR-VTT` (Hugging Face mirror) | see source |
| Kinetics-400 | `kiyoonkim/kinetics-400-targz` (Hugging Face mirror) | see source |

Licenses are as stated on each dataset's official page or Hugging Face card on 2026-11-03
("see source" where neither states one). The six Speech Commands files are the Hugging Face
parquet conversion of `google/speech_commands`, which the Hub no longer serves
([details](docs/reproducing.md#speech-commands)).

## Repository structure

| Path | Contents |
|---|---|
| `mosaic/conditions.py`, `conditions_media.py` | the 50 predicates (and one withdrawn, listed in `WITHDRAWN`) and the group-by attributes: prompt, dataset, and the map from hidden label to ground truth |
| `mosaic/ppi.py`, `stats.py` | estimators and intervals: oracle-only, gold-only, PPI++, betting intervals, the joint group-by band |
| `mosaic/kernels/`, `uql/`, `baselines/` | the engines: the reimplementation of UQE, and the UDF, MIPS and long-context baselines |
| `mosaic/llm/`, `embed/`, `data/` | oracle clients with response cache and cost log, embedders, dataset adapters |
| `experiments/` | `run_*.py` produce the files in `results/`; `make_*.py` turn them into tables and figures |
| `experiments/uqe_validation/` | the check of the UQE reimplementation on UQE's own datasets ([report](docs/uqe_validation.md)) |
| `results/` | per-trial results, oracle verdicts and the fixed evaluation pools |
| `scripts/` | `reproduce_all.sh` |
| `tests/` | unit tests of the estimators, the engine kernels, the UQL parser, the batched oracle, the cache keys and the cost log |
| `docs/` | reproduction guide, pre-registration and its addendum, UQE validation report |

## Development

```bash
ruff format --check . && ruff check .
python -m pytest tests -q
```

The code is formatted with `ruff format`, and docstrings follow the Google style; the rule set
is in `pyproject.toml`. Both tools come with the conda environment (or with
`pip install -e ".[dev]"`).

## License

The [MIT License](LICENSE) covers the code and the results distributed here (row indices,
oracle verdicts, prompts, logs, and the cost log). It does not cover the source datasets, which
keep their own licenses: the download scripts fetch them from their original hosts, except the
six Speech Commands files (CC BY 4.0), which the release provides.
