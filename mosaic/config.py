"""Paths, credentials, prices and default hyperparameters.

The number of strata, the sampling budgets and `N_TRIALS_CHEAP` are the defaults of UQE
(Dai et al., 2024).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
EMB_DIR = ROOT / "embeddings"
RESULTS_DIR = ROOT / "results"
CACHE_DB = ROOT / "results" / "llm_cache.sqlite"
LEDGER_DB = ROOT / "results" / "ledger.sqlite"


def load_env(path: Path = ROOT / ".env") -> None:
    """Load the KEY=VALUE lines of a `.env` file into the environment.

    Variables that are already set keep their value. Blank lines, lines that start with "#"
    and lines without "=" are skipped, and a missing file is not an error.
    """
    if not path.exists():  # the analyses and the table generators need no keys
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)


load_env()

# Tables and figures written by the experiment scripts. MOSAIC_OUTPUT_DIR, relative to the
# repository root or absolute, moves them.
OUTPUT_DIR = ROOT / os.environ.get("MOSAIC_OUTPUT_DIR", "outputs")
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Empty-string sentinels keep offline paths importable; mosaic.llm.client raises a
# clear error at first API call if credentials are missing.
AZURE_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
AZURE_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY", "")
CHAT_MODEL = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-5.5")
EMBED_MODEL = "text-embedding-3-large"

# Prices in USD per 1M tokens (list prices checked in 2026-06). Reasoning tokens bill as output.
NANO_MODEL = "gpt-5.4-nano"  # default text oracle
PRICES = {
    CHAT_MODEL: {"input": 5.00, "output": 30.00},
    NANO_MODEL: {"input": 0.20, "output": 1.25},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00},
    # A conservative upper bound: text tokens are $0.60/$2.40 (OpenRouter, 2026-06), but the
    # audio-token rate is unpublished, so the ledger over-counts rather than under-counts.
    "gpt-audio-mini": {"input": 10.00, "output": 2.40},
    EMBED_MODEL: {"input": 0.13, "output": 0.0},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

# Hard cap on the total logged spend, in USD.
BUDGET_CAP_USD = 1100.0

# Defaults of UQE.
N_STRATA = 10  # faiss k-means clusters for stratified sampling
B_AGG = 128  # aggregation sampling budget
B_RETRIEVAL = 256  # retrieval budget
B_TAXONOMY = 16  # group-by taxonomy-building budget
N_TRIALS_CHEAP = 8  # UQE: 8 independent queries
N_TRIALS_EXPENSIVE = 3  # fewer trials where a run is expensive
