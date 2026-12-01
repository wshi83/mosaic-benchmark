"""Experiment scripts: run_*.py write results/, make_*.py write tables and figures."""

from mosaic import config

config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
