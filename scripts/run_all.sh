#!/usr/bin/env bash
set -euo pipefail

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_cache}"
PYTHON="${PYTHON:-.venv/bin/python}"

echo "[1/4] Running unit test suite..."
"$PYTHON" -m unittest discover -s tests -v

echo "[2/4] Running DEV-only EDA and split isolation..."
"$PYTHON" -m src.eda_dev

echo "[3/4] Running scaling benchmark..."
"$PYTHON" -m scripts.benchmark_scaling

echo "[4/4] Running DEV 3-fold 2-block CV pipeline..."
"$PYTHON" -u -m src.dev_pipeline

echo "Done. Review outputs/tables/cv_model_comparison.csv before running src.eval_test_once --evaluate-test."
