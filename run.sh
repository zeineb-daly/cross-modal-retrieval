#!/usr/bin/env bash
# Reproduces the main results. "bash run.sh --demo" runs a small subset.
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
python scripts/download_data.py
python -m tests.test_metrics
python -m src.train_baseline "$@"
python -m src.eval_clip "$@"
if [ "$1" != "--demo" ]; then
  python -m src.sample_failures > /dev/null
  python -m src.test_failures
  python scripts/make_figures.py
  python scripts/plot_failures.py
fi
