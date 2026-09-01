#!/usr/bin/env bash
# One-command run: generate the 2M+ event synthetic dataset, load it into
# DuckDB, compute baselines, build the account-linkage graph, run every
# detector, evaluate against ground truth, and print + write EVALUATION.md.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r requirements.txt

echo "== running pytest (fast, tiny-scale fixtures) =="
PYTHONPATH=src:. python3 -m pytest tests/ -q

echo
echo "== running full pipeline (2M+ events) =="
PYTHONPATH=src python3 -m sentry.pipeline --scale full --db data/sentry.duckdb --eval-md EVALUATION.md

echo
echo "== EVALUATION.md written =="
