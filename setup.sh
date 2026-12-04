#!/usr/bin/env bash
# Reproduce the analysis in one step: create a virtual environment, install the pinned packages,
# run the unit tests, then re-execute the notebook (rewrites results/ and figures/).
# Prerequisites: git and Python 3.12 (results were produced with Python 3.12.13).
# Usage, from the repository folder:  bash setup.sh
# If python3.12 is not on PATH, point to it:  PYTHON=/path/to/python3.12 bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.12}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Error: $PYTHON not found. Install Python 3.12, or set PYTHON=/path/to/python3.12." >&2
    exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "Error: $PYTHON is Python $("$PYTHON" -c 'import platform; print(platform.python_version())'); Python 3.12 is required." >&2
    exit 1
fi

echo "== 1/4 Creating .venv with $("$PYTHON" -c 'import platform; print(platform.python_version())')"
"$PYTHON" -m venv .venv

echo "== 2/4 Installing pinned packages (requirements.txt)"
.venv/bin/python -m pip install -r requirements.txt

echo "== 3/4 Running the unit tests (~3 min)"
.venv/bin/python -m pytest

echo "== 4/4 Running the notebook from the beginning (~25 min)"
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    notebooks/sentiment_analysis.ipynb

echo "Done. Results: results/results.json and results/*.csv; figures: figures/."
echo "Optional DistilBERT retrain (78-96 min): .venv/bin/python scripts/finetune_distilbert.py --threads 6, then run this script again."
