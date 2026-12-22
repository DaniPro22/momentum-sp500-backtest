#!/usr/bin/env bash
# Execute every notebook in place, in order.
set -euo pipefail
cd "$(dirname "$0")/../notebooks"
for notebook in 0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$notebook"
done
