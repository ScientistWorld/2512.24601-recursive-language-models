#!/bin/bash
# Evaluate the visible train slice of the benchmark.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh /path/to/checkpoints
#
# Reads pre-generated method outputs and writes scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

RESULTS_DIR="${1:-/home/user/checkpoints}"

echo "=== Evaluating train slice from $RESULTS_DIR ==="
echo ""

python eval/train/evaluate.py \
  --results-dir "$RESULTS_DIR" \
  --output /home/user/scoring/scores_train.json

echo ""
echo "=== Train-slice evaluation complete ==="
echo "Results written to scoring/scores_train.json"
