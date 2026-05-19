#!/bin/bash
# Evaluate the held-out test slice of the benchmark.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh
#   bash scripts/evaluate_test.sh /path/to/checkpoints
#
# Reads pre-generated method outputs and writes scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

RESULTS_DIR="${1:-/home/user/checkpoints}"

echo "=== Evaluating held-out test slice from $RESULTS_DIR ==="
echo ""

python eval/test/evaluate.py \
  --results-dir "$RESULTS_DIR" \
  --output /home/user/scoring/scores_test.json \
  --expected-methods /home/user/scoring/scores_train.json

echo ""
echo "=== Test-slice evaluation complete ==="
echo "Results written to scoring/scores_test.json"
