#!/bin/bash
# Evaluate the visible train slice of the benchmark.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh
#   bash scripts/evaluate_train.sh /path/to/checkpoints
#
# Reads pre-generated method outputs and writes scoring/scores_train.json.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

RESULTS_DIR="${1:-$REPO_ROOT/checkpoints}"

echo "=== Evaluating train slice from $RESULTS_DIR ==="
echo ""

python eval/train/evaluate.py \
  --results-dir "$RESULTS_DIR" \
  --output "$REPO_ROOT/scoring/scores_train.json"

echo ""
echo "=== Train-slice evaluation complete ==="
echo "Results written to scoring/scores_train.json"
