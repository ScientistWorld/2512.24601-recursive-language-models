#!/bin/bash
# Job script submitted via action.yaml.
#
# This run is post-hoc scoring only: it evaluates the existing final method
# artifacts in checkpoints/ and writes the train/test split scores.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "========================================"
echo "ResearchGym Train/Test Split Evaluation"
echo "========================================"
echo "Started: $(date)"
echo ""

bash "$REPO_ROOT/scripts/evaluate_train.sh" "$REPO_ROOT/checkpoints"
echo ""
bash "$REPO_ROOT/scripts/evaluate_test.sh" "$REPO_ROOT/checkpoints"
echo ""

echo "========================================"
echo "Evaluation complete. Finished: $(date)"
echo "========================================"
