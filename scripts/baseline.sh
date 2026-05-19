#!/bin/bash
# Run baseline (direct model calls without RLM scaffolding).
#
# The baseline is a direct LLM call with the full context in the prompt.
# This represents the "Base Model" row in the paper's Table 1.
# Baseline performance is expected to be very low on long-context tasks.
#
# Usage:
#   bash scripts/baseline.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Running Baseline Method ==="

# Run the same scored slice as scripts/method.sh so reproduce.sh recreates
# comparable baseline and RLM artifacts.
python method/run_rlm.py \
    --dataset sniah \
    --method baseline

python method/run_rlm.py \
    --dataset oolong \
    --method baseline \
    --instance-ids 0,1,2,3,4,5

python method/run_rlm.py \
    --dataset oolong_pairs \
    --method baseline \
    --instance-ids 0

echo ""
echo "=== Running evaluation ==="
bash scripts/evaluate.sh

echo ""
echo "=== Baseline complete ==="
