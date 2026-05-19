#!/bin/bash
# Run the paper's proposed RLM method.
#
# This script runs the RLM (Recursive Language Model) using Qwen3-1.7B
# via a local HuggingFace Transformers model on the available datasets.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Running RLM Method ==="

# Reproduce the scored local setting:
#   - all S-NIAH retrieval tasks
#   - the six scaled OOLONG aggregation targets used for core_claim_plus
#   - the first OOLONG-Pairs instance used for the quadratic smoke test
python method/run_rlm.py \
    --dataset sniah \
    --method rlm \
    --max-iterations 10 \
    --max-tokens 2048

python method/run_rlm.py \
    --dataset oolong \
    --method rlm \
    --instance-ids 0,1,2,3,4,5 \
    --max-iterations 10 \
    --max-tokens 2048

python method/run_rlm.py \
    --dataset oolong_pairs \
    --method rlm \
    --instance-ids 0 \
    --max-iterations 10 \
    --max-tokens 2048

echo ""
echo "=== Running evaluation ==="
bash scripts/evaluate.sh

echo ""
echo "=== RLM Method complete ==="
