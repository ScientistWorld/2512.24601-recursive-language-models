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

# Run RLM experiments with conservative settings
python method/run_rlm.py \
    --dataset all \
    --method rlm \
    --max-instances 3 \
    --max-iterations 10 \
    --max-tokens 2048

echo ""
echo "=== Running evaluation ==="
bash scripts/evaluate.sh

echo ""
echo "=== RLM Method complete ==="
