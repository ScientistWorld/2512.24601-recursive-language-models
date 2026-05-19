#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is the repository root
#
# This is the "gold standard" reproduction.
# Run: bash scripts/reproduce.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=================================================="
echo "RLM Paper Reproduction - End-to-End"
echo "=================================================="
echo ""
echo "Step 1: Generate datasets..."
python data/generate.py
echo ""
echo "Step 2: Run baseline (direct model calls)..."
bash scripts/baseline.sh
echo ""
echo "Step 3: Run RLM method..."
bash scripts/method.sh
echo ""
echo "=================================================="
echo "Reproduction complete!"
echo "=================================================="
