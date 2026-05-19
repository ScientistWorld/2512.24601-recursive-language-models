#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"sniah_retrieval": {"rlm_local": {"accuracy": 20.0}, "base_local": {"accuracy": 5.0}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   bash scripts/evaluate.sh                                    # evaluate with defaults
#   bash scripts/evaluate.sh /path/to/checkpoints/               # specify results dir
#
# Called from run.sh after experiments, or independently.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

# Default: use checkpoints/ directory
RESULTS_DIR="${1:-$REPO_ROOT/checkpoints}"

echo "=== Evaluating results from $RESULTS_DIR ==="
echo ""

# Run the evaluation driver
python eval/evaluate.py --results-dir "$RESULTS_DIR"

echo ""
echo "=== Evaluation complete ==="
echo "Results written to scoring/scores.json"
