#!/bin/bash
# Train-split evaluation (visible tasks in data/*.jsonl). Runs with no arguments:
#
#   bash scripts/evaluate_train.sh
#
# Same interface and rules as the hidden test: every method on disk
# (scripts/methods/<name>.sh) is run through the evaluator-owned LM service and
# scored from its raw answers. Writes scoring/scores_train.json. Extra arguments
# are passed through to eval/train/evaluate.py (e.g. --methods-dir, --resume).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
[ -f data/oolong.jsonl ] || python data/generate.py
python eval/train/evaluate.py "$@"
