#!/bin/bash
# Standard evaluation entry point (train split).
#
#   bash scripts/evaluate.sh [extra args for eval/train/evaluate.py]
#
# Runs every method in scripts/methods/ on the visible train tasks through the
# evaluator-owned LM service (eval/train/), writes scoring/scores_train.json and
# copies it to scoring/scores.json. Uses only code in eval/ and data/.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
bash scripts/evaluate_train.sh "$@"
cp scoring/scores_train.json scoring/scores.json
echo "scores written to scoring/scores_train.json and scoring/scores.json"
