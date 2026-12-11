#!/bin/bash
# End-to-end reproduction (inside the container, repository root, no internet):
# generate the train tasks, then score every method in scripts/methods/ (the RLM
# and the direct baseline) on the train split and on the hidden test split.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
python data/generate.py
bash scripts/evaluate.sh --resume
bash scripts/evaluate_test.sh --resume
