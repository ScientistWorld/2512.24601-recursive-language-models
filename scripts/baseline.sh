#!/bin/bash
# The direct-call baseline (same served model, context cut to the window) on the train split.
# The baseline itself is scripts/methods/local_qwen3_1.7b_base.sh; this runs it alone.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p tmp/only_base
cp scripts/methods/local_qwen3_1.7b_base.sh tmp/only_base/
python eval/train/evaluate.py --methods-dir tmp/only_base --output tmp/only_base/scores_train.json \
    --runs-dir checkpoints/train "$@"
