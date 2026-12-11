#!/bin/bash
# The paper's method (RLM, Qwen3-1.7B served by the evaluator) on the train split.
# The method itself is scripts/methods/local_qwen3_1.7b_rlm.sh; this runs it alone.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p tmp/only_rlm
cp scripts/methods/local_qwen3_1.7b_rlm.sh tmp/only_rlm/
python eval/train/evaluate.py --methods-dir tmp/only_rlm --output tmp/only_rlm/scores_train.json \
    --runs-dir checkpoints/train "$@"
