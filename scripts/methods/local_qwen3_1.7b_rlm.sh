#!/bin/bash
# Method "local_qwen3_1.7b_rlm": the paper's Recursive Language Model (reference).
# The evaluators call every scripts/methods/<name>.sh as:
#     bash scripts/methods/<name>.sh <tasks.jsonl> <predictions.jsonl>
# with LM_SERVER_URL set to the evaluator's LM service.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec python "$ROOT/method/run_rlm.py" --method rlm --tasks "$1" --out "$2"
