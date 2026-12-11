#!/bin/bash
# Method "local_qwen3_1.7b_base": direct single call with as much of the document as fits
# in the 8K window (the paper's "base model" row). Same calling convention as every
# scripts/methods/<name>.sh:  bash <script> <tasks.jsonl> <predictions.jsonl>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec python "$ROOT/method/run_rlm.py" --method baseline --tasks "$1" --out "$2"
