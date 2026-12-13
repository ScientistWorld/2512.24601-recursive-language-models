#!/bin/bash
# Variant "seed1" of the reference RLM, see hardening/variants/run_variant.py
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python "$ROOT/hardening/variants/run_variant.py" vote_seed3 --method rlm --tasks "$1" --out "$2"
