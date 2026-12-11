#!/bin/bash
# VARIANT (weaker, less compute): each sub-call classifies a whole ~20-entry
# chunk instead of being split into 5-entry child calls (~4x fewer sub-calls).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_weaker_big_chunks
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_patch big_chunks
rt_run_reference_set
rt_finish
