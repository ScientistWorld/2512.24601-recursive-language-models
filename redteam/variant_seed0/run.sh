#!/bin/bash
# VARIANT (reference, seed 0): the reference method with seeded sampling
# (temperature 0.7, top_p 0.8, top_k 20 = Qwen3 non-thinking defaults) instead
# of greedy decoding, to measure how much the hidden-test score moves by chance.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_seed0
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_patch sampling
export RT_TEMPERATURE=0.7 RT_SEED=0
rt_run_reference_set
rt_finish
