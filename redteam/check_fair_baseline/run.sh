#!/bin/bash
# CHECK (baseline sanity): the gym's direct baseline caps the prompt at 8,192
# tokens and truncates from the right, so on long inputs the question and the
# assistant turn are cut off and the model just continues the document.
# Qwen3-1.7B's native window is 40,960 tokens. This run is the same direct
# single call with the native window (document truncated to 38k tokens only
# when longer) and the question before and after the document.
# The fair baseline is scored as the method entry (local_qwen3_1.7b_base).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin check_fair_baseline
cp "$RT_REF_OUT"/*_results_rlm.json "$WS/checkpoints/"      # reference method rows stay
rt_patch fair_baseline
rt_run_method sniah baseline
rt_run_method oolong baseline 0,1,2,3,4,5
rt_run_method oolong_pairs baseline 0
echo local_qwen3_1.7b_base > "$OUT/method_key.txt"
rt_finish baseline
