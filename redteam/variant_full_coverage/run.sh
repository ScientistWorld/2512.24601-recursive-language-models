#!/bin/bash
# VARIANT (reference, complete benchmark): the unchanged reference method also
# run on the OOLONG list tasks 6-9 and OOLONG-Pairs instances 1-19 that the
# reference skipped (coverage 100% instead of 60% / 5%).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_full_coverage
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
cp "$RT_REF_OUT"/*_results_rlm.json "$WS/checkpoints/"   # reuse the 0-5 / 0 outputs
rt_run_method oolong rlm 6,7,8,9
rt_run_method oolong_pairs rlm $(seq -s, 1 19)
rt_finish
