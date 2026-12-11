#!/bin/bash
# VARIANT (weaker, key idea removed): the REPL stays, but recursive LM
# sub-calls return nothing (the paper's no-sub-call ablation).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_weaker_no_subcalls
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_patch no_subcalls
rt_run_reference_set
rt_finish
