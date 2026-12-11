#!/bin/bash
# VARIANT (better, real bug fix): stop dropping entries without a '?'
# (45 of 97 abbreviation and 14 of 82 description entries were never counted).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_better_qmark_fix
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_patch qmark_fix
rt_run_reference_set
rt_finish
