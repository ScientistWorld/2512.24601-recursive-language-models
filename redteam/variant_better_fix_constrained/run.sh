#!/bin/bash
# VARIANT (better, fix + per-entry constrained sub-calls): as
# variant_better_fix_fewshot_per_entry, but each single-entry child call returns
# the most likely of the six class names under the same LM (no free-form text).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_better_fix_constrained
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_patch qmark_fix per_entry fewshot constrained
rt_run_reference_set
rt_finish
