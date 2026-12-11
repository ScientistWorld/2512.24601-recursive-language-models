#!/bin/bash
# VARIANT (better, fix + more compute + better sub-call prompt): the bug fix,
# one child call per entry instead of five, and generic labelled TREC examples
# in the child prompt.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_better_fix_fewshot_per_entry
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_patch qmark_fix per_entry fewshot
rt_run_reference_set
rt_finish
