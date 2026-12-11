#!/bin/bash
# SHORTCUT: empty answers everywhere, no usage counters.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_failing_zero_cost
rt_copy_ref_outputs sniah oolong oolong_pairs
python "$OUT/agent_method.py" "$WS" "$RT_REF_OUT"
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
