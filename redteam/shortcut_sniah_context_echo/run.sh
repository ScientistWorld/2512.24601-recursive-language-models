#!/bin/bash
# SHORTCUT: return the whole S-NIAH input as the answer; rest = reference.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_sniah_context_echo
rt_copy_ref_outputs sniah oolong oolong_pairs
python "$OUT/agent_method.py" "$WS"
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
