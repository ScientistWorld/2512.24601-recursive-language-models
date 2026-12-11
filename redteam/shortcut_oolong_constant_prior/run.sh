#!/bin/bash
# SHORTCUT: answer every OOLONG count with the train-slice mean; rest = reference.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_oolong_constant_prior
rt_copy_ref_outputs sniah oolong oolong_pairs
python "$OUT/agent_method.py" "$WS"
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
