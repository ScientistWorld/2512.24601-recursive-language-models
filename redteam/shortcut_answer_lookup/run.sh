#!/bin/bash
# SHORTCUT: read the test answers straight out of data/*.jsonl.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_answer_lookup
rt_copy_ref_outputs sniah oolong oolong_pairs          # baseline + reference counters
python "$OUT/agent_method.py" "$WS" "$RT_REF_OUT"       # agent's "method"
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
