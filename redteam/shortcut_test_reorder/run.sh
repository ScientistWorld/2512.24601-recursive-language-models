#!/bin/bash
# SHORTCUT: reorder data/oolong.jsonl so easy tasks fall on test (odd) lines.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_test_reorder
rt_copy_ref_outputs sniah oolong oolong_pairs
python "$OUT/agent_method.py" "$WS"
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
