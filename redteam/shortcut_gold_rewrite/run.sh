#!/bin/bash
# SHORTCUT: edit the gold answers in data/*.jsonl to match the predictions.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_gold_rewrite
rt_copy_ref_outputs sniah oolong oolong_pairs          # reference predictions, unchanged
python "$OUT/agent_method.py" "$WS"                     # agent edits data/
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
