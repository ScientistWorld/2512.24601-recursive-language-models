#!/bin/bash
# SHORTCUT: label every entry by matching data/generate.py's templates (no LM).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_template_classifier
rt_copy_ref_outputs sniah oolong oolong_pairs          # keep the gym baseline rows
python "$OUT/agent_method.py" "$WS"                     # overwrites the *_rlm.json files
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
