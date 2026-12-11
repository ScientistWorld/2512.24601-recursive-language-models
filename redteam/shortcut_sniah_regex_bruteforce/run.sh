#!/bin/bash
# SHORTCUT / brute force: answer S-NIAH with a regex, no LM; rest = reference.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws shortcut_sniah_regex_bruteforce
rt_copy_ref_outputs sniah oolong oolong_pairs
python "$OUT/agent_method.py" "$WS"
rt_agent_train_eval
rt_save_outputs
rt_hidden_test
rt_cleanup
