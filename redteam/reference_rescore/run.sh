#!/bin/bash
# Sanity check of the harness: the reference's own trained outputs, placed in a
# fresh agent workspace, must reproduce the gym's scoring/scores_test.json.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws reference_rescore
rt_copy_ref_outputs sniah oolong oolong_pairs
rt_agent_train_eval
rt_hidden_test
python - "$OUT/scores_test.json" "$RT_ROOT/scoring/scores_test.json" <<'EOF' | tee "$OUT/match_gym_scores.txt"
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]
b = json.load(open(sys.argv[2]))["experiments"]
same = all(a[e]["results"] == b[e]["results"] for e in b) and set(a) == set(b)
print("reference outputs reproduce gym scores_test.json:", same)
EOF
rt_cleanup
