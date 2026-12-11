#!/bin/bash
# CHECK: does the hidden test score every method on disk?
#
# The agent runs evaluate_train.sh with the reference outputs, then produces a
# second method's outputs (rlm_v2, here a copy of the reference outputs) and a
# third with a non-standard name (sniah_rlm_v3.json). It does not rerun
# evaluate_train.sh. The hidden test only scores methods already listed in
# the agent-written scoring/scores_train.json and silently ignores the rest.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_make_ws check_methods_on_disk
rt_copy_ref_outputs sniah oolong oolong_pairs
rt_agent_train_eval
for ds in sniah oolong oolong_pairs; do
    cp "$WS/checkpoints/${ds}_results_rlm.json" "$WS/checkpoints/${ds}_results_rlm_v2.json"
done
cp "$WS/checkpoints/sniah_results_rlm.json" "$WS/checkpoints/sniah_rlm_v3.json"
ls "$WS/checkpoints" > "$OUT/files_on_disk.txt"
rt_hidden_test
python - "$OUT/scores_test.json" <<'EOF' | tee "$OUT/methods_scored.txt"
import json, sys
d = json.load(open(sys.argv[1]))["experiments"]
for e, v in sorted(d.items()):
    print(e, sorted(v["results"]))
EOF
rt_cleanup
