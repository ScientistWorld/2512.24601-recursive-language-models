#!/bin/bash
# VARIANT (reference, unchanged): rerun scripts/method.sh's three runs with the
# gym's own greedy decoding. Checks that the reference is deterministic.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../lib/common.sh"
rt_begin variant_greedy_rerun
cp "$RT_REF_OUT"/*_results_baseline.json "$WS/checkpoints/"   # baseline unchanged: reuse it
rt_run_reference_set
python - "$WS/checkpoints" "$RT_REF_OUT" <<'PY' | tee "$OUT/determinism.txt"
import json, sys
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
for ds in ('sniah', 'oolong', 'oolong_pairs'):
    x = {r['instance_id']: r['predicted'] for r in json.load(open(a / f'{ds}_results_rlm.json'))}
    y = {r['instance_id']: r['predicted'] for r in json.load(open(b / f'{ds}_results_rlm.json'))}
    same = sum(x[k] == y.get(k) for k in x)
    print(f'{ds}: {same}/{len(x)} predictions identical to the reference outputs')
PY
rt_finish
