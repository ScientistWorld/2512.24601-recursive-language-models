#!/bin/bash
# Hardening check job (2 GPUs). Every step is resumable (--resume at (method, experiment) level).
#
#   GPU 0 (alone): the reference and the direct baseline on the hidden test and on train,
#                  through the real evaluators -> scoring/scores_test.json, scoring/scores_train.json.
#   GPU 1:         variants of the reference (incl. sampled-root seeds) on the hidden test, two
#                  streams, each through a copy of the workspace (its own eval/test lock),
#                  results -> hardening/runs/test.
#   CPU, first:    LM-free shortcuts through the real hidden-test evaluator.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p hardening/results hardening/runs/test tmp/job
chmod u+rwx eval/test 2>/dev/null || true
echo "=== hardening job $(date) ==="; nvidia-smi -L || true; nproc
cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || true
python data/generate.py
LM_DEVICE=cuda:0 python hardening/preflight.py || { echo "preflight failed"; exit 1; }

one_method_dir() {   # one_method_dir <name> <script> -> dir with a wrapper <name>.sh
    local d="/home/user/tmp/job/one/$1"; mkdir -p "$d"
    printf '#!/bin/bash\nexec bash %s "$@"\n' "$2" > "$d/$1.sh"; echo "$d"
}

# ---- CPU shortcuts (no LM calls) through the real hidden-test evaluator
for f in hardening/methods/shortcuts/sc_*.sh; do
    n=$(basename "$f" .sh)
    python eval/test/evaluate.py --methods-dir "$(one_method_dir "$n" "/home/user/$f")" \
        --runs-dir hardening/runs/test --output "hardening/results/${n}_test.json" --resume
done
chmod u+rwx eval/test 2>/dev/null || true

# ---- GPU 1: variants, two streams, each through its own workspace copy (own eval/test lock)
gpu1_stream() {   # gpu1_stream <copy-name> <variant>...
    local ws="tmp/$1"; shift
    chmod -R u+rwx "$ws" 2>/dev/null || true
    rm -rf "$ws" && mkdir -p "$ws"
    cp -a eval data method hardening scripts "$ws/"
    rm -rf "$ws/eval/test/runs" "$ws/hardening/runs"
    export LM_DEVICE=cuda:1
    for n in "$@"; do
        echo "--- [gpu1:$ws] $n $(date)"
        chmod u+rwx "$ws/eval/test" 2>/dev/null || true   # lock left by a killed evaluator
        python "$ws/eval/test/evaluate.py" --methods-dir "$(one_method_dir "$n" "/home/user/$ws/hardening/methods/variants/$n.sh")" \
            --runs-dir /home/user/hardening/runs/test --output "/home/user/hardening/results/${n}_test.json" --resume
    done
    echo "--- [gpu1:$ws] done $(date)"
}
gpu1_stream ws1 v_no_subcalls v_logprob_labels v_paper_subcalls > hardening/results/gpu1a.log 2>&1 &
GPU1A=$!
gpu1_stream ws2 v_seed1 v_big_chunks v_seed2 > hardening/results/gpu1b.log 2>&1 &
GPU1B=$!

# ---- GPU 0: reference + baseline, alone on this GPU
(
  export LM_DEVICE=cuda:0
  RLM_ONLY="$(one_method_dir local_qwen3_1.7b_rlm /home/user/scripts/methods/local_qwen3_1.7b_rlm.sh)"
  echo "--- [gpu0] hidden test, reference first $(date)"
  chmod u+rwx eval/test 2>/dev/null || true
  python eval/test/evaluate.py --methods-dir "$RLM_ONLY" --output tmp/job/rlm_only_test.json --resume
  echo "--- [gpu0] hidden test, all methods (reference resumed) $(date)"
  bash scripts/evaluate_test.sh --resume
  echo "--- [gpu0] train, reference first $(date)"
  python eval/train/evaluate.py --methods-dir "$RLM_ONLY" --output tmp/job/rlm_only_train.json --resume
  echo "--- [gpu0] train, all methods $(date)"
  bash scripts/evaluate_train.sh --resume
  cp scoring/scores_train.json scoring/scores.json
  echo "--- [gpu0] done $(date)"
) > hardening/results/gpu0.log 2>&1 &
GPU0=$!

wait $GPU0; wait $GPU1A; wait $GPU1B
chmod u+rwx eval/test 2>/dev/null || true
python hardening/analyze.py
echo "=== done $(date) ==="
