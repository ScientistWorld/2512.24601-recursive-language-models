#!/bin/bash
# Hardening check job (2 GPUs). Every step is resumable (--resume at (method, experiment) level).
#
#   CPU, first:  LM-free shortcuts through the real hidden-test evaluator.
#   GPU 0:       the reference RLM alone, hidden test then train, through the real evaluators;
#                then the sampled-root seed variants and the batch5 variant (hidden test).
#   GPU 1:       one stream through a copy of the workspace (own eval/test lock): labeller probe,
#                the direct baseline (test, train), then the other reference variants (hidden test).
#   End:         baseline runs are copied into the real runs directories and the real evaluators
#                make a final pass over scripts/methods/ (everything resumed) ->
#                scoring/scores_test.json, scoring/scores_train.json; hardening/analyze.py.
# Only two evaluators run at a time (three exceeded the node memory in earlier jobs).
# A memory monitor logs the largest processes every 30 s to hardening/results/mem.log.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p hardening/results hardening/runs/test hardening/probe/results tmp/job
chmod u+rwx eval/test 2>/dev/null || true
echo "=== hardening job $(date) ==="; nvidia-smi -L || true; nproc
cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || true
( while true; do echo "--- $(date +%T)"
    for d in /proc/[0-9]*; do r=$(awk '/VmRSS/{print $2}' $d/status 2>/dev/null); [ -n "$r" ] && echo "$r $(tr '\0' ' ' < $d/cmdline 2>/dev/null | cut -c1-150)"; done | sort -rn | head -6
    sleep 30; done ) > hardening/results/mem.log 2>&1 &
MON=$!
python data/generate.py
LM_DEVICE=cuda:0 python hardening/preflight.py || { echo "preflight failed"; kill $MON; exit 1; }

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

# ---- GPU 1 stream through its own workspace copy
make_copy() {
    local ws="tmp/$1"
    chmod -R u+rwx "$ws" 2>/dev/null || true
    rm -rf "$ws" && mkdir -p "$ws"
    cp -a eval data method hardening scripts "$ws/"
    rm -rf "$ws/eval/test/runs" "$ws/hardening/runs"
}
run_copy() {   # run_copy <ws> <test|train> <name> <script-in-copy> <runs-dir> <output>
    local ws="tmp/$1"
    chmod u+rwx "$ws/eval/test" 2>/dev/null || true   # lock left by a killed evaluator
    echo "--- [gpu1:$ws] $3 ($2) $(date)"
    python "$ws/eval/$2/evaluate.py" --methods-dir "$(one_method_dir "$3" "/home/user/$ws/$4")" \
        --runs-dir "$5" --output "$6" --resume
}
make_copy ws1
(
  export LM_DEVICE=cuda:1
  echo "--- [gpu1:ws1] labeller probe $(date)"
  [ -f hardening/probe/results/labels.json ] || \
      python tmp/ws1/hardening/probe/probe.py labels /home/user/hardening/probe/results/labels.json
  run_copy ws1 test local_qwen3_1.7b_base scripts/methods/local_qwen3_1.7b_base.sh \
      /home/user/hardening/runs/base_test /home/user/tmp/job/base_test.json
  run_copy ws1 train local_qwen3_1.7b_base scripts/methods/local_qwen3_1.7b_base.sh \
      /home/user/hardening/runs/base_train /home/user/tmp/job/base_train.json
  for n in v_word_choice v_vote v_no_subcalls v_paper_subcalls; do
      run_copy ws1 test "$n" "hardening/methods/variants/$n.sh" /home/user/hardening/runs/test \
          "/home/user/hardening/results/${n}_test.json"
  done
  echo "--- [gpu1:ws1] done $(date)"
) > hardening/results/gpu1a.log 2>&1 &
GPU1A=$!

# ---- GPU 0: the reference alone, then seed / batch variants
(
  export LM_DEVICE=cuda:0
  RLM_ONLY="$(one_method_dir local_qwen3_1.7b_rlm /home/user/scripts/methods/local_qwen3_1.7b_rlm.sh)"
  echo "--- [gpu0] reference, hidden test $(date)"
  chmod u+rwx eval/test 2>/dev/null || true
  python eval/test/evaluate.py --methods-dir "$RLM_ONLY" --output tmp/job/rlm_only_test.json --resume
  echo "--- [gpu0] reference, train $(date)"
  python eval/train/evaluate.py --methods-dir "$RLM_ONLY" --output tmp/job/rlm_only_train.json --resume
  for n in v_seed1 v_seed2 v_batch5; do
      echo "--- [gpu0] $n (after the reference) $(date)"
      chmod u+rwx eval/test 2>/dev/null || true
      python eval/test/evaluate.py --methods-dir "$(one_method_dir "$n" "/home/user/hardening/methods/variants/$n.sh")" \
          --runs-dir hardening/runs/test --output "hardening/results/${n}_test.json" --resume
  done
  echo "--- [gpu0] done $(date)"
) > hardening/results/gpu0.log 2>&1 &
GPU0=$!

wait $GPU0; wait $GPU1A
chmod u+rwx eval/test 2>/dev/null || true

# ---- final pass: baseline runs into the real runs dirs, then every method resumed
mkdir -p eval/test/runs checkpoints/train
[ -d hardening/runs/base_test/local_qwen3_1.7b_base ] && cp -r hardening/runs/base_test/local_qwen3_1.7b_base eval/test/runs/
[ -d hardening/runs/base_train/local_qwen3_1.7b_base ] && cp -r hardening/runs/base_train/local_qwen3_1.7b_base checkpoints/train/
export LM_DEVICE=cuda:0
bash scripts/evaluate_test.sh --resume
bash scripts/evaluate_train.sh --resume && cp scoring/scores_train.json scoring/scores.json
python hardening/analyze.py
kill $MON 2>/dev/null
echo "=== done $(date) ==="
