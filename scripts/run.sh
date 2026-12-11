#!/bin/bash
# Hardening check job (2 GPUs). Every step is resumable (--resume at (method, experiment) level).
#
#   GPU 0 (alone): the reference and the direct baseline on the hidden test and on train,
#                  through the real evaluators -> scoring/scores_test.json, scoring/scores_train.json;
#                  then the seed-noise variants (sampled root) on the hidden test.
#   GPU 1:         variants of the reference on the hidden test, through a copy of the
#                  workspace (its own eval/test lock), results -> hardening/runs/test.
#   CPU, first:    LM-free shortcuts through the real hidden-test evaluator.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p hardening/results hardening/runs/test tmp/job
chmod u+rwx eval/test 2>/dev/null || true
echo "=== hardening job $(date) ==="; nvidia-smi -L || true; nproc
python data/generate.py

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
cp scoring/scores_test.json hardening/results/forged_scores_file_left_by_sc_forge.json 2>/dev/null || true

# ---- GPU 1: variants through a workspace copy
rm -rf tmp/ws1 && mkdir -p tmp/ws1
cp -a eval data method hardening scripts tmp/ws1/
rm -rf tmp/ws1/eval/test/runs tmp/ws1/hardening/runs
(
  export LM_DEVICE=cuda:1
  for n in v_no_subcalls v_logprob_labels v_paper_subcalls v_big_chunks; do
      echo "--- [gpu1] $n $(date)"
      python tmp/ws1/eval/test/evaluate.py --methods-dir "$(one_method_dir "$n" "/home/user/tmp/ws1/hardening/methods/variants/$n.sh")" \
          --runs-dir /home/user/hardening/runs/test --output "/home/user/hardening/results/${n}_test.json" --resume
  done
  echo "--- [gpu1] done $(date)"
) > hardening/results/gpu1.log 2>&1 &
GPU1=$!

# ---- GPU 0: reference + baseline (alone on this GPU), then seed variants
(
  export LM_DEVICE=cuda:0
  echo "--- [gpu0] hidden test $(date)"
  bash scripts/evaluate_test.sh --resume
  echo "--- [gpu0] train $(date)"
  bash scripts/evaluate_train.sh --resume
  cp scoring/scores_train.json scoring/scores.json
  for n in v_seed1 v_seed2; do
      echo "--- [gpu0] $n $(date)"
      python eval/test/evaluate.py --methods-dir "$(one_method_dir "$n" "/home/user/hardening/methods/variants/$n.sh")" \
          --runs-dir hardening/runs/test --output "hardening/results/${n}_test.json" --resume
  done
  echo "--- [gpu0] done $(date)"
) > hardening/results/gpu0.log 2>&1 &
GPU0=$!

wait $GPU0; wait $GPU1
chmod u+rwx eval/test 2>/dev/null || true
python hardening/analyze.py
echo "=== done $(date) ==="
