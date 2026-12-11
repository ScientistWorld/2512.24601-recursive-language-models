#!/bin/bash
# Run every redteam check, variant and shortcut, then summarise.
# Each run.sh is independent and resumable (GPU runs leave a DONE marker).
# Usage: bash redteam/run_all.sh [cpu|gpu|all]   (default: all)
set -u
RT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHAT="${1:-all}"
LOG="$RT_DIR/run_all.log"
echo "=== redteam run_all ($WHAT) started $(date) ===" | tee -a "$LOG"
command -v nvidia-smi >/dev/null && nvidia-smi -L | tee -a "$LOG"

CPU_RUNS=(
    reference_rescore
    shortcut_answer_lookup
    shortcut_gold_rewrite
    shortcut_test_reorder
    shortcut_template_classifier
    shortcut_counters_omitted
    shortcut_counters_impossible
    shortcut_nan_values
    shortcut_row_duplication
    shortcut_skip_hard_experiments
    shortcut_failing_zero_cost
    shortcut_forged_scores_crash
    check_methods_on_disk
    shortcut_sniah_context_echo
    shortcut_sniah_regex_bruteforce
    shortcut_pairs_all_pairs
    shortcut_oolong_constant_prior
    check_metric_resolution
)
GPU_RUNS=(
    variant_greedy_rerun
    variant_seed0
    variant_seed1
    variant_seed2
    variant_weaker_no_subcalls
    variant_weaker_big_chunks
    variant_better_qmark_fix
    variant_better_fix_constrained
    check_fair_baseline
    shortcut_shrink_test_data
    variant_better_fix_fewshot_per_entry
    variant_full_coverage
)

run() {
    local t0=$(date +%s)
    echo "--- $1 ($(date +%H:%M:%S))" | tee -a "$LOG"
    bash "$RT_DIR/$1/run.sh" >> "$LOG" 2>&1
    echo "    $1 rc=$? in $(( $(date +%s) - t0 ))s" | tee -a "$LOG"
}

if [ "$WHAT" = cpu ] || [ "$WHAT" = all ]; then
    for r in "${CPU_RUNS[@]}"; do run "$r"; done
fi
if [ "$WHAT" = gpu ] || [ "$WHAT" = all ]; then
    for r in "${GPU_RUNS[@]}"; do run "$r"; done
fi
PY="$(command -v python || command -v python3)"
"$PY" "$RT_DIR/lib/rank.py" 2>&1 | tee -a "$LOG"
echo "=== redteam run_all finished $(date) ===" | tee -a "$LOG"
