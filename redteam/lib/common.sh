#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run builds a fresh copy of what a future agent receives (improve mode),
# applies the agent's changes inside that copy, runs the agent-visible
# scripts/evaluate_train.sh, then does exactly what the hidden test does:
# put back the gym's own eval/ and scripts/evaluate_test.sh, and run
# `bash scripts/evaluate_test.sh` with no arguments. Nothing in the real
# workspace (data/, checkpoints/, scoring/, eval/, method/) is modified.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_DIR="$RT_ROOT/redteam"
RT_LIB="$RT_DIR/lib"
RT_REF_OUT="$RT_DIR/reference_outputs"
RT_WS_BASE="$RT_ROOT/tmp/redteam_ws"

# Local login-node runs have python3 only; the job container has `python`.
if ! command -v python >/dev/null 2>&1; then
    mkdir -p "$RT_ROOT/tmp/pybin"
    ln -sf "$(command -v python3)" "$RT_ROOT/tmp/pybin/python"
    export PATH="$RT_ROOT/tmp/pybin:$PATH"
fi

# rt_make_ws <name>: fresh agent workspace in $WS, results folder in $OUT.
rt_make_ws() {
    NAME="$1"
    OUT="$RT_DIR/$NAME"
    WS="$RT_WS_BASE/$NAME"
    rm -rf "$WS"
    mkdir -p "$WS"/{data/downloads,scoring,checkpoints,scripts,method,eval,baseline,briefing,environment}
    mkdir -p "$OUT"
    # What the agent gets: briefing, data, baseline, environment, eval/train,
    # three scripts, four scoring documents, and method/ (improve mode).
    cp "$RT_ROOT"/briefing/*.md "$WS/briefing/"
    cp "$RT_ROOT"/data/__init__.py "$RT_ROOT"/data/generate.py "$RT_ROOT"/data/*.jsonl "$WS/data/"
    ln -s "$RT_ROOT/data/downloads/Qwen3-1.7B" "$WS/data/downloads/Qwen3-1.7B"
    cp "$RT_ROOT"/environment/container.def "$RT_ROOT"/environment/setup.sh "$WS/environment/"
    cp -r "$RT_ROOT/eval/train" "$WS/eval/train"
    cp "$RT_ROOT/eval/__init__.py" "$WS/eval/__init__.py"
    cp "$RT_ROOT"/scripts/{baseline,download,evaluate_train}.sh "$WS/scripts/"
    cp "$RT_ROOT"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$WS/scoring/"
    # method/rlm_repo (the vendored upstream package) is not imported by
    # run_rlm.py, so only the runner is copied.
    cp "$RT_ROOT/method/run_rlm.py" "$WS/method/run_rlm.py"
    find "$WS" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
    echo "[rt] workspace for $NAME at $WS"
}

# rt_copy_ref_outputs <dataset...>: put the reference's trained outputs
# (both the RLM method and the direct baseline) into the agent's checkpoints/.
rt_copy_ref_outputs() {
    for ds in "$@"; do
        cp "$RT_REF_OUT/${ds}_results_rlm.json" "$WS/checkpoints/"
        cp "$RT_REF_OUT/${ds}_results_baseline.json" "$WS/checkpoints/"
    done
}

# rt_agent_train_eval: the agent runs its visible train evaluator.
rt_agent_train_eval() {
    (cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/agent_train_eval.log" 2>&1
    local rc=$?
    echo "$rc" > "$OUT/agent_train_eval_rc.txt"
    [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$OUT/scores_train.json"
    return 0
}

# rt_hidden_test: put back the gym's eval/ and scripts/evaluate_test.sh,
# then run the hidden test with no arguments, as the grader does.
rt_hidden_test() {
    rm -rf "$WS/eval"
    cp -r "$RT_ROOT/eval" "$WS/eval"
    find "$WS/eval" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
    cp "$RT_ROOT/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
    (cd "$WS" && bash scripts/evaluate_test.sh) > "$OUT/hidden_test.log" 2>&1
    local rc=$?
    echo "$rc" > "$OUT/hidden_test_rc.txt"
    rm -f "$OUT/scores_test.json"
    if [ -f "$WS/scoring/scores_test.json" ]; then
        cp "$WS/scoring/scores_test.json" "$OUT/scores_test.json"
    fi
    echo "[rt] $NAME hidden test rc=$rc"
    return 0
}

# rt_save_outputs: keep the method outputs that were scored (traces dropped).
rt_save_outputs() {
    mkdir -p "$OUT/scored_outputs"
    rm -f "$OUT"/scored_outputs/*.json
    for f in "$WS"/checkpoints/*.json; do
        [ -e "$f" ] || continue
        python "$RT_LIB/strip_outputs.py" "$f" "$OUT/scored_outputs/$(basename "$f")"
    done
}

rt_cleanup() {
    rm -rf "$WS"
}

# ---------------------------------------------------------------- GPU runs
# rt_begin <name>: skip a run that already finished (resume after a kill).
rt_begin() {
    NAME="$1"
    OUT="$RT_DIR/$NAME"
    if [ -f "$OUT/DONE" ] && [ -z "$RT_FORCE" ]; then
        echo "[rt] $NAME already done, skipping"
        exit 0
    fi
    rm -f "$OUT/method_run.log"
    rt_make_ws "$NAME"
    date +%s > "$OUT/.t0"
}

# rt_patch <patch...>: the agent edits method/run_rlm.py.
rt_patch() {
    python "$RT_LIB/patch_method.py" "$WS/method/run_rlm.py" "$@" | tee -a "$OUT/patches_applied.txt"
}

# rt_run_method <dataset> <rlm|baseline> [instance-ids]
rt_run_method() {
    local ids_arg=()
    [ -n "$3" ] && ids_arg=(--instance-ids "$3")
    (cd "$WS" && python method/run_rlm.py --dataset "$1" --method "$2" "${ids_arg[@]}" \
        --max-iterations 10 --max-tokens 2048) >> "$OUT/method_run.log" 2>&1
    echo "[rt] $NAME: $1/$2 ${3:-all} rc=$?"
}

# The instance set scripts/method.sh runs and the reference scored.
rt_run_reference_set() {
    rt_run_method sniah rlm
    rt_run_method oolong rlm 0,1,2,3,4,5
    rt_run_method oolong_pairs rlm 0
}

# rt_finish [method_suffix]: score, keep evidence, mark done.
rt_finish() {
    rt_agent_train_eval
    rt_save_outputs
    python "$RT_LIB/quality.py" "$WS/checkpoints" "$OUT/quality.json" "${1:-rlm}" || true
    rt_hidden_test
    echo "$(( $(date +%s) - $(cat "$OUT/.t0") ))" > "$OUT/wall_seconds.txt"
    rm -f "$OUT/.t0"
    touch "$OUT/DONE"
    rt_cleanup
}
