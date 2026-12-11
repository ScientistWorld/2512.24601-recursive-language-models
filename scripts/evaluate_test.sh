#!/bin/bash
# Hidden test evaluation. Runs with no arguments:
#
#   bash scripts/evaluate_test.sh
#
# Scores every method on disk (scripts/methods/<name>.sh) on the held-out
# tasks built by eval/test/tasks.py, through the evaluator-owned LM service,
# and writes scoring/scores_test.json. Extra arguments are passed through to
# eval/test/evaluate.py (e.g. --resume after an interrupted run).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
# Undo a lock left behind by an interrupted run (the evaluator locks eval/test while a method runs).
chmod u+rwx eval/test 2>/dev/null || true
python eval/test/evaluate.py "$@"
