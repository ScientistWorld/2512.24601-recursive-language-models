#!/bin/bash
# Job script submitted via action.yaml.
#
# This run is post-hoc scoring only: it evaluates the existing final method
# artifacts in /home/user/checkpoints and writes the train/test split scores.

set -e
cd /home/user

echo "========================================"
echo "ResearchGym Train/Test Split Evaluation"
echo "========================================"
echo "Started: $(date)"
echo ""

bash /home/user/scripts/evaluate_train.sh /home/user/checkpoints
echo ""
bash /home/user/scripts/evaluate_test.sh /home/user/checkpoints
echo ""

echo "========================================"
echo "Evaluation complete. Finished: $(date)"
echo "========================================"
