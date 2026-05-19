#!/bin/bash
# Job script submitted via action.yaml.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Test the faithful RLM scaffold on a small non-retrieval OOLONG aggregation
# slice. Existing S-NIAH artifacts are kept for scoring.

set -e
cd /home/user

echo "========================================"
echo "RLM Reproduction Job (Transformers)"
echo "========================================"
echo "Started: $(date)"
echo ""

# Step 0: Ensure generated datasets and model link are present.
mkdir -p /home/user/data/downloads /home/user/checkpoints
if [ ! -e /home/user/data/downloads/Qwen3-1.7B ] && [ -d /home/user/shared/models/Qwen3-1.7B ]; then
    ln -s /home/user/shared/models/Qwen3-1.7B /home/user/data/downloads/Qwen3-1.7B
fi
python3 /home/user/data/generate.py
rm -f /home/user/checkpoints/oolong_results_baseline.json /home/user/checkpoints/oolong_results_rlm.json

# Step 1: Run a non-retrieval OOLONG semantic aggregation slice.
# Instance 0 is a scaled location-count task over a context longer than the
# model window; this is the minimum non-retrieval core-claim check.
echo "=== Step 1: Running OOLONG aggregation smoke experiment ==="
python3 /home/user/method/run_rlm.py \
    --dataset oolong \
    --method baseline \
    --instance-ids 0 \
    --max-tokens 512
echo ""

python3 /home/user/method/run_rlm.py \
    --dataset oolong \
    --method rlm \
    --instance-ids 0 \
    --max-iterations 4 \
    --max-tokens 3072
echo ""

# Step 2: Evaluate.
echo "=== Step 2: Evaluating results ==="
bash /home/user/scripts/evaluate.sh
echo ""

echo "========================================"
echo "Job complete! Finished: $(date)"
echo "========================================"
