#!/bin/bash
# Job script submitted via action.yaml.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Test the faithful RLM scaffold on S-NIAH and a non-retrieval OOLONG
# aggregation slice before claiming the core result.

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

# Step 1: Ensure S-NIAH baseline/RLM results exist.
echo "=== Step 1: Ensuring S-NIAH baseline/RLM results ==="
python3 /home/user/method/run_rlm.py \
    --dataset sniah \
    --method baseline \
    --max-instances 0 \
    --max-tokens 1024
echo ""

# Step 2: Run RLM experiments.
echo "=== Step 2: Running RLM experiments ==="
python3 /home/user/method/run_rlm.py \
    --dataset sniah \
    --method rlm \
    --max-instances 0 \
    --max-iterations 6 \
    --max-tokens 1536
echo ""

# Step 2: Run a non-retrieval OOLONG semantic aggregation slice.
echo "=== Step 2: Running OOLONG aggregation smoke experiment ==="
python3 /home/user/method/run_rlm.py \
    --dataset oolong \
    --method baseline \
    --max-instances 1 \
    --max-tokens 512
echo ""

python3 /home/user/method/run_rlm.py \
    --dataset oolong \
    --method rlm \
    --max-instances 1 \
    --max-iterations 4 \
    --max-tokens 3072
echo ""

# Step 3: Evaluate.
echo "=== Step 3: Evaluating results ==="
bash /home/user/scripts/evaluate.sh
echo ""

echo "========================================"
echo "Job complete! Finished: $(date)"
echo "========================================"
