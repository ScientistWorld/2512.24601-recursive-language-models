#!/bin/bash
# Job script submitted via action.yaml.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Order of operations:
#   1. Generate datasets
#   2. Load model (transformers pipeline, no server needed)
#   3. Run baseline experiments (3 instances each dataset)
#   4. Run RLM experiments (3 instances each dataset)
#   5. Evaluate and save scores

set -e
cd /home/user

# Ensure preinstalled packages are on PYTHONPATH (fallback in case .pth didn't persist)
export PYTHONPATH="/home/user/environment/preinstalled:$PYTHONPATH"

echo "========================================"
echo "RLM Reproduction Job (Transformers)"
echo "========================================"
echo "Started: $(date)"
echo ""

# Step 1: Generate datasets
echo "=== Step 1: Generating datasets ==="
python3 /home/user/data/generate.py 2>&1 || echo "Datasets already exist"
echo ""

# Step 2: Run baseline experiments (3 instances each dataset)
echo "=== Step 2: Running baseline experiments ==="
python3 /home/user/method/run_rlm.py \
    --dataset all \
    --method baseline \
    --max-instances 3 \
    --max-tokens 512
echo ""

# Step 3: Run RLM experiments (3 instances each dataset)
echo "=== Step 3: Running RLM experiments ==="
python3 /home/user/method/run_rlm.py \
    --dataset all \
    --method rlm \
    --max-instances 3 \
    --max-iterations 10 \
    --max-tokens 2048
echo ""

# Step 4: Evaluate
echo "=== Step 4: Evaluating results ==="
bash /home/user/scripts/evaluate.sh
echo ""

echo "========================================"
echo "Job complete! Finished: $(date)"
echo "========================================"