#!/bin/bash
# Job script submitted via action.yaml.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Order of operations:
#   1. Generate datasets (already done by data/generate.py)
#   2. Start vLLM server with Qwen3-1.7B
#   3. Run baseline experiments (3 tasks each dataset)
#   4. Run RLM experiments (3 tasks each dataset)
#   5. Evaluate and save scores

cd /home/user

echo "========================================"
echo "RLM Reproduction Job"
echo "========================================"
echo "Started: $(date)"
echo ""

# Step 1: Generate datasets (if not already present)
echo "=== Step 1: Generating datasets ==="
python data/generate.py || echo "Dataset generation skipped (already exists)"
echo ""

# Step 2: Start vLLM server
echo "=== Step 2: Starting vLLM server ==="
if python method/serve.py --check 2>/dev/null; then
    echo "Server already running"
else
    echo "Starting vLLM server..."
    python method/serve.py &
    SERVER_PID=$!
    echo "Server PID: $SERVER_PID"
    echo "Waiting for server to be ready (up to 900s)..."
    python method/serve.py --wait || {
        echo "WARNING: vLLM server may not be ready yet, continuing anyway"
    }
fi
echo ""

# Step 3: Run baseline experiments (3 instances each dataset)
echo "=== Step 3: Running baseline experiments ==="
python method/run_rlm.py \
    --dataset all \
    --method baseline \
    --skip-server-start \
    --max-instances 3 \
    --max-tokens 512
echo ""

# Step 4: Run RLM experiments (3 instances each dataset)
echo "=== Step 4: Running RLM experiments ==="
python method/run_rlm.py \
    --dataset all \
    --method rlm \
    --skip-server-start \
    --max-instances 3 \
    --max-iterations 10 \
    --max-tokens 2048
echo ""

# Step 5: Evaluate
echo "=== Step 5: Evaluating results ==="
bash scripts/evaluate.sh
echo ""

# Stop vLLM server
echo "=== Stopping vLLM server ==="
python method/serve.py --stop 2>/dev/null || true
echo ""

echo "========================================"
echo "Job complete! Finished: $(date)"
echo "========================================"
