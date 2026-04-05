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
#   2. Start vLLM server with Qwen3-1.7B in background
#   3. Wait for server to be healthy
#   4. Run baseline experiments (3 instances each dataset)
#   5. Run RLM experiments (3 instances each dataset)
#   6. Evaluate and save scores

set -e
cd /home/user

echo "========================================"
echo "RLM Reproduction Job"
echo "========================================"
echo "Started: $(date)"
echo ""

# Step 1: Generate datasets (if not already present)
echo "=== Step 1: Generating datasets ==="
python3 data/generate.py || echo "Dataset generation skipped (already exists)"
echo ""

# Step 2: Start vLLM server in background
echo "=== Step 2: Starting vLLM server ==="
PORT=8000
MODEL_PATH="/home/user/shared/models/Qwen3-1.7B"
LOG_FILE="/home/user/checkpoints/vllm_server.log"

mkdir -p /home/user/checkpoints

# Check if server is already running
if curl -s --max-time 3 "http://localhost:${PORT}/health" > /dev/null 2>&1; then
    echo "Server already running on port ${PORT}"
else
    echo "Starting vLLM server in background..."
    python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $PORT \
        --gpu-memory-utilization 0.85 \
        --tensor-parallel-size 1 \
        --max-model-len 32768 \
        --served-model-name qwen3-1.7b \
        > "$LOG_FILE" 2>&1 &

    SERVER_PID=$!
    echo "Server PID: $SERVER_PID"

    # Wait for server to be healthy (up to 600s)
    echo "Waiting for server to be healthy (up to 600s)..."
    DEADLINE=$((SECONDS + 600))
    while [ $SECONDS -lt $DEADLINE ]; do
        if curl -s --max-time 5 "http://localhost:${PORT}/health" > /dev/null 2>&1; then
            echo "Server is healthy!"
            break
        fi
        sleep 5
        echo "  ... still waiting (${SECONDS}s elapsed)"
    done

    if ! curl -s --max-time 5 "http://localhost:${PORT}/health" > /dev/null 2>&1; then
        echo "ERROR: Server failed to become healthy within 600s"
        echo "Log output:"
        tail -50 "$LOG_FILE"
        exit 1
    fi

    # Also verify models endpoint
    sleep 2
    if curl -s --max-time 10 "http://localhost:${PORT}/v1/models" > /dev/null 2>&1; then
        echo "Server models endpoint verified"
    else
        echo "WARNING: Models endpoint not responding yet, continuing anyway"
    fi
fi
echo ""

# Step 3: Run baseline experiments (3 instances each dataset)
echo "=== Step 3: Running baseline experiments ==="
python3 method/run_rlm.py \
    --dataset all \
    --method baseline \
    --skip-server-start \
    --max-instances 3 \
    --max-tokens 512 \
    --port $PORT
echo ""

# Step 4: Run RLM experiments (3 instances each dataset)
echo "=== Step 4: Running RLM experiments ==="
python3 method/run_rlm.py \
    --dataset all \
    --method rlm \
    --skip-server-start \
    --max-instances 3 \
    --max-iterations 10 \
    --max-tokens 2048 \
    --port $PORT
echo ""

# Step 5: Evaluate
echo "=== Step 5: Evaluating results ==="
bash scripts/evaluate.sh
echo ""

echo "========================================"
echo "Job complete! Finished: $(date)"
echo "========================================"