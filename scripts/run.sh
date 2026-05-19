#!/bin/bash
# Job script submitted via action.yaml.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Retry the OOLONG-Pairs smoke after fixing recursive sub-call routing.
# Existing S-NIAH and OOLONG artifacts are kept for scoring.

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
for required_artifact in \
    /home/user/checkpoints/sniah_results_baseline.json \
    /home/user/checkpoints/sniah_results_rlm.json \
    /home/user/checkpoints/oolong_results_baseline.json \
    /home/user/checkpoints/oolong_results_rlm.json; do
    if [ ! -s "$required_artifact" ]; then
        echo "Missing preserved artifact required for focused retry: $required_artifact" >&2
        exit 1
    fi
done
rm -f \
    /home/user/checkpoints/oolong_pairs_results_baseline.json \
    /home/user/checkpoints/oolong_pairs_results_rlm.json

# Step 1: Run one OOLONG-Pairs instance as a secondary pairwise aggregation
# smoke test. This uses the same RLM scaffold but requires building a user set
# and then materializing all pair combinations from that set.
echo "=== Step 1: Running OOLONG-Pairs secondary smoke ==="
python3 /home/user/method/run_rlm.py \
    --dataset oolong_pairs \
    --method baseline \
    --instance-ids 0 \
    --max-tokens 1024
echo ""

python3 /home/user/method/run_rlm.py \
    --dataset oolong_pairs \
    --method rlm \
    --instance-ids 0 \
    --max-iterations 4 \
    --max-tokens 4096
echo ""

# Step 2: Evaluate existing S-NIAH/OOLONG artifacts plus refreshed pairs.
echo "=== Step 2: Evaluating results ==="
bash /home/user/scripts/evaluate.sh
echo ""

echo "========================================"
echo "Job complete! Finished: $(date)"
echo "========================================"
