#!/bin/bash
# Fetch everything the environment needs (run on a node with internet access).
# Idempotent: each item is fetched only if it is missing.
#
#   - Qwen/Qwen3-1.7B weights (~3.4 GB) -> data/downloads/Qwen3-1.7B
#   - train tasks: generated locally by data/generate.py (no download)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p data/downloads

MODEL_DIR="data/downloads/Qwen3-1.7B"
if [ -f "$MODEL_DIR/config.json" ] && [ -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    echo "skip: $MODEL_DIR has config and weights index"
else
    echo "fetching Qwen/Qwen3-1.7B -> $MODEL_DIR"
    if command -v hf >/dev/null 2>&1; then
        hf download Qwen/Qwen3-1.7B --local-dir "$MODEL_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download Qwen/Qwen3-1.7B --local-dir "$MODEL_DIR"
    else
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', local_dir='$MODEL_DIR')"
    fi
fi

python data/generate.py
echo "download complete"
