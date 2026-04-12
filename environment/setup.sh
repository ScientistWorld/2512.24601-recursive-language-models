#!/bin/bash
# Install Python packages into the container overlay.
# Run inside the container with overlay. Changes persist across job submissions.
# Using uv (pre-installed in container) for faster installs.

set -e
cd /home/user

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Ensure uv is available
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ln -sf /root/.local/bin/uv /usr/local/bin/uv
fi

echo "Installing PyTorch (CUDA 12.1)..."
uv pip install --system torch --index-url https://download.pytorch.org/whl/cu121

echo "Installing transformers..."
uv pip install --system transformers huggingface-hub accelerate

echo "Installing utilities..."
uv pip install --system python-dotenv rich openai numpy

echo "Setup complete."
uv pip list --system | grep -iE "torch|transformers" | head -5