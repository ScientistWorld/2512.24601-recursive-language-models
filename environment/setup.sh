#!/bin/bash
# Install Python packages via uv pip.
# Wheels are cached on the workspace host disk (UV_CACHE_DIR from swarm wrapper).
set -e

mkdir -p /opt/pkgs

# Use uv pip (10-100x faster than pip, pre-installed in container).
# Swarm wrapper intercepts this and adds 10min timeout + 3 retries.
uv pip install --system --target /opt/pkgs \
    torch \
    transformers \
    huggingface-hub \
    accelerate \
    numpy \
    rich \
    openai \
    python-dotenv

# Register /opt/pkgs as Python path
mkdir -p /usr/local/lib/python3.12/dist-packages
echo '/opt/pkgs' > /usr/local/lib/python3.12/dist-packages/pkgs.pth

echo "Setup complete."