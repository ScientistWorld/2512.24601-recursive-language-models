#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

# Install PyTorch with CUDA 12.1 support
uv pip install --system torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# Install vLLM for efficient local LLM serving
uv pip install --system vllm==0.6.6.post1

# Install HuggingFace ecosystem
uv pip install --system transformers==4.47.0 huggingface_hub==0.27.1 accelerate==1.2.1

# Install the RLM library from the cloned repo (workspace mounted at /home/user)
uv pip install --system /home/user/method/rlm_repo

# Install other dependencies
uv pip install --system python-dotenv==1.0.1 rich==13.9.4 requests==2.32.3 anthropic==0.42.0 openai==1.65.1

# Install additional utilities
uv pip install --system numpy pandas tiktoken
