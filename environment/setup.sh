#!/bin/bash
# Packages are baked into the SIF via container.def %files directive.
# This script just verifies they're accessible.

set -e
cd /home/user

echo "Verifying packages..."
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
echo "Setup complete (packages baked into SIF)."
