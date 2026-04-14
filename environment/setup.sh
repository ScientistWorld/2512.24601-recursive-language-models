#!/bin/bash
# Packages are baked into the SIF via container.def (TMPDIR=/opt/pkgs/.tmp trick).
# This script just verifies they're accessible.

set -e
cd /home/user

echo "Verifying packages..."
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
echo "Setup complete (packages baked into SIF)."
