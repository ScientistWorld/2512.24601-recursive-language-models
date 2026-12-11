#!/bin/bash
# CHECK: how the hidden-test metrics respond to per-entry labelling accuracy (CPU simulation).
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 simulate.py resolution.json 2>/dev/null || python simulate.py resolution.json
