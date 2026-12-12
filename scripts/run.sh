#!/bin/bash
# Probe job (train data only): labeller accuracy and root-program correctness per prompt variant.
# The full hardening check job is kept in hardening/check_job.sh.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p hardening/probe/results
python data/generate.py
( LM_DEVICE=cuda:0 python hardening/probe/probe.py labels hardening/probe/results/labels.json
  LM_DEVICE=cuda:0 python hardening/probe/probe.py roots hardening/probe/results/roots.json V0 V1
) > hardening/probe/results/gpu0.log 2>&1 &
A=$!
( LM_DEVICE=cuda:1 python hardening/probe/probe.py roots hardening/probe/results/roots.json V2 V3 V4
) > hardening/probe/results/gpu1.log 2>&1 &
B=$!
wait $A; wait $B
grep -h SUMMARY hardening/probe/results/gpu*.log
cat hardening/probe/results/labels.json
echo "=== probe done $(date) ==="
