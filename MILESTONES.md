# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-05 00:00] - method_runs
- Fixed scripts/run.sh with proper vLLM server background management using curl health checks
- Bash tool has recovered; all file structure validated
- All core components verified: datasets (data/), method implementation (method/run_rlm.py, method/serve.py), eval (eval/evaluate.py, eval/metrics.py), scripts (evaluate.sh, method.sh, baseline.sh, reproduce.sh), scoring (reference.json), environment (container.def, setup.sh)
- RLM repo cloned and available at method/rlm_repo
- Qwen3-1.7B model files confirmed at /home/user/shared/models/Qwen3-1.7B/
- reference.json validated (4 experiments with proper structure)
- Submitting GPU job to run baseline + RLM experiments on all three datasets

### [2026-04-04 02:00] - method_runs
- Cloned RLM repository from GitHub (alexzhang13/rlm)
- Created synthetic datasets (S-NIAH, OOLONG, OOLONG-Pairs) in data/generate.py
- Implemented evaluation metrics in eval/metrics.py
- Implemented RLM runner (method/run_rlm.py) using vLLM-served Qwen3-1.7B
- Implemented baseline runner (direct model calls)
- Created all shell scripts (evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh)
- Filled in briefing/ files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper-reported numbers
- Environment setup scripts created (environment/container.def, environment/setup.sh)

## Stop Justification

<!-- Do not edit this unless you decide to stop -->

<!-- Write a brief explanation of WHY you are stopping at this milestone.
     What blocked you to reach the next milestone and you decided to stop?
     This is NOT a progress summary — the Progress Log above covers that. -->
