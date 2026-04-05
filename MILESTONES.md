# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-04 00:00] - none
- Read the paper (Recursive Language Models - arXiv 2512.24601)
- Paper proposes RLM: an inference-time scaffold treating prompts as external REPL environment variables, enabling recursive self-calls
- Main claim: RLMs can process 10M+ token inputs and substantially outperform base LLMs on long-context tasks
- Key results: Qwen3-8B base model ~0-4% on long tasks; RLM achieves 14-32% (28.3% avg improvement)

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
