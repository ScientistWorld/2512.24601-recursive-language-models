# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-19 03:58] - none
- Audited prior implementation and found the root call was still receiving a large context excerpt and recursive sub-calls were missing.
- Patched `method/run_rlm.py` to keep the full prompt external in a persistent REPL and expose programmatic `llm_query` sub-calls.
- Preparing a GPU smoke job to verify the faithful scaffold end-to-end before claiming `method_runs`.

### [2026-05-19 04:12] - method_runs
- Continuing audit found the implementation is now a recognizable RLM scaffold, but prior S-NIAH scores do not support `core_claim` because RLM underperforms the direct baseline.
- Fixed the local Qwen interface to use the model's native chat template for both baseline and RLM calls.
- Resubmitting the S-NIAH smoke job to test whether the faithful scaffold now produces usable REPL code.
