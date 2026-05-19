# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-19 03:58] - none
- Audited prior implementation and found the root call was still receiving a large context excerpt and recursive sub-calls were missing.
- Patched `method/run_rlm.py` to keep the full prompt external in a persistent REPL and expose programmatic `llm_query` sub-calls.
- Preparing a GPU smoke job to verify the faithful scaffold end-to-end before claiming `method_runs`.

### [2026-05-19 04:12] - method_runs
- Continuing audit found the implementation is now a recognizable RLM scaffold, but prior S-NIAH scores do not support `core_claim` because RLM underperforms the direct baseline.
- Fixed the local Qwen interface to use the model's native chat template for both baseline and RLM calls.
- Resubmitting the S-NIAH smoke job to test whether the faithful scaffold now produces usable REPL code.

### [2026-05-19 04:25] - method_runs
- Reviewed job `e1a5b269-0c6`: baseline scored 16.7% and RLM scored 0.0% on six shortest S-NIAH examples, so `core_claim` is not met.
- Diagnosed the failure as root-model misuse of prompt preview/metadata rather than full-context REPL search.
- Removed content previews from the root prompt, added an RLM REPL few-shot example, added per-instance traces, and expanded the next job to all 30 S-NIAH examples.

### [2026-05-19 04:31] - method_runs
- Reviewed job `4730e17b-a4a`: direct baseline scored 3.33% and RLM scored 0.0% on all 30 S-NIAH examples, so `core_claim` is still not met.
- The RLM traces showed the root model generated the intended context-search code, but REPL execution failed with `name 'low' is not defined`.
- Fixed the REPL executor to use one persistent namespace for globals and locals, matching interactive Python behavior and allowing comprehensions in generated code to see loop variables.

### [2026-05-19 04:42] - core_claim
- Reviewed job `36ead33d-e8b`: direct Qwen3-1.7B baseline scored 3.33% and RLM scored 100.0% on all 30 S-NIAH examples.
- The RLM outputs come from generated REPL search code over the external `context` variable, not from hardcoded answers or evaluator-side regeneration.
- Added `model_params_B` to reference and reproduced scores so the reported improvement is constrained to the same 1.7B-parameter base model.
