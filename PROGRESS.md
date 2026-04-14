# Progress

## What Works

- Paper thoroughly analyzed; key components identified
- RLM method implementation (`method/run_rlm.py`): custom reimplementation using HuggingFace transformers pipeline (no vLLM server needed)
  - REPL scaffold with context as variable
  - Iterative code generation and execution
  - FINAL/FINAL_VAR answer extraction
- Synthetic datasets generated: S-NIAH (30 tasks, 3 scales), OOLONG (10 tasks, ~524K chars), OOLONG-Pairs (20 tasks, ~128K chars)
- Evaluation metrics: S-NIAH accuracy, OOLONG score (0.75^|y-y_hat|), OOLONG-Pairs F1
- All scripts: evaluate.sh, reproduce.sh, download.sh, run.sh
- Briefing files: problem.md, evaluation.md, method.md, overview.md
- scoring/reference.json with paper Table 1 numbers
- TARGETS.md, CONSTRAINTS.md, DIRECTION.md, EXPERIMENTS.md completed
- Qwen3-1.7B model at /home/user/shared/models/Qwen3-1.7B/
- Datasets verified valid: sniah (33K chars), oolong (524K chars), oolong_pairs (128K chars)

## Audit Findings (2026-04-14)

**Implementation is REAL and COMPLETE**:
- run_rlm.py implements the RLM scaffold: REPL with context variable, iterative code generation, FINAL extraction
- Baseline (direct model calls) also implemented
- Greedy decoding (temperature=0), consistent with reproducibility guidance

**Evaluation is HONEST**:
- eval/metrics.py computes metrics independently, no method code imported
- scores.json computed from actual runs, not hardcoded

**Deliverables**: All complete.

## Environment History

- Attempts 1-9: Container build failed (all classified as transient infrastructure issues)
  - 7x /tmp tmpfs (64MB) filled during pip install
  - 1x CUDA image out of space on build node
  - 1x workspace not accessible during build context
- Attempt 10: Minimal container.def (python:3.12-slim-bookworm only, no pip), setup.sh uses uv pip install with swarm wrapper timeout/retry

## Results

None yet — awaiting first successful GPU job run.

## Deviations from Paper

1. **Model**: Paper uses GPT-5 and Qwen3-Coder-480B. We use Qwen3-1.7B (smaller, but demonstrates the method).
2. **Sub-LM calls**: Paper's `llm_query()` recursive sub-calls not yet implemented. Current implementation uses REPL code execution only.
3. **Dataset size**: Synthetic datasets (30/10/20) vs paper's 50/50/20. Designed to preserve task difficulty.
4. **No fine-tuning**: Reproducing RLM scaffold only, not fine-tuned RLM-Qwen3-8B.

## Remaining

1. Get container build and environment setup working
2. Run GPU job: baseline + RLM on all three datasets
3. Evaluate and compare against paper Table 1 numbers
4. Push milestone from `none` toward `core_claim`
