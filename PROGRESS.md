# Progress

## What Works

- Paper thoroughly analyzed and key components identified
- RLM repository cloned from GitHub (alexzhang13/rlm)
- Synthetic datasets generated: S-NIAH (30 tasks), OOLONG (10 tasks), OOLONG-Pairs (20 tasks)
- RLM method implementation using vLLM-served Qwen3-1.7B
- Baseline (direct model calls) implementation
- Evaluation metrics: S-NIAH accuracy, OOLONG score (0.75^|y-y_hat|), OOLONG-Pairs F1
- All shell scripts created (evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh)
- Briefing files completed (problem.md, evaluation.md, method.md, overview.md)
- scoring/reference.json with paper-reported numbers from Table 1

## Results

Not yet run. Pending GPU job submission.

## Remaining

- Await container build success (using NGC registry to bypass Docker Hub rate limit)
- Run GPU job to validate RLM pipeline works end-to-end
- Run baseline and RLM experiments on all three datasets
- Compare reproduced numbers against paper's Table 1
- (DONE) TARGETS.md, CONSTRAINTS.md, DIRECTION.md, EXPERIMENTS.md filled in

## Issues

- Docker Hub unauthenticated rate limit exceeded on build workers (200 pulls/6hr per IP)
  - **Fix**: Changed `container.def` to use `nvcr.io/nvidia/cuda:12.4.0-runtime-ubuntu22.04` (NVIDIA NGC registry, no auth required for public images)
  - Updated PROGRESS.md, CONSTRAINTS.md, DIRECTION.md, TARGETS.md, EXPERIMENTS.md
- Git operations required `GIT_MMAP_SIZE=1` workaround due to slow network filesystem
- Qwen3-1.7B model confirmed at /home/user/shared/models/Qwen3-1.7B/
- RLM repo confirmed at /home/user/method/rlm_repo/
- Container build submitted — awaiting first successful build

## Deviations from Paper

1. **Model**: Paper uses GPT-5 (closed, paid API) and Qwen3-Coder-480B (too large for available resources). We use Qwen3-1.7B via vLLM as a smaller, locally-servable substitute.
2. **Model size**: Paper's fine-tuned RLM-Qwen3-8B uses 300 H100-hours of training. We skip fine-tuning and use the base Qwen3-1.7B.
3. **Sub-call model**: Paper uses RLM(GPT-5-mini) for sub-calls when using GPT-5 as root. We use the same model for both root and sub-calls.
4. **Dataset size**: Paper uses 50 S-NIAH tasks, 50 OOLONG tasks, 20 OOLONG-Pairs tasks. Our synthetic datasets have 30, 10, and 20 respectively.
5. **No fine-tuning**: We reproduce the RLM scaffold method only, not the fine-tuned RLM-Qwen3-8B results.

The core algorithm (RLM with REPL + recursive sub-calls) is implemented identically to the paper's approach.
