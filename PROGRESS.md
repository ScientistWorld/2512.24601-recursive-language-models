# Progress

## What Works (Workspace Complete - Verified by Audit)

- Paper thoroughly analyzed and key components identified
- RLM repository cloned from GitHub (alexzhang13/rlm) — the official implementation
- Synthetic datasets generated: S-NIAH (30 tasks), OOLONG (10 tasks), OOLONG-Pairs (20 tasks)
- RLM method implementation using vLLM-served Qwen3-1.7B
- Baseline (direct model calls) implementation
- Evaluation metrics: S-NIAH accuracy, OOLONG score (0.75^|y-y_hat|), OOLONG-Pairs F1
- All shell scripts created (evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh)
- Briefing files completed (problem.md, evaluation.md, method.md, overview.md)
- scoring/reference.json with paper-reported numbers from Table 1
- TARGETS.md, CONSTRAINTS.md, DIRECTION.md, EXPERIMENTS.md completed
- Qwen3-1.7B model confirmed at /home/user/shared/models/Qwen3-1.7B/

## Audit Findings (2026-04-08)

**Implementation is REAL and COMPLETE**:
- Uses the actual RLM library from the paper's official repo
- Algorithm matches Paper's Algorithm 1:
  - REPL environment with prompt as variable
  - `llm_query()` function for recursive sub-calls
  - `FINAL(answer)` extraction
  - Iterative code generation and execution
- Key design choices present:
  - Prompt NOT in LLM context (loaded into REPL as variable)
  - Symbolic recursion (sub-calls in loops, conditionals)
  - Unbounded outputs via REPL variables

**Evaluation is HONEST**:
- `scoring/scores.json` does not exist (no runs yet)
- Evaluation code follows paper's metrics exactly
- No hardcoded values found

**Deliverables**:
- All documentation and scripts complete
- Only missing: actual experiment results (container never built)

## Attempt 2 (2026-04-08)

**New Approach**: Switched to Fedora base image from `registry.fedoraproject.org/fedora:latest`

**Rationale**:
- Previous agent tried 10+ different base images/registries, all failed
- Fedora registry verified to return proper OCI manifests from this node
- Different CDN/registry infrastructure than previously tried options

**Status**: Awaiting container build

## Results

None yet — awaiting successful container build.

## Remaining

1. Awaiting container build success with Fedora base image
2. Run GPU job to validate RLM pipeline works end-to-end
3. Run baseline and RLM experiments on all three datasets
4. Compare reproduced numbers against paper's Table 1

## Issues

**Previous Agent Issues**:
- Container build failed 10 consecutive times due to registry connectivity issues on build workers
- All classified as `transient_external` (infrastructure, not workspace)
- Multiple registries tried: Docker Hub, GCR mirror, Red Hat UBI8

**Current Status**:
- Switched to Fedora registry which returns proper manifests
- Commit pushed to GitHub
- Job submitted

## Deviations from Paper

1. **Model**: Paper uses GPT-5 (closed, paid API) and Qwen3-Coder-480B. We use Qwen3-1.7B via vLLM.
2. **No fine-tuning**: We reproduce the RLM scaffold method only, not fine-tuned RLM-Qwen3-8B.
3. **Dataset size**: Smaller synthetic datasets than paper (30/10/20 vs 50/50/20).

**Note**: Deviations are design choices for resource constraints. The core RLM algorithm is implemented correctly.
