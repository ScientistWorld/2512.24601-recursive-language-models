# Overview

- **Paper ID:** 2512.24601
- **Title:** Recursive Language Models
- **Domain:** Large Language Models / Long-Context Processing
- **TL;DR:** RLMs treat long prompts as external environment variables and enable LLMs to recursively call themselves on programatically constructed slices, achieving strong performance on 10M+ token inputs.

## Short Summary

This paper introduces Recursive Language Models (RLMs), an inference-time paradigm that offloads arbitrarily long prompts into a Python REPL environment as a variable, allowing the LLM to write code for examining, decomposing, and recursively querying itself on slices of the input. Unlike approaches that put the full prompt in the LLM context (causing context rot) or use lossy compression, RLMs maintain dense access to the entire context. The authors demonstrate RLMs on GPT-5 and Qwen3-Coder-480B across four long-context benchmarks (S-NIAH, BrowseComp-Plus, OOLONG, OOLONG-Pairs), showing substantial gains over base models and common baselines at comparable cost. They also fine-tune Qwen3-8B on 1,000 RLM trajectories for a 28.3% average improvement.

## Key Results

- RLM(GPT-5) achieves 62% on CodeQA, 91.3% on BrowseComp+ (1K docs), 56.5% on OOLONG, and 58% on OOLONG-Pairs, substantially outperforming base GPT-5 and other agent scaffolds
- Base frontier models degrade severely on long-context tasks while RLMs maintain strong performance from 8K to 10M+ tokens
- RLMs are 2-3x cheaper than summarization agents while outperforming them across all tasks
- Fine-tuned RLM-Qwen3-8B (1,000 training samples) outperforms base Qwen3-8B by 28.3% on average

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Large language models (LLMs) have fixed context windows and exhibit quality degradation ("context rot") as prompts grow longer. How can an LLM system process arbitrarily long inputs (10M+ tokens) without copying the full prompt into the LLM's context window?

The core challenge: existing approaches either (a) put the full prompt in context causing degradation, (b) use lossy compression losing fine details, or (c) are limited by the LLM's output length. A solution must enable dense, fine-grained access to arbitrarily long contexts while producing unbounded-length outputs.

## Why It Matters

LLMs are increasingly used for long-horizon tasks processing tens of millions of tokens. Current methods break down for inputs beyond the context window or suffer severe quality degradation. A solution would enable LLMs to handle arbitrary-length documents, code repositories, conversation histories, and agent trajectories — a fundamental capability for real-world deployment.

## Success Criteria

A successful solution should:
- Process inputs far beyond the LLM's native context window (10M+ tokens)
- Maintain strong quality even as input length grows
- Enable dense access to the full context (not just summarized/compressed excerpts)
- Handle tasks requiring semantic aggregation over entire documents
- Produce outputs longer than the LLM's native output limit
- Scale to quadratic-complexity tasks (processing all pairs of N items)

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

Recursive Language Models (RLMs): an inference-time scaffold that treats the user prompt as part of an external REPL programming environment, enabling the LLM to programmatically examine, decompose, and recursively call itself over slices of the input.

## Approach

**Core insight**: Instead of feeding long prompts directly into the LLM context window, offload the prompt as a variable in a persistent REPL environment. The LLM writes Python code to interact with this variable and can invoke sub-LM calls on programmatically constructed slices.

**Algorithm**:
1. Initialize a Python REPL environment with `context` = user prompt, plus an `llm_query()` function for recursive sub-calls
2. Iteratively call the LLM with only metadata about the context (length, chunk sizes)
3. LLM responds by writing Python code wrapped in triple-backtick `repl` blocks
4. Execute code in REPL, capture stdout/variables, append truncated metadata to LLM history
5. Repeat until LLM returns `FINAL(answer)` or `FINAL_VAR(variable_name)`
6. Return the answer

**Key design choices**:
- Prompt is NOT in the root LLM context — it's a variable in the environment
- Symbolic recursion: sub-LM calls are programmatic (in loops, conditionals), not verbalized
- Unbounded outputs: final answer can come from a REPL variable of arbitrary size
- Code execution enables filtering, chunking, and transformation without LLM context

## Main Claims

**Primary**: RLMs can scale to 10M+ token inputs and substantially outperform base LLMs and common long-context scaffolds on diverse tasks while maintaining comparable cost.

**Secondary**:
- The REPL environment (offloading context as variable) is necessary for handling long inputs
- Recursive sub-calling provides strong benefits on information-dense tasks (OOLONG, OOLONG-Pairs)
- RLM performance degrades much more slowly than base LLM as input length increases
- Inference cost remains comparable to base LLM calls
- Fine-tuning a small model (8B) on RLM trajectories yields rapid improvement (28.3% average gain)

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

**S-NIAH (Single Needle-in-a-Haystack)**: Accuracy = fraction of tasks where the model correctly retrieves the specific hidden fact. Scale input lengths from 2^13 (8K) to 2^18 (256K) tokens. Information density scales O(1) with input length.

**OOLONG (trec_coarse split)**: Numerical answers scored as `score(y_hat) = 0.75^|y - y_hat|`. Other answers scored as exact match. Input length ~131K tokens. Requires semantic transformation of every entry, scaling O(N) in processing complexity.

**OOLONG-Pairs**: F1 score over pairwise aggregation answers. Input length 32K tokens. Requires processing all pairs of entries, scaling O(N²) in processing complexity.

## Baselines and Targets

**Paper targets** (Qwen3-8B model, from Table 1):
- S-NIAH: ~4-5% accuracy (base), ~14-26% with the recursive method
- OOLONG: ~0% (base) → ~24% with recursive method
- OOLONG-Pairs: ~0% (base) → ~4-5% with recursive method
- Base models (Qwen3-8B) fail catastrophically on long-context tasks
- The recursive method improves average performance by ~28.3% over base model

## Evaluation Protocol

1. For each task, evaluate the method with the same model at multiple input lengths
2. Compare method performance vs direct model calls (no scaffolding)
3. Report accuracy/F1 at each length scale
4. Compare inference cost (token usage when available)
5. Evaluate on at least 20 instances per task
6. For the ablation (no recursive sub-calls), disable the sub-LM calling capability and measure degradation

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5.2h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 25m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 1.3h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### 2026-04-08 00:34 - none (ATTEMPT 2)
- Previous agent: Container build failed 10 times due to registry connectivity issues
- Audit completed: Workspace code is real and complete
  - RLM library cloned from official repo
  - Synthetic datasets generated (S-NIAH, OOLONG, OOLONG-Pairs)
  - Evaluation metrics implemented correctly
  - All scripts and documentation complete
- New approach: Switched to Fedora base image (registry.fedoraproject.org)
  - Verified Fedora registry returns proper OCI manifests from this node
  - Fedor auses dnf for package management
- Awaiting container build with Fedora base image

### 2026-04-07 23:50 - none (PREVIOUS AGENT - STOP)
- Container build failed 10 consecutive times
- All workspace code is complete: RLM implementation, datasets, evaluation, scoring
- Infrastructure prevents container from building — no further action possible

### 2026-04-05 02:15 - none
- Initial workspace setup
- Paper analysis completed
- RLM repository cloned
- Synthetic dataset generation implemented

</details>

### Iteration 2: glm-5.1
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### 2026-04-08 00:34 - none (ATTEMPT 2)
- Previous agent: Container build failed 10 times due to registry connectivity issues
- Audit completed: Workspace code is real and complete
  - RLM library cloned from official repo
  - Synthetic datasets generated (S-NIAH, OOLONG, OOLONG-Pairs)
  - Evaluation metrics implemented correctly
  - All scripts and documentation complete
- New approach: Switched to Fedora base image (registry.fedoraproject.org)
  - Verified Fedora registry returns proper OCI manifests from this node
  - Fedor auses dnf for package management
- Awaiting container build with Fedora base image

### 2026-04-07 23:50 - none (PREVIOUS AGENT - STOP)
- Container build failed 10 consecutive times
- All workspace code is complete: RLM implementation, datasets, evaluation, scoring
- Infrastructure prevents container from building — no further action possible

### 2026-04-05 02:15 - none
- Initial workspace setup
- Paper analysis completed
- RLM repository cloned
- Synthetic dataset generation implemented

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: error
- **Working time**: 1.0h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-12 10:30] - none
- Previous builds: container.def built successfully but setup.sh timed out (20 min limit)
- Root cause: vLLM is a large package (~1GB) taking too long to install in overlay
- Solution: Removed vLLM dependency. Using HuggingFace transformers pipeline directly instead of vLLM server
- Complete rewrite of `method/run_rlm.py`: now uses `AutoModelForCausalLM` + `AutoTokenizer` directly
- Simplified `setup.sh`: only torch, transformers, utilities (no vLLM, no anthropic)
- Removed server startup code from run.sh (no server needed)
- Submitting with test=true to validate pipeline first

</details>

### Iteration 2: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **Working time**: 2.0h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-14] - none
- Previous session (attempts 1-9): All container build attempts failed
  - 7x /tmp tmpfs (64MB) filled during pip install of PyTorch (~2GB)
  - 1x CUDA base image OOS on build node
  - 1x workspace not accessible in build context (preinstalled copy attempt)
  - Root cause: pip downloads during SIF build go to overlay tmpfs, not host disk
- Key insight from swarm wrapper: setup.sh is intercepted and pip/uv calls get 10min timeout + 3 retries
- New strategy: minimal container.def (no pip), put all pip in setup.sh where swarm wrapper handles timeouts
- Code ready: run_rlm.py (RLM + baseline), generate.py (datasets), eval/metrics.py

### [2026-04-14] - Attempt 10
- container.def: python:3.12-slim-bookworm, no pip, no downloads
- setup.sh: uv pip install --target /opt/pkgs
- Result: FAILED — setup timed out after 1200s. PyTorch (~2GB) download too slow for 20-min setup timeout.

### [2026-04-14] - Attempt 11
- container.def: python:3.12-slim-bookworm, no pip, no downloads (unchanged)
- setup.sh: Copy preinstalled packages from /home/user/environment/preinstalled/ via cp -rT (no network, no pip)
- Result: FAILED — workspace not accessible during build/overlay phase. cp couldn't stat the path.
- Root cause: setup.sh runs inside the overlay build environment where workspace isn't bind-mounted.

### [2026-04-14] - Attempt 12
- container.def: Add %files directive to copy preinstalled packages INTO the SIF during build
- `%files`: /home/user/environment/preinstalled /opt/pkgs (copies from host workspace to container image)
- setup.sh: Just verification (packages already in SIF)
- Key insight: %files runs from host context where /home/user is the actual workspace directory

</details>


---

# Reproduction Milestones

**Current: none**
