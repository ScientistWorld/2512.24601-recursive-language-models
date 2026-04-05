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
