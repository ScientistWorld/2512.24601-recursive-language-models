# Evaluation Targets

All numbers: Qwen3-1.7B served by the evaluator (8,192-token window), greedy decoding. Hidden test from
`scoring/scores_test.json` (30 / 48 / 40 tasks), train from `scoring/scores_train.json` (15 / 24 / 20).
Every experiment reports its primary metric (higher is better) and `cost_ktokens_per_task` (LM usage per
task in thousands of prompt + 4 x generated tokens, lower is better).

## Primary: sniah_retrieval (weight 0.2)
Keyed retrieval of one 7-digit code among 16 in 8K / 32K / 128K-token haystacks; the question paraphrases
the target's description.
- **Metric**: `accuracy`; constraint metric `cost_ktokens_per_task`
- **Direct baseline** (`local_qwen3_1.7b_base`): 6.67 test / 13.33 train
- **Reference** (`local_qwen3_1.7b_rlm`): 23.33 test / 33.33 train, cost 2.4
- **Target**: beat the direct baseline under the same model and window; LM-free keyword matching scores 10.0

## Primary: oolong_aggregation (weight 0.4)
Counts, most / least common label and label comparisons over ~450 unlabelled entries (~10K tokens, longer
than the window); the label of every entry has to be inferred from its meaning.
- **Metric**: `accuracy` (count: `100 x 0.75^|error|`; label / comparison questions: exact); constraint
  metric `cost_ktokens_per_task`
- **Direct baseline**: 12.50 test / 16.70 train
- **Reference**: 36.23 test / 22.38 train, cost 160
- **Target**: beat the direct baseline; constant answers score 20.9 and LM-free keyword rules 20.8 on the
  test, so useful methods must clear that floor

## Primary: oolong_pairs (weight 0.4)
All user pairs whose entries jointly satisfy a label-based condition (the paper's 20 query structures),
~300 entries from 100 users.
- **Metric**: `f1` over unordered user-ID pairs; constraint metric `cost_ktokens_per_task`
- **Direct baseline**: 0.35 test / 1.79 train
- **Reference**: 35.97 test / 33.51 train, cost 114
- **Target**: beat the direct baseline; listing every pair scores 14.8 and keyword rules 16.0 on the test

## Paper values (Table 1, Qwen3-8B; Figure 1, GPT-5)
OOLONG trec_coarse 0.0 (base) -> 24.0 (paper's system); OOLONG-Pairs 0.1 -> 4.3 F1; S-NIAH near 100 for
GPT-5 at short lengths. The gym is scaled (smaller model, 8K window, synthetic data); the comparison that
must hold is the direction: the long-context system beats the direct baseline on all three experiments.
