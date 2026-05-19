# Evaluation Targets

## Primary: sniah_retrieval
S-NIAH (Single Needle-in-a-Haystack): Retrieve a specific hidden fact embedded in a large corpus of unrelated text at various length scales (8K, 32K, 128K tokens).
- **Metric**: accuracy (higher is better)
- **Constraint metrics**: model_params_B (lower is better; keep the model at Qwen3-1.7B scale for reproduced scores), generated_tokens_avg, root_calls_avg, sub_calls_avg
- **Baseline target**: <10% accuracy (base Qwen3-8B fails on long contexts)
- **Method target**: >20% accuracy (RLM should substantially outperform baseline)

## Primary: oolong_aggregation
OOLONG (trec_coarse split): Semantically transform and aggregate entries in a long document. The local reproduced setting uses a scaled ~40K-character context (~10K estimated tokens), which still exceeds the model window and requires linear O(N) processing of all entries.
- **Metric**: OOLONG numerical accuracy, averaged as `100 * 0.75^abs(predicted - gold)` for count answers (higher is better)
- **Constraint metrics**: model_params_B (lower is better; keep the model at Qwen3-1.7B scale for reproduced scores), generated_tokens_avg, root_calls_avg, sub_calls_avg
- **Baseline target**: 0% or near 0% accuracy from direct context stuffing
- **Method target**: clear positive score over baseline while preserving the same model-size constraint and recording recursive sub-call cost

## Future Expansion: oolong_pairs
OOLONG-Pairs: Pairwise aggregation over all entries (~32K chars). Requires quadratic O(N^2) processing of all entry pairs.
This is implemented in the data and evaluator, but it is not included in the current reproduced `scores.json`. Add it to TARGETS only after a successful run writes corresponding baseline and method scores.
