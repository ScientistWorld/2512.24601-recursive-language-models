# Evaluation Targets

## Primary: sniah_retrieval
S-NIAH (Single Needle-in-a-Haystack): Retrieve a specific hidden fact embedded in a large corpus of unrelated text at various length scales (8K, 32K, 128K tokens).
- **Metric**: accuracy (higher is better)
- **Constraint metric**: model_params_B (lower is better; keep the model at Qwen3-1.7B scale for reproduced scores)
- **Baseline target**: <10% accuracy (base Qwen3-8B fails on long contexts)
- **Method target**: >20% accuracy (RLM should substantially outperform baseline)

## Primary: oolong_aggregation
OOLONG (trec_coarse split): Semantically transform and aggregate entries in a large document (~131K chars). Requires linear O(N) processing of all entries.
- **Metric**: accuracy (higher is better)
- **Constraint metric**: model_params_B (lower is better; prevents substituting a larger model for the method)
- **Baseline target**: ~0% accuracy (base model fails)
- **Method target**: >20% accuracy

## Primary: oolong_pairs
OOLONG-Pairs: Pairwise aggregation over all entries (~32K chars). Requires quadratic O(N^2) processing of all entry pairs.
- **Metric**: F1 score (higher is better)
- **Constraint metric**: model_params_B (lower is better; prevents substituting a larger model for the method)
- **Baseline target**: ~0% F1 (base model fails)
- **Method target**: >3% F1
