# Evaluation Targets

## Primary: sniah_retrieval
S-NIAH (Single Needle-in-a-Haystack): Retrieve a specific hidden fact embedded in a large corpus of unrelated text at various length scales (8K, 32K, 128K tokens).
- **Metric**: accuracy (higher is better)
- **Baseline target**: <10% accuracy (base Qwen3-8B fails on long contexts)
- **Method target**: >20% accuracy (RLM should substantially outperform baseline)

## Primary: oolong_aggregation
OOLONG (trec_coarse split): Semantically transform and aggregate entries in a large document (~131K chars). Requires linear O(N) processing of all entries.
- **Metric**: accuracy (higher is better)
- **Baseline target**: ~0% accuracy (base model fails)
- **Method target**: >20% accuracy

## Primary: oolong_pairs
OOLONG-Pairs: Pairwise aggregation over all entries (~32K chars). Requires quadratic O(N^2) processing of all entry pairs.
- **Metric**: F1 score (higher is better)
- **Baseline target**: ~0% F1 (base model fails)
- **Method target**: >3% F1

## Ablation: rlm_vs_no_recursion
Compare RLM (with llm_query sub-calls) vs RLM without sub-calls. The recursive sub-calling capability should provide substantial gains on information-dense tasks.
- **Metric**: accuracy improvement from adding sub-calls
- **Expected**: RLM with sub-calls outperforms RLM without by 10-60% on OOLONG/OOLONG-Pairs