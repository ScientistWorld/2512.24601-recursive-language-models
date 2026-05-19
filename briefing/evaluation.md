# Evaluation

This file defines the benchmark metrics and evaluation protocol without assuming any particular solution method.

## Metrics

**S-NIAH retrieval**: Accuracy is the fraction of examples where the system returns the hidden fact exactly or semantically equivalently. The full paper varies input length from 2^13 to 2^18 tokens; the local gym uses 30 generated instances across three length scales.

**OOLONG aggregation**: Numeric answers are scored as `100 * 0.75^abs(predicted - gold)`. Non-numeric answers are scored by exact match. The task requires information from all entries in a long document, so a partial reading strategy should not score well.

**OOLONG-Pairs**: Pairwise answers are scored by F1 over canonical unordered user-ID pairs. Precision and recall are also reported to expose degenerate systems that over-predict or under-predict pairs.

**Constraint metrics**: Every scored experiment reports model size, generated token count, root model calls, sub-call count, and coverage. These metrics prevent improvements from being judged without regard to resource use or missing outputs.

## Reference Targets

The paper's main reported targets include:

- **S-NIAH**: Figure 1 shows the target system maintaining near-perfect retrieval across the plotted long-context scales, while direct single-call prompting is unstable at long lengths.
- **OOLONG, Qwen3-8B**: Table 1 reports 0.0 for direct prompting and 24.0 for the target system on `trec_coarse`.
- **OOLONG-Pairs, Qwen3-8B**: Table 1 reports 0.1 F1 for direct prompting and 4.3 F1 for the target system.

The local reproduction uses Qwen3-1.7B and scaled synthetic datasets to fit the available compute budget. Scores are therefore not expected to match the full paper numerically, but they should preserve the same comparisons: the evaluated system should beat a direct single-call baseline while staying within the fixed model-size constraint.

## Evaluation Protocol

1. Run a candidate method to produce JSON result files under `checkpoints/` or another results directory.
2. Run `scripts/evaluate.sh [results_dir]`.
3. The evaluator reads method outputs, attaches trusted labels from `data/`, computes metrics, and writes `scoring/scores.json`.
4. Compare primary metrics against the baseline rows and inspect constraint metrics for resource trade-offs.
5. For train/test verification, use `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; both evaluate existing method outputs and do not retrain a method.
