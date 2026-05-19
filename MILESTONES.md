# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-19 00:00] - method_runs
- The RLM scaffold runs end-to-end on S-NIAH using Qwen3-1.7B.
- Direct baseline scored 3.3333% accuracy on 30 S-NIAH instances; RLM scored 100.0% using the same model-size constraint.
- A stricter audit found that S-NIAH alone is not enough for `core_claim`; the next job adds a non-retrieval OOLONG aggregation run and token-use scoring.

### [2026-05-19 00:00] - method_runs
- Continuation audit kept the milestone at `method_runs` because no OOLONG artifacts exist yet.
- Fixed evaluation honesty by loading gold answers from `data/*.jsonl` instead of trusting checkpoint output fields.
- Added root-call and sub-call counters for the next RLM run so recursive behavior and cost can be checked directly.

### [2026-05-19 00:00] - method_runs
- Job `d1befcf3-242` produced real OOLONG artifacts but did not support `core_claim`: baseline scored 0.0% and RLM also scored 0.0% on one aggregation task.
- The RLM trace showed actual recursive sub-calls (49), but the sub-call counting protocol under-counted badly, predicting 123 instead of 854.
- Tightened the next OOLONG run by using smaller chunks, explicit `COUNT=<integer>` replies, and Qwen thinking-text stripping before parsing.

## Stop Justification
- Not stopped. The next submitted job tests whether the implementation can support `core_claim` beyond retrieval.
