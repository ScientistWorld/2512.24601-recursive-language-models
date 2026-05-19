# Scientist Constraints

## Model
The scientist must use Qwen3-1.7B (or equivalent 1-2B parameter model from the Qwen3 family) loaded via the HuggingFace transformers pipeline. The model must be loaded from `/home/user/shared/models/Qwen3-1.7B`. The scientist may NOT use a larger model (e.g., Qwen3-8B, Qwen3-470B, or any model >3B parameters). The paper's contribution is the RLM scaffold methodology, not the model — using a larger model would trivially improve results without demonstrating methodology.

## Data
The scientist must use the provided synthetic datasets in `/home/user/data/`:
- `sniah.jsonl`: 30 S-NIAH instances at 3 length scales
- `oolong.jsonl`: 10 OOLONG aggregation instances (scaled ~40K chars each for the local Qwen3-1.7B gym)
- `oolong_pairs.jsonl`: 20 OOLONG-Pairs instances (~32K chars each)

No external long-context datasets may be used. The scientist may generate additional synthetic data following the same format and problem structure, but may not use pre-existing benchmarks (RULER, LongBench, etc.).

## Evaluation Protocol
Evaluation must be run via `scripts/evaluate.sh`, which reads from `scoring/reference.json` and writes to `scoring/scores.json`. The scientist must not modify the evaluation code to make results look better.

## Compliance Checklist
- [ ] Using Qwen3-1.7B (≤3B params) as the LLM — not a larger model
- [ ] Model loaded via transformers AutoModelForCausalLM from /home/user/shared/models/Qwen3-1.7B
- [ ] Datasets from /home/user/data/ only — no external benchmarks
- [ ] Evaluation run via scripts/evaluate.sh without modification
