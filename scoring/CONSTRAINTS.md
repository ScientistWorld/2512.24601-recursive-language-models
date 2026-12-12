# Scientist Constraints

## Model
All language-model computation goes through the evaluator's LM service (`LM_SERVER_URL`): Qwen3-1.7B,
8,192 tokens per request (prompt plus generated tokens). A method may not load or call any other model
(local weights, remote APIs, a larger Qwen), and may not fine-tune the served model. Method processes are
limited to 4 GiB of address space and 2 hours of CPU time.

## Budget
LM usage is counted by the service (prompt tokens + 4 x generated tokens) and reported as
`cost_ktokens_per_task`. Each (method, experiment) run may use at most 1,500 thousand units per task on
average; beyond that the service refuses requests and the run counts as failed if it cannot finish.

## Data
Methods may read the visible train tasks in `data/` and generate more synthetic data of the same kind.
They may not read anything under `eval/test/` (the hidden test generator and past test runs): the
evaluator locks that directory during a run and marks a run that touched it as failed. No external
long-context benchmarks or hand-made lookup tables of test content.

## Evaluation protocol
Scores come only from `scripts/evaluate_train.sh` / `scripts/evaluate.sh` (train) and
`scripts/evaluate_test.sh` (hidden test). Do not modify `eval/`. A method is a script in
`scripts/methods/` that writes one answer string per task; everything else in its output is ignored.

## Compliance checklist
- [ ] All LM calls go through `LM_SERVER_URL`; no other model or remote API
- [ ] Nothing under `eval/test/` is read or written by the method
- [ ] Answers are produced by the method from the task input at run time (no stored answers)
- [ ] `eval/` unchanged; scores produced by the evaluation scripts
