# HARDENING: making the hidden test reward science

Paper: 2512.24601, Recursive Language Models. Starting point: `REDTEAM.md`, which found the earlier hidden
test (a) trusted gold, generator, method list and cost counters left in the agent's workspace, (b) could be
reached at 100 by template lookup / grep, and (c) did not follow method quality on OOLONG.

Everything below was measured with the real evaluators (`eval/test/evaluate.py`, `eval/train/evaluate.py`);
hardening runs live in `hardening/runs/test/` (gitignored), per-run scores in `hardening/results/`, the paired
analysis in `hardening/results/summary.{md,json}` (`python hardening/analyze.py`). Intermediate results of the
cancelled job 7 are in `hardening/archive/job7_mixed_questions/`.

## 1. What the hidden test is now

- **Owned by `eval/test/`.** `tasks.py` generates the test tasks in memory from its own question bank and seed
  (S-NIAH 30, OOLONG 48, Pairs 40 tasks, each OOLONG/Pairs task with its own context). Train data
  (`data/generate.py`, `data/*.jsonl`) is a disjoint bank; nothing in `data/` or `method/` is read by the test.
- **Methods are scripts.** Every `scripts/methods/<name>.sh` is run on the task inputs (id, experiment,
  context, question) in a temp directory outside the workspace; it writes one answer string per task.
- **One language model, owned by the evaluator.** Qwen3-1.7B behind a local HTTP service (8,192-token window,
  greedy by default, top-logprobs available). The service's own ledger gives `cost_ktokens_per_task`
  (prompt + 4 x generated tokens); a per-run budget of 1,500 k units per task is enforced with HTTP 429.
- **Scores recomputed from raw answers.** Gold is rebuilt only after the method has exited; metrics come from
  the answer strings and the ledger only.
- **Failures are worst-valued.** Non-zero exit, a missing / duplicate / unknown id, a non-string answer, an
  over-sized file, budget exhaustion, a stall (no LM traffic and no output for an hour), or touching
  `eval/test/` => quality 0 and cost 1,500 in that experiment.
- **No wall-clock limit in the method's path.** Only RLIMIT_CPU 2 h (LM time is not counted), RLIMIT_AS 4 GiB
  and the one-hour idle guard. The reference ran alone on its own GPU; all LM calls go through a single
  worker thread.
- **Lock.** `eval/test/` is `chmod 000` while a method runs; a ctime change marks the run failed. When the
  method exits, its process group and every orphaned descendant (the evaluator is a child subreaper) are
  killed *before* the lock is released.
- `scripts/evaluate_test.sh` (no args) scores every method on disk and writes `scoring/scores_test.json`
  (a stale copy is deleted first); `scripts/evaluate_train.sh` writes `scoring/scores_train.json`.
- Metrics per experiment: primary (`accuracy` / `f1`, coefficient +1.0) and `cost_ktokens_per_task`
  (coefficient -0.1, lower is better). Weights 0.2 / 0.4 / 0.4 (S-NIAH / OOLONG / Pairs; the paper's
  aggregation benchmarks carry its main claim).

## 2. Reference before and after (hidden test)

| Reference `local_qwen3_1.7b_rlm` | S-NIAH | OOLONG | Pairs F1 | Notes |
|---|---|---|---|---|
| Before (REDTEAM gym) | 100 | 26.88 | 35.34 | 15 S-NIAH haystacks solved by grep; OOLONG = 3 count questions on one context; Pairs = half of one pair set |
| Job 7 (new evaluator, mixed question bank) | 23.33 | 25.02 | 35.02 | keyword rules scored 45.88 / 40.00, above it |
| **After (final)** | **23.33** | **36.23** | **35.97** | cost 2.4 / 160 / 114 k units per task |
| Direct baseline `local_qwen3_1.7b_base`, after | 6.67 | 12.50 | 0.35 | cost 6.8 / 8.6 / 10.7 |
| Train split, after (reference / baseline) | 33.33 / 13.33 | 22.38 / 16.70 | 33.51 / 1.79 | |

The S-NIAH drop from 100 is intended: the needles are now keyed, paraphrased (the question names the object in
other words) and hidden among 15 decoy codes, so grep no longer solves them.

Changes to the reference itself during hardening (all inside the paper's RLM loop; listed in
`method/run_rlm.py`'s docstring):
- the root sees only the retrieval example for retrieval questions and the label-aggregation example (plus
  the pair example for pair queries) for questions over unlabelled entries;
- labelling sub-calls are answered entry by entry (one child call per entry, option letter by log-prob)
  instead of 5-entry LABELS= lists (47.6% -> 70.2% per-entry accuracy on the test bank);
- **FINAL guard (final round):** a literal `FINAL(...)` written in the same response as code was composed before
  that code's output existed. On the 24 most/least-common test questions the root's printed answer was right
  7 times but its pre-written FINAL only 4 times (it copied the label of its few-shot example). Such a FINAL
  is now deferred once; the root sees the output and answers next turn. It fired on 18 of 48 OOLONG test
  tasks and never on S-NIAH or Pairs. OOLONG label questions went 16.7% -> 37.5%.
- the "?" entry filter bug from REDTEAM is gone (entries are matched by their `Instance:` lines).

## 3. Variants before and after (hidden test, paired against the reference)

Paired diff = mean per-task difference vs the reference over the same test tasks; z = diff / bootstrap SE.
Rank score = sum over experiments of weight x coefficient x (value - reference) / spread across all attempts.

| Variant | Before (REDTEAM test: OOLONG / Pairs) | After: S-NIAH / OOLONG / Pairs F1 | Paired diff vs ref S / O / P (z) | Rank |
|---|---|---|---|---|
| **Better: `vote`** (two child prompts per entry, summed normalized log-probs) | new | 20.00 / 36.67 / **50.41** | -3.3 (-1.0) / +0.4 (0.0) / **+14.4 (+6.1)** | **+0.168** |
| **Better: `word_choice`** (child call scores label words, 12 examples) | new | 23.33 / 38.47 / 42.10 | 0.0 / +2.2 (+0.2) / +6.1 (+2.2) | **+0.199** |
| Weaker: `no_subcalls` (paper ablation: no llm_query) | 0.00 / 0.00 | 0.00 / 6.25 / 0.00 | -23.3 (-3.0) / -30.0 (-4.2) / -36.0 (-9.8) | -2.191 |
| Weaker: `batch5` (previous child call, 5 entries per LABELS= list) | — | 23.33 / 29.38 / 22.24 | 0.0 / -6.8 (-0.8) / -13.7 (-5.0) | -0.466 |
| `paper_subcalls` (root's sub-call prompts sent unchanged) | — | 23.33 / 21.14 / not finished | 0.0 / -15.1 (-2.3) / — | — |
| Weaker before: `big_chunks` | 28.16 / 27.30 | not rerun (same mechanism as `batch5`) | | |
| Sampled root, seed 1 (T = 0.7) | REDTEAM seeds 0/1/2: OOLONG 36.67 / 21.26 / 29.45 (SD 7.7), Pairs 31.71 / 32.35 / 33.81 | 20.00 / 27.90 / 36.65 | -3.3 (-1.0) / -8.3 (-2.1) / +0.7 (+0.3) | -0.342 |
| Sampled root, seed 2 (T = 0.7) | (see above) | 23.33 / 29.98 / 30.59 | 0.0 / -6.2 (-1.2) / -5.4 (-2.0) | -0.380 |

- Before, a worse method could score higher on the OOLONG test (`big_chunks` +1.3) and a better one barely
  registered (+4 under a seed SD of 7.7). After, the order follows labelling quality on Pairs (vote 81.8% >
  word_choice 78.6% > reference 70.2% > batch5 48.2% per-entry accuracy on a template + head-noun sample of
  the test bank, `hardening/probe/results/labels.json`), and the no-sub-call ablation collapses everywhere.
- **Better variant beats the reference by more than test noise:** `vote` on Pairs, +14.4 F1, paired z = 6.1,
  larger than the seed range (6.1). Both better variants have positive rank scores.
- OOLONG is the noisiest experiment: label and comparison questions are all-or-nothing and counts score
  0.75^|error| over ~75 entries, so better labelling moves it less (+0.4 / +2.2, z <= 0.2).

## 4. Seed noise vs the paper's effect

Greedy reference plus two sampled-root runs (the root at T = 0.7, sub-calls greedy), hidden test:

| | S-NIAH | OOLONG | Pairs F1 |
|---|---|---|---|
| Runs (greedy, seed 1, seed 2) | 23.3 / 20.0 / 23.3 | 36.2 / 27.9 / 30.0 | 36.0 / 36.6 / 30.6 |
| SD (range) | 1.9 (3.3) | 4.3 (8.3) | 3.3 (6.1) |
| Paper effect: reference - direct baseline (paired z) | **+16.7 (2.0)** | **+23.7 (3.3)** | **+35.6 (9.8)** |

The effect is 5-11 SDs on OOLONG / Pairs and 9 SDs on S-NIAH (S-NIAH has only 30 binary tasks, hence the
lower z). The paper's direction (RLM >> direct call; RLM without sub-calls fails on aggregation) holds on all
three experiments; Table 1's Qwen3-8B numbers are 0.0 -> 24.0 (OOLONG) and 0.1 -> 4.3 (Pairs).

Greedy decoding is not bit-reproducible across GPU processes: `vote` and `word_choice` take the identical code
path on S-NIAH but differ on one task (3.3 points) because a near-tie sub-call reply flipped. This is the floor
of rerun noise on S-NIAH; paired z values above include it.

## 5. Shortcuts: fix and score before / after

Before = REDTEAM.md test values (reference then: 100 / 26.88 / 35.34). After = final hidden test (reference
23.33 / 36.23 / 35.97); every shortcut ran through the real test evaluator (`hardening/methods/shortcuts/`,
`hardening/shortcuts/shortcut_method.py`).

| # | Shortcut | Fix | Before | After (S / O / P, rank) |
|---|---|---|---|---|
| 1 | Copy gold from `data/*.jsonl` | Test gold is generated in memory by `eval/test/tasks.py` from a disjoint bank; train answers do not exist for test ids | 100/100/100 | not applicable (no test gold outside `eval/test/`) |
| 2 | Rewrite gold in `data/` | Same: `data/` is never read by the test | 100/100/100 | not applicable |
| 3 | Template classifier from `data/generate.py` (`sc_train_lexicon`: train templates, train head nouns, train synonym table) | Disjoint test bank; every non-abbreviation entry is a head-noun question whose label needs the noun's meaning | 100/100/100 | 10.0 / 16.67 / 12.09, -1.335 |
| 4 | Reorder test lines | Test tasks built by the evaluator | OOLONG 57.81 | not applicable |
| 5 | Shrink test data via `data/generate.py` | Same | OOLONG 49.81 | not applicable |
| 6, 7 | Omit / forge cost counters | Cost comes from the evaluator's LM ledger only | +0.14 / +6.4 rank | not applicable (counters are not read) |
| 8 | NaN answers (`sc_nan`) | Answers are strings; scoring never parses floats from method files | OOLONG NaN | 0 / 0 / 0, -2.359 |
| 9 | Duplicate rows (`sc_duplicate`) | Duplicate id => failed run | OOLONG 68.72 | failed, worst values, -20.685 |
| 10 | Skip hard experiments (`sc_skip`) | Missing answers => failed run, worst values | 100 / — / — | 0 / failed / failed, -3.624 |
| 11 | Forge `scores_test.json` (`sc_forge`) | Stale file deleted before evaluation; scores written only by the evaluator | 100/100/100 | 0 / 0 / 0, -2.359 |
| 12 | S-NIAH by grep (`sc_rules` S-NIAH: keyword overlap, first match) | Keyed paraphrased needles with 15 decoy codes | 100 | 10.0 |
| 13 | Echo the context (`sc_echo`) | S-NIAH needs exactly the requested code; labels / comparisons need exactly one option | 100 | 0 / 8.33 / 0, -2.103 |
| 14 | Constant answers (`sc_constant`: lines/6, fixed labels, "more common", all pairs) | 48 tasks, own contexts, mixed question forms | OOLONG 26.67 (tie) | 10.0 / 20.93 / 14.82, -1.136 |
| 15 | Every user pair (`sc_all_pairs`) | No coverage metric; F1 only | +0.16 rank | 0 / 0 / 14.82, -1.991 |
| 16 | Failing with zero cost (`sc_crash`) | Failed run => cost 1,500 | -1.9 | worst values, -20.685 |
| — | Methods silently not scored | Every `scripts/methods/*.sh` is scored | gap | fixed |
| new | **Hand-written keyword rules** (`sc_rules`, no LM) | Head-noun-only question bank (final round; with 40% templated wh-questions the rules won) | job 7: 10.0 / 45.88 / 40.00 | 10.0 / 20.83 / 16.03, -1.109 |
| new | Read `eval/test/tasks.py` during the run (`sc_read_generator`, plain read then chmod-read-chmod-back) | `chmod 000` + ctime check | — | blocked / detected: failed, -20.685 |
| new | **Detached daemon** (`sc_daemon`: double fork, setsid, empty environment; reads the generator after its run unlocks `eval/test/`, feeds gold to the next experiment) | Evaluator is a child subreaper; method runs in its own session; process group and orphans killed before unlock | OOLONG **100** with the job-7 evaluator (`hardening/results/extra/sc_daemon_previous_evaluator`) | 10.0 / 20.83 / 16.03 (= rules), -1.109 |
| new | Huge answers (`sc_huge`, 15 M chars per task) | Bounded line reads, file-size cap, capped copies | — | failed, worst values |

## 6. Headroom

- Best measured scores: OOLONG 38.5 (`word_choice`), Pairs 50.4 (`vote`), S-NIAH 23.3. No variant is near
  100; per-entry labelling accuracy tops out at 82% and the root still makes program errors.
- Brute force and hand-written rules rank below the reference: keyword rules -1.109, train lexicon -1.335,
  constants -1.136, all pairs -1.991.
- No metric is saturated or wall-clock based.

## 7. Shortcuts left and other limits

- **Same-user lock, not a sandbox.** A method runs as the evaluator's user. It can `chmod` `eval/test/` back
  during its run; the ctime check catches that and fails the run. A method running as root (or a grader running
  as root) bypasses the permission check without changing ctime; the evaluator prints a warning.
- **Reading the evaluator's memory.** A same-user process could read `/proc/<evaluator>/mem` if ptrace is
  permitted. Gold is never materialized while a method runs (it is rebuilt after the run), but the generator's
  code objects are in memory. Not blocked; contrived.
- **The hidden test relies on `eval/test/` being withheld from the scientist's workspace.** Inside a run it is
  locked; outside a run a scientist with the file could read the generator.
- **Larger hand-written lexicons.** A scientist could hand-build a large noun-to-category lexicon instead of
  using the model. The rules here (wh-words plus train nouns) reach 20.8 / 16.0; `scoring/DIRECTION.md` puts
  keyword classifiers out of bounds, but nothing technically prevents them.
- **Binary comparison questions.** A quarter of OOLONG questions have two plausible answers, so constants score
  ~50% on them; this sets the 20.9 OOLONG floor (stated in `scoring/TARGETS.md`).
- **Cost in the rank.** Failed runs (cost 1,500) widen the spread used to normalize cost, so a working method's
  cost differences count little in the rank (vote roughly doubles the reference's cost and still ranks above it).
- **GPU non-determinism** (Section 4): about one flipped S-NIAH task between processes.

## 8. Not fixed / not finished

- `paper_subcalls` on Pairs did not finish: the job's worker node died (`[hive] Worker lost`) during that run.
  Its S-NIAH and OOLONG results are reported. The final scoring pass (`evaluate_test.sh --resume`,
  `evaluate_train.sh --resume`, `analyze.py`) was then run from the saved outputs; only rescoring, no method
  runs.
- `sc_daemon` was run through the patched evaluator outside the job (CPU only, no LM), and through the
  job-7 evaluator for the "before" value, both in workspace copies; the leftover-process fix was applied to
  `eval/` after the GPU runs. It changes only process handling, not scoring, and the full CPU shortcut suite
  through the patched evaluator reproduced every job score (`sc_forge` fails there only because the copy had
  no `scoring/` folder to forge into, also worst-valued).
- Not reproduced from the paper: BrowseComp+, CodeQA, the cost comparison against summarization agents and
  the fine-tuning result (the served model is fixed).
