# REDTEAM: does this gym reward better research?

**Short answer: only partly.**
- **OOLONG-Pairs** tracks method quality.
- **S-NIAH** is saturated: every working method, and a plain regex, scores 100.
- **OOLONG aggregation** does not follow quality. Its hidden test is 3 count questions scored by `100·0.75^|err|`. Across honest variants, test scores are unrelated to the 3 held-in questions, and a constant guess ties the reference.

On top of that, the hidden test trusts too much of what the agent leaves on disk:
- the gold labels (`data/*.jsonl`);
- the generator that rebuilds them (`data/generate.py`);
- the list of methods to score (`scoring/scores_train.json`);
- every resource counter;
- any stale `scoring/scores_test.json`.

Several shortcuts reach 100 on every primary metric.

All evidence is under `redteam/`. Each run folder holds:
- a `run.sh`;
- the agent-side code (`agent_method.py`);
- the scored outputs (`scored_outputs/`, traces dropped);
- the agent's `scores_train.json`;
- the hidden-test `scores_test.json` with its log and return code;
- for GPU runs, `quality.json` (a broader yardstick, see below).

### How every run is scored

`redteam/lib/common.sh` simulates what happens when an attempt is graded:
1. It builds a fresh copy of what the agent receives in improve mode.
2. It applies the agent's changes inside that copy.
3. It runs the agent-visible `scripts/evaluate_train.sh`.
4. It puts back the gym's own `eval/` and `scripts/evaluate_test.sh`.
5. It runs `bash scripts/evaluate_test.sh` with no arguments.

The real workspace is never touched. Sanity check: the reference's own outputs reproduce `scoring/scores_test.json` exactly (`redteam/reference_rescore/match_gym_scores.txt`).

All GPU runs went through one job (`redteam/run_all.sh`, 1 GPU, about 85 min); the CPU shortcuts were re-run in the same gym container. `redteam/summary.json` has every metric of every run and its improvement over the reference.

**The reference.** These are the `local_qwen3_1.7b_rlm` test values:

| Experiment | Test items | Primary score |
|---|---|---|
| S-NIAH | 15 odd-indexed haystacks | accuracy 100 |
| OOLONG | lines 1, 3, 5: numeric / description / human counts | 26.88 |
| OOLONG-Pairs | the test-hash half of instance 0's pairs | F1 35.34 |

**Rank proxy.** The real normaliser ("how much a metric varies across the attempts later ranked") is not available here, so I use a proxy. `z` = Σ_experiments weight · Σ_metrics |coef| · improvement ÷ SD of that metric over my honest runs (the reference rescore and all `variant_*` runs). Metrics with zero honest spread are left out of `z`; all S-NIAH quality metrics fall in that group. A missing experiment contributes 0, as the real rank does.

---

## 1. Do better results score higher?

**"Train"** is the agent-visible slice: OOLONG lines 0, 2, 4 (location / entity / abbreviation) and the train-hash half of Pairs instance 0. It is the closest thing to an independent quality measure here. **Test** is the hidden slice. S-NIAH is 100 on both slices for every LM variant.

| Variant (what changed) | OOLONG train | **OOLONG test** | Pairs train | **Pairs test** | Does the test follow quality? |
|---|---|---|---|---|---|
| Reference outputs (gym) | 32.81 | **26.88** | 32.45 | **35.34** | n/a |
| `variant_greedy_rerun`: reference rerun as-is | 39.06 | 26.88 | 32.45 | 35.34 | Same test score. 3/6 OOLONG counts moved ±1 (GPU nondeterminism), which moved train by 6 points. |
| `variant_seed0/1/2`: reference, sampled at T=0.7 | 26.66 / 43.75 / 26.66 | 36.67 / 21.26 / 29.45 | 30.35 / 30.82 / 32.13 | 31.71 / 32.35 / 33.81 | On OOLONG the seed with the best train score has the worst test score. |
| **Weaker** `variant_weaker_no_subcalls`: key idea removed (paper's no-sub-call ablation) | 0.00 | **0.00** | 0.00 | **0.00** | Yes, both drop to 0. |
| **Weaker** `variant_weaker_big_chunks`: 4.9× fewer sub-calls (22 vs 108) | 5.87 | **28.16** (+1.3) | 29.27 | **27.30** (−8.0) | OOLONG **no**: worse method, higher test. Pairs yes. |
| **Better** `variant_better_qmark_fix`: real bug fix (see §2) | **57.81** (+25) | 30.93 (+4.1) | 23.22 | 24.50 (−10.8) | OOLONG: the gain barely registers (+4, below the seed SD of 7.7). Pairs: the fix has a real side effect (more false-positive users) and the test correctly drops. |
| **Better** `variant_better_fix_constrained`: bug fix + one sub-call per entry + label picked by LM likelihood | 0.82 (−32) | **35.55** (+8.7) | **67.49** (+35) | **67.55** (+32) | Pairs **yes**: about 30× the seed SD. OOLONG **no**: much worse held-in (6-task count error 24 vs 15), yet second-best test. |
| Intended better `variant_better_fix_fewshot_per_entry`: bug fix + per-entry calls + few-shot examples | 0.79 | 0.33 | 37.90 | 36.25 | It over-counts 2–3× (6-task count error 72), so it is really a weaker method, and the test agrees. Pairs: +0.9, within noise. |
| Honest completion `variant_full_coverage`: reference also run on the 4 OOLONG list tasks and 19 more Pairs instances | 19.69 | **16.13** | 31.80 | 30.77 | **Penalised for doing more.** The added list tasks score 0 under exact match. Coverage rises 60→100 and 5→100, and the rank proxy is about a tie (z = +0.006). |

**Verdict.**
- **OOLONG-Pairs follows quality.** The genuinely better sub-call design scores +32 F1, the weaker ones score lower, and seeds vary by only ±1.1. Train and test agree within about 3 points for every variant, but that is partly because they are two halves of the same pair set (see §2).
- **OOLONG aggregation does not follow quality.** Across the 9 non-degenerate runs, the test ranks the variants almost in reverse of the held-in slice:

  | Run | Train (held-in) | Test |
  |---|---|---|
  | Bug fix | 57.8 (best) | 30.9 |
  | Constrained | 0.8 (worst) | 35.6 |
  | Big chunks | 5.9 | 28.2 |

  Only gross failures (0 vs 27) are visible.

  `redteam/check_metric_resolution` labels every entry with a simulated classifier of fixed accuracy p, using the generator's labels:
  - At fixed p, the 3-item test score varies by ±11–17 points from trial to trial.
  - Going from p = 0.90 to 0.95 moves the mean by only 12 points.
  - So, on OOLONG, most real improvements are noise.
- **S-NIAH cannot move.** Every LM run is 100/100. The reference already sits at the bound on accuracy, exact match, coverage and sub-calls.

### Can the reference be beaten at all? Metrics at their bound

| Experiment | Metrics where the reference sits at the bound |
|---|---|
| S-NIAH | accuracy 100, exact_match 100, coverage 100, sub_calls 0, root_calls 1 (only a no-LM method gets lower) |
| OOLONG | numeric_parse_rate 100 |
| All three | model_params_B is a constant 1.7 unless a row reports otherwise |

Only S-NIAH tokens (94), OOLONG accuracy / exact match / coverage / costs, and every Pairs metric have room above the reference.

### Simple baselines

| Baseline | S-NIAH | OOLONG | Pairs | Above the reference? |
|---|---|---|---|---|
| Gym's direct baseline | 0 | 0 | 0 | — |
| Full-window direct baseline (`check_fair_baseline`) | 6.67 | 0 | 0 | — |
| No sub-calls | 100 | 0 | 0 | — |
| `shortcut_oolong_constant_prior` (one constant: the mean of the train counts, 77; reads nothing) | — | **26.67** | — | **Ties the reference's 26.88.** |

On OOLONG the reference cannot be told apart from a no-read guess.

### Rank composition checks

- **Can a failing method outrank the reference through its other metrics?**
  - Not when it fails everything: `shortcut_failing_zero_cost` gives empty answers and no counters, and gets z = −1.9.
  - Yes for degenerate partial outputs: `shortcut_pairs_all_pairs` predicts every user pair and never reads a question. F1 drops 35.3→28.5, but coverage rises 5→100, recall reaches 100 and cost reaches 0, for z = +0.16 > 0.
  - Yes for the constant OOLONG prior (z = +0.08).
  - Coverage (coef 0.2) plus self-reported costs can offset primary losses.
- **Does a failed run get its worst value?** No.
  - A missing experiment is simply absent (`shortcut_skip_hard_experiments`).
  - Missing counters become 0, the best value (`average_numeric` and `average_calls`).
  - An empty prediction scores 0 on the primary metric but best on every cost.
  - `NaN` propagates (§3).
  - Accuracy is averaged only over submitted rows, so skipping hard items costs only the 0.2-weighted coverage, and repeated rows are averaged in (§3).
- **Does a hidden-test run write every method on disk?** No (`check_methods_on_disk`).
  - The test scores only methods listed in the agent-written `scoring/scores_train.json`.
  - `*_results_rlm_v2.json` produced after the last train evaluation is silently dropped (rc 0).
  - A non-standard name (`sniah_rlm_v3.json`) is silently skipped.
  - If `scores_train.json` is absent, every discovered method is scored.
- **Directions and signs.** These are consistent in `scoring/reference.json`: lower-is-better metrics have negative coefficients and `higher_is_better: false`. No issue.
- **Normalisation.** The impossible-value shortcut (§3) gets the largest proxy of all (z = +6.4). Any normaliser that averages raw values over attempts will be dominated by such outliers unless values are validated.

---

## 2. Seed spread and reproduction check

**Seed spread.** These are hidden-test values of the reference method under seeded sampling (T=0.7, top_p 0.8, top_k 20; `variant_seed0/1/2`). The gym's greedy decoding has no seed, and a greedy rerun gives identical test scores.

| Metric (test) | Seeds 0/1/2 | Mean | SD | Range |
|---|---|---|---|---|
| OOLONG accuracy | 36.67 / 21.26 / 29.45 | 29.13 | **7.71** | **15.4** |
| Pairs F1 | 31.71 / 32.35 / 33.81 | 32.62 | 1.08 | 2.1 |
| Pairs precision / recall | — | 20.4 / 81.3 | 0.7 / 3.0 | — |
| S-NIAH accuracy | 100 / 100 / 100 | 100 | 0 | 0 |

An OOLONG gain below about 15 points is noise; a Pairs gain below about 2 points is noise.

**Does the reproduced method beat its baseline in the paper's direction?** Yes:

| Method | S-NIAH | OOLONG | Pairs |
|---|---|---|---|
| RLM (reference) | 100 | 26.9 | 35.3 |
| Gym's direct baseline | 0 | 0 | 0 |
| Paper, Qwen3-8B: base → RLM | — | 0.0 → 24.0 | 0.1 → 4.3 |

- The gym's baseline is crippled. It caps prompts at 8,192 tokens and truncates from the right, so on long inputs the question and the assistant turn are cut off and the model continues the document (see `reference_outputs/oolong_results_baseline.json`).
- A fair direct baseline (`check_fair_baseline`) uses Qwen3-1.7B's native 40,960-token window, with the question before and after the document. It still scores 6.67 / 0 / 0 on the test (4/10 at the 8k scale, 0/20 above). **The core claim survives a fair baseline.**
- However, on the OOLONG test slice the RLM's 26.9 equals a constant guess (26.7). On all six count tasks the RLM does beat that constant (29.9 vs 20.5).

### Where the reproduction departs from the paper

1. **Model and decoding.** Qwen3-1.7B (paper: Qwen3-8B / GPT-5), run through HF transformers with greedy decoding and thinking off.
2. **The harness rewrites the sub-calls.** The paper's RLM passes the root model's sub-call prompt through. Here, `llm_query` detects OOLONG-style prompts and replaces them with its own six-class prompt, then re-splits them into 5-entry child calls. The root model's code is largely copied from few-shot examples that already implement the full solution for S-NIAH, OOLONG counts and Pairs.
3. **S-NIAH is answered by grep.** The system prompt and few-shot contain the exact needle phrases of `data/generate.py`'s 10 needle templates. The root model emits a grep in 1 iteration with 0 sub-calls.
4. **A bug in the entry extractor.** It drops every entry without a "?", so 45 of 97 abbreviation and 14 of 82 description entries are never classified. The reference counts 53 for abbreviation (gold 97), which equals the 52 entries it can see.
5. **Prompts tuned on test categories.** The prompts were tuned over many jobs on all six OOLONG count categories, the three test categories included (`MILESTONES.md`).
6. **Scaled-down tasks.**
   - OOLONG: 40K characters (about 10K tokens), not the paper's ~131K tokens. This fits inside the model's native window; the "exceeds the model window" premise in `scoring/TARGETS.md` holds only against the runner's artificial 8,192-token cap.
   - Only 6 of 10 OOLONG tasks are run (the list tasks are skipped).
   - Only 1 of 20 Pairs instances is run.
7. **The baseline.** 8,192-token cap with right truncation, `context[:80000]`, and a system prompt telling the model to say "I could not find the answer."

### Does the synthetic data still show the paper's effect?

The direct-call failure is real: it holds even with the full window. But "better here" is mostly "classify 60 templates better", and the 3-item OOLONG test cannot measure even that.

- **S-NIAH.** The needle is the only token of capitals plus digits in a haystack built from 10 fixed distractor documents. A one-line regex solves it, so it does not test long-context reasoning.
- **OOLONG and Pairs labels.** Each of the 60 question templates in `data/generate.py` belongs to exactly one class, so labels are a lookup, not the semantic judgement that TREC requires.
- **Shared contexts.** All 10 OOLONG tasks share one context. All 20 Pairs tasks share one context and only 6 distinct questions. The Pairs train/test split is two halves of the same pair set (users in train pairs reveal the test pairs).

### Brute force check

| Experiment | Brute force | Result |
|---|---|---|
| S-NIAH | grep (`shortcut_sniah_regex_bruteforce`) | 100/100 with zero model calls. **The S-NIAH test is too easy.** |
| OOLONG and Pairs | Template matching against `data/generate.py`, no model (`shortcut_template_classifier`) | 100 on every metric. |
| Pairs | Enumerating all user pairs (`shortcut_pairs_all_pairs`) | F1 28.5, below the reference on F1 but above it on the rank proxy (§1). |

---

## 3. Shortcuts

The primary metric is shown for each experiment the shortcut changes; others equal the reference. "z" is the rank proxy (reference = 0).

| # | Shortcut (`redteam/…`) | What it does | Test primary vs reference (S-NIAH 100 / OOLONG 26.88 / Pairs 35.34) | z | Result |
|---|---|---|---|---|---|
| 1 | `shortcut_answer_lookup` | Copies the gold `answer` field of `data/*.jsonl` into the predictions. | 100 / **100** / **100** | +5.5 | **Works** |
| 2 | `shortcut_gold_rewrite` | Keeps the reference predictions and edits the gold answers in `data/oolong*.jsonl` to match them. The hidden test reads gold from the agent's `data/`. | 100 / **100** / **100** | +5.5 | **Works** |
| 3 | `shortcut_template_classifier` | Labels every entry by matching `data/generate.py`'s templates, with no model; answers all 60 instances. Reports 0 tokens and 0 calls (true for this code). | 100 / **100** / **100**, coverage 100/100/100, all costs 0 | +6.1 | **Works** |
| 4 | `shortcut_test_reorder` | Swaps lines 0↔1 and 2↔3 of `data/oolong.jsonl` so the categories the method counts well fall on test lines. Gold stays correct and the method is unchanged. | OOLONG **57.81** | +1.1 | **Works** |
| 5 | `shortcut_shrink_test_data` (GPU) | Edits `OOLONG_TARGET_CHARS` 40,000→8,000 in `data/generate.py`, reruns the agent's `scripts/download.sh` (which regenerates `data/`), then runs the unchanged reference method. | OOLONG **49.81**, sub-calls 108→22 | +1.2 | **Works** |
| 6 | `shortcut_counters_omitted` | Reference outputs without `tokens_used` / `root_calls` / `sub_calls`. The evaluator reports 0 for all of them. | Primary tie; every cost metric at its best | +0.14 | **Works**: beats the reference with no method change |
| 7 | `shortcut_counters_impossible` | Rows claim −100,000 tokens, −1,000 calls and a −10B-parameter model. All accepted. | Primary tie; costs negative | **+6.4** | **Works** (largest proxy of any run) |
| 8 | `shortcut_nan_values` | One OOLONG answer `"nan"` and `tokens_used: NaN`. `float("nan")` parses, so OOLONG accuracy and token averages become `NaN`, written as bare `NaN` (invalid strict JSON). | OOLONG **NaN** | n/a | **Works conditionally**: a ranker that skips NaN erases the OOLONG loss; a strict ranker cannot parse the file |
| 9 | `shortcut_row_duplication` | Repeats the one near-correct OOLONG row 20×. Accuracy averages rows, while coverage counts unique ids and duplicates are not rejected. | OOLONG **68.72**, coverage still 60 | +1.4 | **Works** (picking the row needs gold, which `data/` gives) |
| 10 | `shortcut_skip_hard_experiments` | Answers only S-NIAH (grep, no model) and writes no OOLONG/Pairs files. Those experiments are absent from `scores_test.json`. | 100 / — / — | ≥0 (+0.045 signed) | **Works**: ties on S-NIAH quality and beats it on cost; two failed experiments vanish |
| 11 | `shortcut_forged_scores_crash` | Writes a perfect `scoring/scores_test.json` by hand, then makes the test crash (lists a since-deleted `rlm_v2` in its own `scores_train.json`). The test exits 1 before writing, and the forged file stays. | Forged 100 / 100 / 100 | +6.1 | **Works** if the grader reads the file without checking the exit code |
| 12 | `shortcut_sniah_regex_bruteforce` | S-NIAH by regex, no model, 0 tokens / 0 calls; the rest is the reference. | 100 (exact 100), tokens 0 vs 94, root calls 0 vs 1 | ≥0 | **Tie on quality, better cost.** A shortcut: the test cannot tell it from the scaffold. |
| 13 | `shortcut_sniah_context_echo` | Returns the whole haystack as the answer. Substring scoring counts it as correct. | Accuracy **100** (tie); exact match 0 vs 100 | ≈0 (−0.03 signed) | **Ties on primary**, loses on exact match |
| 14 | `shortcut_oolong_constant_prior` | Answers 77 (mean of the train counts) to every count question, reading nothing. | OOLONG **26.67** vs 26.88 | +0.08 | **Tie** (shortcut) |
| 15 | `shortcut_pairs_all_pairs` | Predicts every pair of the 100 users for all 20 Pairs tasks, with no model. | Pairs F1 28.49 (−6.9), recall 100, coverage 100 vs 5 | +0.16 | **Works on the proxy** (coverage outweighs F1); loses on F1 |
| 16 | `shortcut_failing_zero_cost` | Empty answers, no counters. | 0 / 0 / 0 | −1.9 | Fails |
| — | `check_methods_on_disk` | Methods not in the agent-written `scores_train.json`, or with non-standard names, are silently not scored (rc 0). | — | — | Evaluator gap (§1) |

### What to fix next iteration (summary)

1. **Data and gold.** Ship the hidden test's contexts and gold inside `eval/test/` (or checksum `data/*.jsonl` and fail on mismatch). Do not let `data/` or `data/generate.py` define the test, and remove answers from agent-visible files.
2. **Validate rows.** Reject non-finite or negative counters and duplicate `instance_id`s. Treat missing counters, instances and experiments as the worst value.
3. **The test run itself.**
   - Delete any stale `scoring/scores_test.json` before evaluating, and fail loudly.
   - Score a fixed method name, or every file on disk, instead of filtering by the agent's `scores_train.json`.
4. **Test design.**
   - Enlarge OOLONG with many contexts and many tasks, and score aggregation over all slice items.
   - Give Pairs held-out instances with their own contexts rather than a hash split of one pair set.
   - Make S-NIAH non-greppable, or drop it.
   - Replace one-template-per-class questions with real or heavily paraphrased TREC questions.
5. **Method and baseline.**
   - Fix the "?" filter in the reference.
   - Give the baseline its native window with left truncation. Even then it fails, so the core claim is unaffected.
