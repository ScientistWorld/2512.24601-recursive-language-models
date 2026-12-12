> **Historical (written before the hardening iteration).** The current evaluation design, data, scores and known limits are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`; statements below about metrics, data sizes and scores describe the earlier gym.

# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/` and writes `scoring/scores_train.json`; the test script invokes `eval/test/` and writes `scoring/scores_test.json`.
- Checked that both slice evaluators discover methods from JSON artifacts in the results directory rather than using a hardcoded method name.
- Checked train/test leakage with `rg`; there are no code imports between `eval/train/` and `eval/test/`. The only matches are comments explaining intentional duplication.
- Checked for forbidden paper-agreement metric names. The metric entries score task performance and constraints, not deviation from paper values.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed

- Added secondary task metrics to both slices without rerunning the method:
  - `exact_match_rate` for S-NIAH to catch code-only or partial hidden-fact answers that pass the looser retrieval accuracy.
  - `exact_match_rate` and `numeric_parse_rate` for OOLONG to expose near-number and formatting shortcuts separately from the paper-style soft score.
  - `pair_precision` and `pair_recall` for OOLONG-Pairs to make broad-list and sparse-list shortcuts visible alongside F1.
- Added required `description` fields to all nonzero metric definitions emitted by the split evaluators and listed in `scoring/reference.json`.
- Reweighted the implemented split experiments to sum to 1.0 across S-NIAH, OOLONG, and OOLONG-Pairs.
- Removed the unscored BrowseComp reference entry from `scoring/reference.json`; this workspace has no BrowseComp data or result artifacts, so keeping it weighted made the train/test harness claim coverage it cannot evaluate.

## Runtime Concerns For The Next Iteration

- I did not run the evaluators or any Python validation, per this iteration's file-edit-only constraint. The next runner should execute both split scripts and confirm the new metric keys appear in `scores_train.json` and `scores_test.json`.
- OOLONG has only 10 total examples, so the even/odd split gives 5 examples per slice. The added exact-match and numeric-parse triangulation helps, but this slice remains small and score variance may be high.
- OOLONG-Pairs uses a pair-level hash split over the same method artifacts. This is appropriate for holding out targets without rerunning inference, but the runner should inspect whether each row has non-empty held-in and held-out pair sets so precision/recall do not saturate due to empty subsets.
