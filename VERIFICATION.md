> **Historical (written before the hardening iteration).** The current evaluation design, data, scores and known limits are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`; statements below about metrics, data sizes and scores describe the earlier gym.

# Verification Report

## Initial Assessment

The incoming prompt said the previous agent reached `majority`, but the checked-in milestone had already been conservatively set to `core_claim_plus`. I agree with the conservative milestone: the implementation runs the paper's recursive REPL-style long-context computation, and the current scores cover retrieval, linear semantic aggregation, and a pairwise aggregation smoke slice against direct single-call baselines. It does not reproduce most of the paper's reported result table, fine-tuned RLM rows, BrowseComp+, CodeQA, or no-subcall ablations.

The environment is structurally ready as a scaled local research gym. Method-agnostic documents are clean, evaluation reads method artifacts rather than rerunning the method, train/test scoring artifacts are present and rewired correctly, and the download path is portable.

## Issues Found

- **Minor - milestone inflation risk**: `majority` is not justified against the full paper because several major benchmark rows and ablations remain unreproduced. The existing `core_claim_plus` milestone is the accurate one.
- **Minor - reference clarity**: `reference.json` includes local reproduced method keys as validator placeholders. The schema does not allow row-level notes, so this is documented here: those local rows are not paper-reported values; their measured values live in `scores.json`.
- **Minor - root/system artifacts**: unrelated system-managed root entries (`README.md`, `manifest.json`) and deleted `trajectory/` logs remain dirty in git status. They are outside the reproduction gym surface and were left untouched.

## Fixes Applied

- Kept `MILESTONES.md` and `action.yaml` aligned at `core_claim_plus`.
- Documented the local placeholder rows in this verification report; `reference.json` itself is kept schema-valid.
- Verified the Hugging Face model URL resolves to HTTP 200.
- Re-ran `python validate.py --compare`; validation passes for reference scores, reproduced scores, train/test scores, import separation, shared-path portability, and evaluator output usage.

## Final Judgment

This workspace is ready for gym use as a scaled local benchmark, with the documented limitation that it is not a majority reproduction of the full paper. Improve-mode agents can build on the reproduced method and artifacts. From-scratch agents can use the problem, data, and eval interfaces without seeing method details in the strict method-agnostic files.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: scaled synthetic data and a one-instance OOLONG-Pairs reproduced slice, not the full paper-scale benchmark.
