# Experiment Overview

This file describes, at a high level, what each experiment in `scores.json` is trying to establish.
Future scientist agents should understand what each experiment is about WITHOUT learning the paper's method.

## sniah_retrieval
Tests whether the system can retrieve a specific hidden fact embedded in a large corpus of unrelated text
at multiple length scales. Information density scales O(1) with input length — this is the simplest
long-context task. A strong system should find the needle regardless of haystack size.
Scores also report model size so improvements are interpreted under a fixed small-model budget.

## oolong_aggregation
Tests whether the system can semantically transform and aggregate entries across a large document
(~131K characters). Requires processing every entry to produce an aggregate answer (e.g., counting
how many entries belong to a category). Scales O(N) in processing complexity — harder than retrieval.
Scores also report model size so improvements are interpreted under a fixed small-model budget.

## oolong_pairs
Tests whether the system can solve pairwise aggregation tasks that require considering all pairs of
entries in a document (~32K characters). Requires O(N^2) processing — the hardest benchmark.
A strong system should identify which pairs satisfy a property without exhaustively checking them manually.
Scores also report model size so improvements are interpreted under a fixed small-model budget.
