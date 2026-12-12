# Experiment Overview

What each experiment in `scores_train.json` / `scores_test.json` is trying to establish. All three use the
same small language model with an 8K-token window, served by the evaluator; every input is longer than
what that model can read in one request (S-NIAH up to 16x longer).

## sniah_retrieval
Can the system find one specific fact in a very long document? Each document (8K, 32K or 128K tokens of
unrelated text) hides 16 access codes, each tied to a different object. The question describes the target
object in different words than the document does, so exact phrase matching is not enough and the other
codes act as decoys. Information needed per question is constant as the document grows.

## oolong_aggregation
Can the system answer a question whose answer depends on the meaning of every entry in a long list? Each
document holds ~450 short questions written by users; each entry belongs to one of six semantic categories
that are not given and must be inferred from what the entry asks for. The questions ask how many entries
belong to a category, which category is the most or least common, or whether one category is more or less
common than another. Work needed grows linearly with the document.

## oolong_pairs
Can the system answer a question that relates entries to each other across the whole document? Each
document holds ~300 entries from 100 users; the question asks for every pair of users whose entries
jointly satisfy a category-based condition (some conditions also involve dates). The answer set depends
on every user's full set of entries.

## Cost (all experiments)
Every experiment also reports `cost_ktokens_per_task`, the language-model usage counted by the evaluator.
It keeps improvements honest about compute: a gain bought with much more model usage is not free.
