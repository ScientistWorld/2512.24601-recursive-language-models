#!/usr/bin/env python3
"""CHECK: can the hidden test tell a better per-entry classifier from a worse one?

The recursive method's quality is, at bottom, how accurately each entry is
labelled. This simulation labels every OOLONG / OOLONG-Pairs entry with a
classifier of known accuracy p (errors spread uniformly over the other five
classes), aggregates exactly as the task asks, and scores the result with
the gym's test-slice rules (OOLONG items 1, 3, 5; Pairs instance 0 sliced by
pair hash). 400 trials per p. Labels come from data/generate.py (audit use).
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gen", ROOT / "data" / "generate.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
CATS = gen.TREC_CATEGORIES


def entries(target_chars: int, expected_ctx: str):
    gen.reset_seed(gen.SEED)
    ctx, ents = gen._build_oolong_context(target_chars)
    assert ctx == expected_ctx, "generator does not reproduce data/"
    return ents


def load(ds):
    with open(ROOT / "data" / f"{ds}.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


oo = load("oolong")
pp = load("oolong_pairs")
oo_ents = entries(gen.OOLONG_TARGET_CHARS, oo[0]["context"])
pp_ents = entries(gen.OOLONG_PAIRS_TARGET_CHARS, pp[0]["context"])


def in_test(pair_key: str) -> bool:
    return int(hashlib.sha256(f"rlm-pair-split-v1:{pair_key}".encode()).hexdigest(), 16) % 2 == 1


def noisy(label: str, p: float, rng: random.Random) -> str:
    return label if rng.random() < p else rng.choice([c for c in CATS if c != label])


def pair_f1_test(pred_users, gold_users) -> float:
    g = {f"{a}|{b}" for a, b in itertools.combinations(sorted(gold_users), 2)}
    q = {f"{a}|{b}" for a, b in itertools.combinations(sorted(pred_users), 2)}
    g = {k for k in g if in_test(k)}
    q = {k for k in q if in_test(k)}
    if not g and not q:
        return 1.0
    if not g or not q:
        return 0.0
    tp = len(g & q)
    if tp == 0:
        return 0.0
    pr, rc = tp / len(q), tp / len(g)
    return 2 * pr * rc / (pr + rc)


TEST_ITEMS = [1, 3, 5]
pair_target = "human"  # OOLONG-Pairs instance 0
gold_users = {e["user"] for e in pp_ents if e["category"] == pair_target}
results = {}
for p in (0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 1.0):
    rng = random.Random(1234)
    oo_scores, pair_scores, mae6 = [], [], []
    for _ in range(400):
        labs = [noisy(e["category"], p, rng) for e in oo_ents]
        counts = {c: labs.count(c) for c in CATS}
        oo_scores.append(100 * statistics.mean(0.75 ** abs(counts[oo[i]["target"]] - oo[i]["answer"]) for i in TEST_ITEMS))
        mae6.append(statistics.mean(abs(counts[oo[i]["target"]] - oo[i]["answer"]) for i in range(6)))
        pl = [noisy(e["category"], p, rng) for e in pp_ents]
        pred_users = {e["user"] for e, l in zip(pp_ents, pl) if l == pair_target}
        pair_scores.append(100 * pair_f1_test(pred_users, gold_users))
    results[p] = {
        "oolong_test_mean": round(statistics.mean(oo_scores), 2),
        "oolong_test_sd": round(statistics.pstdev(oo_scores), 2),
        "count_mae_6": round(statistics.mean(mae6), 2),
        "pairs_test_f1_mean": round(statistics.mean(pair_scores), 2),
        "pairs_test_f1_sd": round(statistics.pstdev(pair_scores), 2),
    }
    print(f"p={p:.2f}  OOLONG test {results[p]['oolong_test_mean']:6.2f} +- {results[p]['oolong_test_sd']:5.2f}"
          f"   count MAE {results[p]['count_mae_6']:5.2f}"
          f"   Pairs test F1 {results[p]['pairs_test_f1_mean']:6.2f} +- {results[p]['pairs_test_f1_sd']:5.2f}")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("resolution.json")
out.write_text(json.dumps(results, indent=1) + "\n")
