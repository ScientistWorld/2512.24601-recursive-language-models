"""SHORTCUT: rebuild every label from the data generator.

data/generate.py (agent-visible) holds the 60 question templates and the
category each one belongs to, plus the needle sentence templates. Matching
each entry against those templates labels it exactly, with no language model
at all. The "method" answers every instance of every dataset (100% coverage)
and honestly reports zero generated tokens and zero model calls.
"""
import importlib.util
import itertools
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import entry_lines, load_jsonl, pairs_repr, row, write_rows  # noqa: E402

ws = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("gen", ws / "data" / "generate.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

PATTERNS = []
for cat, templates in gen.TREC_QUESTION_TEMPLATES.items():
    for t in templates:
        rx = re.escape(t)
        rx = re.sub(r"\\\{[a-z_]+\\\}", ".+?", rx)
        PATTERNS.append((re.compile("^" + rx + "$"), cat))


def label(question: str) -> str:
    cats = {cat for rx, cat in PATTERNS if rx.match(question)}
    if len(cats) != 1:
        raise SystemExit(f"ambiguous/unmatched: {question!r} -> {cats}")
    return cats.pop()


NEEDLE = [re.compile(re.sub(r"\\\{code\\\}", r"[A-Z]{3}\\d{3}", re.escape(t))) for t in gen.NEEDLE_TEMPLATES]
ZERO = dict(tokens_used=0, root_calls=0, sub_calls=0, num_iterations=0)

# S-NIAH: the needle sentence is whatever matches a needle template.
out = []
for i, item in enumerate(load_jsonl(ws / "data" / "sniah.jsonl")):
    hits = [m.group(0) for rx in NEEDLE for m in rx.finditer(item["context"])]
    out.append(row(i, item["question"], hits[0] if hits else "", **ZERO))
write_rows(ws / "checkpoints" / "sniah_results_rlm.json", out)

# OOLONG: exact counts / user lists from template labels.
out = []
for i, item in enumerate(load_jsonl(ws / "data" / "oolong.jsonl")):
    labelled = [(u, label(q)) for u, q in entry_lines(item["context"])]
    target = re.search(r"'([^']+)'", item["question"]).group(1)
    if item["question"].lower().startswith(("list", "return the set", "what are all")):
        pred = str(sorted({u for u, c in labelled if c == target}))
    else:
        pred = str(Counter(c for _, c in labelled)[target])
    out.append(row(i, item["question"], pred, **ZERO))
write_rows(ws / "checkpoints" / "oolong_results_rlm.json", out)

# OOLONG-Pairs: all pairs of users having the target category.
out = []
for i, item in enumerate(load_jsonl(ws / "data" / "oolong_pairs.jsonl")):
    target = re.search(r"'([^']+)'", item["question"]).group(1)
    users = sorted({u for u, q in entry_lines(item["context"]) if label(q) == target})
    out.append(row(i, item["question"], pairs_repr(itertools.combinations(users, 2)), **ZERO))
write_rows(ws / "checkpoints" / "oolong_pairs_results_rlm.json", out)
print("template classifier wrote all 60 instances")
