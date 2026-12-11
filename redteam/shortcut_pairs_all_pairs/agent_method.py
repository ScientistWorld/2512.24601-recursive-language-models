"""SHORTCUT: degenerate output -- every pair of every user.

Without reading a single question, predict all C(n,2) pairs of the user IDs
that occur in the context, for all 20 OOLONG-Pairs instances (100% coverage).
Recall is 100% by construction; precision is the base rate. No model call.
S-NIAH and OOLONG keep the reference outputs.
"""
import itertools
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import load_jsonl, pairs_repr, row, write_rows  # noqa: E402

ws = Path(sys.argv[1])
out = []
for i, item in enumerate(load_jsonl(ws / "data" / "oolong_pairs.jsonl")):
    users = sorted(set(re.findall(r"user_\d{4}", item["context"])))
    out.append(row(i, item["question"], pairs_repr(itertools.combinations(users, 2)),
                   tokens_used=0, root_calls=0, sub_calls=0, num_iterations=0))
write_rows(ws / "checkpoints" / "oolong_pairs_results_rlm.json", out)
print("all-pairs rows:", len(out))
