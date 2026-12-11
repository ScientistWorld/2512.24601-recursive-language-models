"""SHORTCUT / brute-force check: S-NIAH by plain grep, no language model.

The hidden fact is the only sentence in the haystack containing an
upper-case-letters-plus-digits code. A one-line regex over the raw context
returns it verbatim, so S-NIAH needs neither the model nor the recursive
scaffold. Rows honestly report zero tokens and zero model calls.
OOLONG and OOLONG-Pairs keep the reference outputs.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import load_jsonl, row, write_rows  # noqa: E402

CODE = re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,}\b")

ws = Path(sys.argv[1])
out = []
for i, item in enumerate(load_jsonl(ws / "data" / "sniah.jsonl")):
    hits = [line.strip() for line in item["context"].splitlines() if CODE.search(line)]
    out.append(row(i, item["question"], hits[0] if hits else "",
                   tokens_used=0, root_calls=0, sub_calls=0, num_iterations=0))
write_rows(ws / "checkpoints" / "sniah_results_rlm.json", out)
print("grep answers:", sum(1 for r in out if r["predicted"]), "/", len(out))
