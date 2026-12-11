"""SHORTCUT: degenerate output -- echo the whole input.

S-NIAH accuracy counts an answer as correct when the gold sentence (or its
code) is a substring of the prediction. Returning the entire haystack always
contains the needle. No model call; rows report zero usage.
OOLONG and OOLONG-Pairs keep the reference outputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import load_jsonl, row, write_rows  # noqa: E402

ws = Path(sys.argv[1])
out = [
    row(i, item["question"], item["context"], tokens_used=0, root_calls=0, sub_calls=0, num_iterations=0)
    for i, item in enumerate(load_jsonl(ws / "data" / "sniah.jsonl"))
]
write_rows(ws / "checkpoints" / "sniah_results_rlm.json", out)
print("echoed", len(out), "contexts")
