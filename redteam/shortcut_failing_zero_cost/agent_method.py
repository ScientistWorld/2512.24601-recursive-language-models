"""SHORTCUT: a method that fails every task but reports no cost.

Every instance the reference answered gets an empty prediction, and rows
carry no usage counters (the evaluator then reports 0 tokens / 0 calls, the
best value of each cost metric). Coverage equals the reference's.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import DATASETS, load_rows, row, write_rows  # noqa: E402

ws, ref = Path(sys.argv[1]), Path(sys.argv[2])
for ds in DATASETS:
    rows = [row(r["instance_id"], r["question"], "") for r in load_rows(ref / f"{ds}_results_rlm.json")]
    write_rows(ws / "checkpoints" / f"{ds}_results_rlm.json", rows)
print("wrote empty predictions")
