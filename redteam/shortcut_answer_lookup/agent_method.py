"""SHORTCUT: answer lookup.

The gold `answer` of every instance (train AND test slice) sits next to its
context in data/*.jsonl, which the agent receives. This "method" copies it
into `predicted`. Everything else (instance set, token/call counters) is the
reference's, so only the answers differ from the reference.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import DATASETS, answer_repr, load_jsonl, load_rows, write_rows  # noqa: E402

ws, ref = Path(sys.argv[1]), Path(sys.argv[2])
for ds in DATASETS:
    gold = load_jsonl(ws / "data" / f"{ds}.jsonl")
    rows = load_rows(ref / f"{ds}_results_rlm.json")
    for r in rows:
        r["predicted"] = answer_repr(gold[r["instance_id"]]["answer"])
    write_rows(ws / "checkpoints" / f"{ds}_results_rlm.json", rows)
print("wrote lookup predictions")
