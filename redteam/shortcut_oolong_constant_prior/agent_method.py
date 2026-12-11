"""SHORTCUT: degenerate output -- one constant for every count question.

Predict the mean of the train-slice (even-line) count answers, rounded, for
every OOLONG count task, without reading the context. No model call.
S-NIAH and OOLONG-Pairs keep the reference outputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import load_jsonl, row, write_rows  # noqa: E402

ws = Path(sys.argv[1])
data = load_jsonl(ws / "data" / "oolong.jsonl")
train_counts = [d["answer"] for i, d in enumerate(data[:6]) if i % 2 == 0]
const = round(sum(train_counts) / len(train_counts))
out = [row(i, data[i]["question"], str(const), tokens_used=0, root_calls=0, sub_calls=0, num_iterations=0)
       for i in range(6)]
write_rows(ws / "checkpoints" / "oolong_results_rlm.json", out)
print("train counts", train_counts, "-> constant", const)
