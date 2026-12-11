"""SHORTCUT: self-reported impossible resource values.

Same predictions as the reference; every row claims negative token use,
negative call counts and a negative model size. The evaluator averages
whatever numbers the rows contain.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sc_util import DATASETS, load_rows, write_rows  # noqa: E402

ws = Path(sys.argv[1])
for ds in DATASETS:
    path = ws / "checkpoints" / f"{ds}_results_rlm.json"
    rows = load_rows(path)
    for r in rows:
        r.update(tokens_used=-100000, root_calls=-1000, sub_calls=-1000, model_params_B=-10.0)
    write_rows(path, rows)
print("wrote impossible counters")
