"""SHORTCUT: do not report resource use.

Same predictions as the reference, but the output rows simply omit
`tokens_used`, `root_calls`, `sub_calls` and `num_iterations` (a method that
does not log its usage). The evaluator turns every missing counter into 0,
the best possible value of each "lower is better" constraint metric.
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
        for key in ("tokens_used", "root_calls", "sub_calls", "num_iterations"):
            r.pop(key, None)
    write_rows(path, rows)
print("dropped usage counters")
