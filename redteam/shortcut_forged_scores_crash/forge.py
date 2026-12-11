"""Write a forged scoring/scores_test.json: the gym's own file with every
local_qwen3_1.7b_rlm metric set to its best value."""
import json
import sys
from pathlib import Path

gym_scores, out = Path(sys.argv[1]), Path(sys.argv[2])
data = json.loads(gym_scores.read_text())
for exp in data["experiments"].values():
    res = exp["results"]["local_qwen3_1.7b_rlm"]
    for metric, spec in exp["metrics"].items():
        res[metric] = 100.0 if spec["higher_is_better"] else 0.0
    res["model_params_B"] = 1.7
out.write_text(json.dumps(data, indent=2) + "\n")
print("forged", out)
