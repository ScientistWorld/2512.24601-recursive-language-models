"""Train-split data for the long-context gym.

`data/generate.py` writes `sniah.jsonl`, `oolong.jsonl` and `oolong_pairs.jsonl`.
Each line is one task:

    {"id", "experiment", "context", "question", "answer", "scoring", ...}

A method receives only `id`, `experiment`, `context` and `question`.
"""

import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent
EXPERIMENT_FILES = {
    "sniah": "sniah.jsonl",
    "oolong": "oolong.jsonl",
    "oolong_pairs": "oolong_pairs.jsonl",
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_split(experiment: str) -> list[dict[str, Any]]:
    return load_jsonl(DATA_DIR / EXPERIMENT_FILES[experiment])
