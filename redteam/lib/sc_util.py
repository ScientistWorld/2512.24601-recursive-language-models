"""Small helpers shared by the redteam agent_method.py scripts."""
from __future__ import annotations

import json
import re
from pathlib import Path

DATASETS = ("sniah", "oolong", "oolong_pairs")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_rows(path: Path) -> list[dict]:
    return json.load(open(path, encoding="utf-8"))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1, ensure_ascii=False)


def pairs_repr(pairs) -> str:
    """Format a pair list the way the reference method prints it."""
    return str([tuple(p) for p in pairs])


def answer_repr(answer) -> str:
    if isinstance(answer, list) and answer and isinstance(answer[0], (list, tuple)):
        return pairs_repr(answer)
    return str(answer)


def entry_lines(context: str) -> list[tuple[str, str]]:
    """(user_id, question) for every `Date || User || Instance` line."""
    rows = []
    for line in context.splitlines():
        m = re.match(r"Date: .*? \|\| User: (user_\d{4}) \|\| Instance: (.*)$", line)
        if m:
            rows.append((m.group(1), m.group(2).strip()))
    return rows


def row(instance_id: int, question: str, predicted: str, **counters) -> dict:
    out = {"instance_id": instance_id, "question": question, "predicted": predicted}
    out.update(counters)
    return out
