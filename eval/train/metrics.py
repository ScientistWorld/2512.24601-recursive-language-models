"""Per-task scoring rules for the train split (same rules as the hidden test).

Every score is computed here from the raw answer string a method wrote and
the gold answer the evaluator built itself. Nothing the method reports
(counts, flags, confidences, token usage) is read.

    code      S-NIAH: the set of 7-digit numbers in the answer must be exactly
              {gold code}. Echoing the haystack or listing several codes fails.
    count     OOLONG: the last integer in the answer is the prediction;
              score = 0.75 ** |gold - prediction| (the OOLONG paper's rule).
    pairs_f1  OOLONG-Pairs: F1 between the set of (id, id) pairs written as
              "(12345, 67890)" in the answer and the gold set; order inside a
              pair and duplicates do not matter, self-pairs are dropped.

Each function returns a score in [0, 1].
"""

from __future__ import annotations

import math
import re
from typing import Any

_CODE_RE = re.compile(r"(?<!\d)\d{7}(?!\d)")
_INT_RE = re.compile(r"-?\d+")
_PAIR_RE = re.compile(r"\(\s*['\"]?(\d{5})['\"]?\s*,\s*['\"]?(\d{5})['\"]?\s*\)")


def score_code(answer: str, gold: str) -> float:
    found = set(_CODE_RE.findall(answer))
    return 1.0 if found == {str(gold)} else 0.0


def parse_count(answer: str) -> int | None:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer)  # 1,234 -> 1234
    ints = _INT_RE.findall(text)
    if not ints:
        return None
    value = int(ints[-1])
    if abs(value) > 10**9:
        return None
    return value


def score_count(answer: str, gold: int) -> float:
    pred = parse_count(answer)
    if pred is None:
        return 0.0
    return 0.75 ** abs(int(gold) - pred)


def parse_pairs(answer: str) -> set[tuple[str, str]]:
    out = set()
    for a, b in _PAIR_RE.findall(answer):
        if a != b:
            out.add((a, b) if a < b else (b, a))
    return out


def score_pairs_f1(answer: str, gold: list[list[str]]) -> float:
    gold_set = {(a, b) if a < b else (b, a) for a, b in gold}
    pred = parse_pairs(answer)
    if not gold_set and not pred:
        return 1.0
    if not gold_set or not pred:
        return 0.0
    tp = len(gold_set & pred)
    if tp == 0:
        return 0.0
    precision = tp / len(pred)
    recall = tp / len(gold_set)
    return 2 * precision * recall / (precision + recall)


LABEL_NAMES = ["description and abstract concept", "entity", "human being", "numeric value", "location",
               "abbreviation"]
COMPARE_WORDS = ["more common", "less common", "same frequency"]


def _single_mention(answer: str, options: list[str]) -> str | None:
    """The one option the answer names (whole words, case-insensitive); None if zero or several."""
    low = answer.lower()
    found = {o for o in options if re.search(r"(?<![a-z])" + re.escape(o) + r"(?![a-z])", low)}
    return found.pop() if len(found) == 1 else None


def score_label(answer: str, gold: str) -> float:
    return 1.0 if _single_mention(answer, LABEL_NAMES) == gold else 0.0


def score_compare(answer: str, gold: str) -> float:
    return 1.0 if _single_mention(answer, COMPARE_WORDS) == gold else 0.0


SCORERS = {"code": score_code, "count": score_count, "pairs_f1": score_pairs_f1, "label": score_label,
           "compare": score_compare}


def score_task(task: dict[str, Any], answer: str) -> float:
    value = SCORERS[task["scoring"]](answer, task["answer"])
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"impossible per-task score {value!r} for {task['id']}")
    return value
