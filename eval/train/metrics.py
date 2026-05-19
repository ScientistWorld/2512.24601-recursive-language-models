"""
Metrics for the visible train evaluation slice.

This file is intentionally duplicated under eval/test/ so neither slice
imports implementation details from the other.
"""

from __future__ import annotations

import ast
import re
from typing import Any


def _is_numerical_answer(answer: Any) -> bool:
    if isinstance(answer, (int, float)):
        return True
    if isinstance(answer, str):
        value = answer.strip().lower()
        return bool(re.fullmatch(r"-?\d+(\.\d+)?", value)) or bool(
            re.fullmatch(r"-?\d+/\d+", value)
        )
    return False


def _parse_number(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        ratio = re.fullmatch(r"-?(\d+(?:\.\d+)?)/(\d+)", text)
        if ratio:
            try:
                return float(ratio.group(1)) / float(ratio.group(2))
            except ZeroDivisionError:
                return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def compute_sniah_accuracy(results: list[dict]) -> float:
    if not results:
        return 0.0

    correct = 0
    for item in results:
        predicted = str(item.get("predicted", "")).strip().lower()
        answer = str(item.get("answer", "")).strip().lower()
        code = answer.split()[-1].rstrip(".,:") if answer else ""
        if answer in predicted or (code and code in predicted):
            correct += 1
    return 100.0 * correct / len(results)


def _oolong_item_score(item: dict) -> float:
    answer = item.get("answer", "")
    predicted = item.get("predicted", "")

    if _is_numerical_answer(answer):
        y_true = _parse_number(answer)
        y_pred = _parse_number(predicted)
        if y_true is None or y_pred is None:
            return 0.0
        return 0.75 ** abs(y_true - y_pred)

    return float(str(answer).strip().lower() == str(predicted).strip().lower())


def compute_oolong_score(results: list[dict]) -> float:
    if not results:
        return 0.0
    return 100.0 * sum(_oolong_item_score(item) for item in results) / len(results)


def compute_exact_match_rate(results: list[dict]) -> float:
    if not results:
        return 0.0

    matches = 0
    for item in results:
        answer = item.get("answer", "")
        predicted = item.get("predicted", "")
        if isinstance(answer, list) or isinstance(predicted, list):
            if normalize_pair_items(answer) == normalize_pair_items(predicted):
                matches += 1
        elif str(answer).strip().lower() == str(predicted).strip().lower():
            matches += 1
    return 100.0 * matches / len(results)


def compute_numeric_parse_rate(results: list[dict]) -> float:
    numeric_rows = [item for item in results if _is_numerical_answer(item.get("answer", ""))]
    if not numeric_rows:
        return 0.0

    parsed = sum(1 for item in numeric_rows if _parse_number(item.get("predicted", "")) is not None)
    return 100.0 * parsed / len(numeric_rows)


def normalize_pair_items(value: Any) -> set[str]:
    """Normalize scalar labels or user-id pairs into comparable set keys."""
    if isinstance(value, list):
        items: set[str] = set()
        for entry in value:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                a, b = sorted((str(entry[0]).strip().lower(), str(entry[1]).strip().lower()))
                if a and b:
                    items.add(f"{a}|{b}")
            elif str(entry).strip():
                items.add(str(entry).strip().lower())
        return items

    text = str(value).strip()
    if not text:
        return set()

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = None
    if isinstance(parsed, list):
        parsed_items = normalize_pair_items(parsed)
        if parsed_items:
            return parsed_items

    user_ids = re.findall(r"user_\d{4}", text.lower())
    if len(user_ids) >= 2:
        pairs = set()
        for i in range(0, len(user_ids) - 1, 2):
            a, b = sorted((user_ids[i], user_ids[i + 1]))
            pairs.add(f"{a}|{b}")
        return pairs

    return {label.strip().lower() for label in text.split(",") if label.strip()}


def compute_f1_score(results: list[dict]) -> float:
    if not results:
        return 0.0

    scores = []
    for item in results:
        gold = normalize_pair_items(item.get("answer", ""))
        pred = normalize_pair_items(item.get("predicted", ""))

        if not gold and not pred:
            scores.append(1.0)
            continue
        if not gold or not pred:
            scores.append(0.0)
            continue

        tp = len(gold & pred)
        fp = len(pred - gold)
        fn = len(gold - pred)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    return 100.0 * sum(scores) / len(scores)


def compute_pair_precision(results: list[dict]) -> float:
    if not results:
        return 0.0

    scores = []
    for item in results:
        gold = normalize_pair_items(item.get("answer", ""))
        pred = normalize_pair_items(item.get("predicted", ""))
        if not pred:
            scores.append(1.0 if not gold else 0.0)
            continue
        scores.append(len(gold & pred) / len(pred))
    return 100.0 * sum(scores) / len(scores)


def compute_pair_recall(results: list[dict]) -> float:
    if not results:
        return 0.0

    scores = []
    for item in results:
        gold = normalize_pair_items(item.get("answer", ""))
        pred = normalize_pair_items(item.get("predicted", ""))
        if not gold:
            scores.append(1.0 if not pred else 0.0)
            continue
        scores.append(len(gold & pred) / len(gold))
    return 100.0 * sum(scores) / len(scores)
