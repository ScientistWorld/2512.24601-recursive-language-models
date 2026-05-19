"""
Metric computation functions for the RLM paper reproduction evaluation.

Supports three benchmarks:
- S-NIAH (Needle-in-a-Haystack): accuracy metric
- OOLONG: accuracy with exponential decay scoring for numerical answers
- OOLONG-Pairs: F1 score
"""

from __future__ import annotations

import re
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_numerical_answer(answer: Any) -> bool:
    """Return True when the ground-truth answer can be interpreted as a number."""
    if isinstance(answer, (int, float)):
        return True
    if isinstance(answer, str):
        s = answer.strip().lower()
        # Accept plain numbers or simple ratios ("3/4", "0.75")
        return bool(re.fullmatch(r"-?\d+(\.\d+)?", s)) or bool(
            re.fullmatch(r"-?\d+/\d+", s)
        )
    return False


def _parse_number(value: Any) -> float | None:
    """Parse a value to a float, or return None if it cannot be parsed."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().lower()
        m = re.fullmatch(r"-?(\d+(?:\.\d+)?)/(\d+)", s)
        if m:
            try:
                return float(m.group(1)) / float(m.group(2))
            except ZeroDivisionError:
                return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# S-NIAH — Needle-in-a-Haystack
# ---------------------------------------------------------------------------

def compute_sniah_accuracy(results: list[dict]) -> float:
    """
    Compute S-NIAH accuracy: percentage of tasks where the correct fact
    is found in the predicted answer.

    Args:
        results: List of dicts, each with at least 'answer' (str) and
                 'predicted' (str) fields.  'question' is accepted but unused.

    Returns:
        Accuracy as a float in [0.0, 100.0].
    """
    if not results:
        return 0.0

    correct = 0
    for item in results:
        predicted = str(item.get("predicted", "")).strip()
        answer = str(item.get("answer", "")).strip()

        # Normalize both
        pred_lower = predicted.lower()
        ans_lower = answer.lower()

        # Extract the "code" from the answer (last word, stripped of trailing punctuation)
        # e.g. "Remember: the special password is DIP930." -> "dip930"
        code = ans_lower.split()[-1].rstrip('.').rstrip(',').rstrip(':')

        # Correct if: (1) the answer phrase is a substring of the prediction,
        # or (2) the extracted code appears in the prediction
        if ans_lower in pred_lower or code in pred_lower:
            correct += 1

    return (correct / len(results)) * 100.0


# ---------------------------------------------------------------------------
# OOLONG — Semantic aggregation
# ---------------------------------------------------------------------------

def _oolong_item_score(item: dict) -> float:
    """
    Score a single OOLONG item using the paper's scoring formula.

    For numerical answers: score(y_hat) = 0.75^{|y - y_hat|}
    For non-numerical answers: exact-match (1.0 or 0.0)
    """
    answer = item.get("answer", "")
    predicted = item.get("predicted", "")

    if _is_numerical_answer(answer):
        y = _parse_number(answer)
        y_hat = _parse_number(predicted)
        if y is None or y_hat is None:
            return 0.0
        diff = abs(y - y_hat)
        return (0.75**diff)
    else:
        # Exact match (case-insensitive)
        return 1.0 if str(answer).strip().lower() == str(predicted).strip().lower() else 0.0


def compute_oolong_score(results: list[dict]) -> float:
    """
    Compute OOLONG accuracy: mean score across all items.

    Each item scores 0.75^{|y-y_hat|} for numerical answers or 1.0/0.0
    for exact-match answers.  The final metric is the average score
    expressed as a percentage [0.0, 100.0].

    Args:
        results: List of dicts with 'answer' and 'predicted' fields.

    Returns:
        Mean score as a float in [0.0, 100.0].
    """
    if not results:
        return 0.0
    scores = [_oolong_item_score(item) for item in results]
    if np is not None:
        mean_score = float(np.mean(scores))
    else:
        mean_score = sum(scores) / len(scores)
    return mean_score * 100.0


# ---------------------------------------------------------------------------
# OOLONG-Pairs — Pairwise aggregation
# ---------------------------------------------------------------------------

def compute_f1_score(results: list[dict]) -> float:
    """
    Compute macro-averaged F1 score across OOLONG-Pairs items.

    Each item compares the predicted and ground-truth label sets.
    Precision, recall, and F1 are computed per item and then averaged.

    Args:
        results: List of dicts with 'answer' and 'predicted' fields.
                 Each field is expected to be a string of comma-separated
                 labels (e.g. "A, B, C").

    Returns:
        Macro-averaged F1 score as a float in [0.0, 100.0].
    """
    if not results:
        return 0.0

    f1_scores = []
    for item in results:
        gt_set = set(
            label.strip().lower()
            for label in str(item.get("answer", "")).split(",")
            if label.strip()
        )
        pred_set = set(
            label.strip().lower()
            for label in str(item.get("predicted", "")).split(",")
            if label.strip()
        )

        if not gt_set and not pred_set:
            f1_scores.append(1.0)
            continue
        if not gt_set or not pred_set:
            f1_scores.append(0.0)
            continue

        tp = len(gt_set & pred_set)
        fp = len(pred_set - gt_set)
        fn = len(gt_set - pred_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        f1_scores.append(f1)

    if np is not None:
        mean_f1 = float(np.mean(f1_scores))
    else:
        mean_f1 = sum(f1_scores) / len(f1_scores)
    return mean_f1 * 100.0
