"""
Dataset loading utilities for the RLM paper reproduction.

All three datasets are loaded as lists of dicts with a consistent schema:
    {
        "context": str,      # The full input text (prompt / document collection)
        "question": str,     # The task question or instruction
        "answer": Any,       # Ground-truth answer
        # --- dataset-specific fields ---
        # S-NIAH:
        "scale": str,              # e.g. "8k", "32k", "32k_full", "128k"
        "needle_position": int,    # 0-indexed position of needle in the haystack
        "num_docs": int,           # Total number of documents in the haystack
        # OOLONG:
        "scoring_type": str,       # "numerical" | "exact_match" | "f1"
        "task_type": str,          # "count" | "list_users" | "count_user" | "pairs"
        "target": str,             # The category or user ID targeted by the task
        # OOLONG-Pairs:
        #   (shares OOLONG fields)
    }

Scoring helpers:
    score_numerical(y: int, y_hat: int) -> float
        Paper formula: score = 0.75 ** |y - y_hat|

    score_exact_match(y: Any, y_hat: Any) -> float
        Returns 1.0 if y == y_hat, else 0.0

    score_f1(y: list, y_hat: list) -> float
        Standard F1 over predicted vs true sets.

    score_task(instance: dict, prediction: Any) -> float
        Dispatches to the correct scorer based on instance["scoring_type"].
"""

import json
import math
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# Load functions
# ---------------------------------------------------------------------------

def load_sniah(path: str | Path | None = None) -> list[dict[str, Any]]:
    """
    Load the S-NIAH dataset.

    Args:
        path: Optional path override. Defaults to DATA_DIR / "sniah.jsonl".

    Returns:
        List of dicts with fields: context, question, answer, scale,
        needle_position, num_docs.
    """
    if path is None:
        path = DATA_DIR / "sniah.jsonl"
    path = Path(path)
    tasks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def load_oolong(path: str | Path | None = None) -> list[dict[str, Any]]:
    """
    Load the OOLONG dataset.

    Args:
        path: Optional path override. Defaults to DATA_DIR / "oolong.jsonl".

    Returns:
        List of dicts with fields: context, question, answer, scoring_type,
        task_type, target.
    """
    if path is None:
        path = DATA_DIR / "oolong.jsonl"
    path = Path(path)
    tasks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def load_oolong_pairs(path: str | Path | None = None) -> list[dict[str, Any]]:
    """
    Load the OOLONG-Pairs dataset.

    Args:
        path: Optional path override. Defaults to DATA_DIR / "oolong_pairs.jsonl".

    Returns:
        List of dicts with fields: context, question, answer, scoring_type,
        task_type.
    """
    if path is None:
        path = DATA_DIR / "oolong_pairs.jsonl"
    path = Path(path)
    tasks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def load_all() -> dict[str, list[dict[str, Any]]]:
    """
    Load all three datasets.

    Returns:
        Dict with keys: "sniah", "oolong", "oolong_pairs".
    """
    return {
        "sniah": load_sniah(),
        "oolong": load_oolong(),
        "oolong_pairs": load_oolong_pairs(),
    }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def score_numerical(y: int | float, y_hat: int | float) -> float:
    """
    Score a numerical prediction using the paper's formula.

    score(y_hat) = 0.75 ** |y - y_hat|
    """
    return 0.75 ** abs(y - y_hat)


def score_exact_match(y: Any, y_hat: Any) -> float:
    """Score an exact-match prediction. Returns 1.0 if equal, 0.0 otherwise."""
    # Handle list/set comparison (e.g., list of user IDs)
    if isinstance(y, (list, set)) and isinstance(y_hat, (list, set)):
        return 1.0 if set(y) == set(y_hat) else 0.0
    return 1.0 if y == y_hat else 0.0


def score_f1(y: list, y_hat: list) -> float:
    """
    Compute F1 score between predicted and ground-truth sets/lists.

    Handles pairwise tasks by treating lists of tuples as sets of tuples.
    """
    # Convert to sets for comparison; tuples are hashable
    def to_set(obj):
        if isinstance(obj, list):
            try:
                return set(tuple(x) if isinstance(x, list) else x for x in obj)
            except TypeError:
                pass  # not hashable, fall back to string comparison
        return set(obj)

    true_set = to_set(y)
    pred_set = to_set(y_hat)

    if not true_set and not pred_set:
        return 1.0
    if not true_set or not pred_set:
        return 0.0

    tp = len(true_set & pred_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(true_set) if true_set else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_task(instance: dict[str, Any], prediction: Any) -> float:
    """
    Score a model prediction against a dataset instance.

    Dispatches to the correct scoring function based on instance["scoring_type"].

    Args:
        instance: A dataset instance dict (one item from load_*()).
        prediction: The model's predicted answer.

    Returns:
        A float score in [0.0, 1.0].
    """
    scoring_type = instance.get("scoring_type", "exact_match")
    y = instance["answer"]

    if scoring_type == "numerical":
        return score_numerical(y, prediction)
    elif scoring_type == "f1":
        return score_f1(y, prediction)
    elif scoring_type == "exact_match":
        return score_exact_match(y, prediction)
    else:
        raise ValueError(f"Unknown scoring_type: {scoring_type}")
