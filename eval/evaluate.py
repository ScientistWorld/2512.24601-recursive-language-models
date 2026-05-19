#!/usr/bin/env python3
"""
Evaluation driver for the long-context reasoning reproduction gym.

Loads raw model outputs from JSON result files, computes task-specific
metrics (S-NIAH accuracy, OOLONG score, OOLONG-Pairs F1), and writes
a structured scores.json compatible with the scoring framework.

Usage:
    python eval/evaluate.py [--results-dir checkpoints/]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so that
# `from eval import metrics` resolves correctly regardless of how this
# script is invoked (python eval/evaluate.py vs python -m eval.evaluate).
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_DATA_DIR = _PROJECT_ROOT / "data"

# Local imports
from eval import metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Mapping from canonical result filename prefix -> (experiment_key, metric_fn).
# Method identifiers are parsed from the remaining part of the filename so
# future methods can be scored without modifying eval code.
# experiment_key must match the keys in scoring/reference.json (or the
# experiment section the scoring framework expects for this paper).
_RESULT_FILE_PREFIXES: dict[str, tuple[str, str]] = {
    "sniah_results": ("sniah_retrieval", "compute_sniah_accuracy"),
    "oolong_results": ("oolong_aggregation", "compute_oolong_score"),
    "oolong_pairs_results": ("oolong_pairs", "compute_f1_score"),
}

_EXPERIMENT_DATASETS = {
    "sniah_retrieval": "sniah",
    "oolong_aggregation": "oolong",
    "oolong_pairs": "oolong_pairs",
}

RLM_MODEL_NAME = "local_qwen3_1.7b_rlm"
BASE_MODEL_NAME = "local_qwen3_1.7b_base"
_KNOWN_METHOD_ALIASES = {
    "": BASE_MODEL_NAME,
    "base": BASE_MODEL_NAME,
    "baseline": BASE_MODEL_NAME,
    "direct": BASE_MODEL_NAME,
    "rlm": RLM_MODEL_NAME,
}
MODEL_PARAMS_B = {
    RLM_MODEL_NAME: 1.7,
    BASE_MODEL_NAME: 1.7,
}

# Experiment metadata used in the output JSON
_EXPERIMENT_META: dict[str, dict[str, Any]] = {
    "sniah_retrieval": {
        "description": (
            "S-NIAH (Single Needle-in-a-Haystack): Retrieve a specific hidden "
            "fact embedded in a large corpus of unrelated text."
        ),
        "primary_metric": "accuracy",
        "metrics": {
            "accuracy": {"higher_is_better": True, "coefficient": 1.0},
            "exact_match_rate": {"higher_is_better": True, "coefficient": 0.25},
            "coverage": {"higher_is_better": True, "coefficient": 0.2},
            "model_params_B": {"higher_is_better": False, "coefficient": -0.05},
            "generated_tokens_avg": {"higher_is_better": False, "coefficient": -0.1},
            "root_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
            "sub_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
        },
    },
    "oolong_aggregation": {
        "description": (
            "Scaled OOLONG (trec_coarse-style): Long-context reasoning benchmark "
            "requiring semantic transformation of input chunks then aggregation. "
            "Local reproduction slice uses ~40K characters / ~10K estimated tokens. "
            "Linear O(N) processing complexity."
        ),
        "primary_metric": "accuracy",
        "metrics": {
            "accuracy": {"higher_is_better": True, "coefficient": 1.0},
            "exact_match_rate": {"higher_is_better": True, "coefficient": 0.25},
            "numeric_parse_rate": {"higher_is_better": True, "coefficient": 0.15},
            "coverage": {"higher_is_better": True, "coefficient": 0.2},
            "model_params_B": {"higher_is_better": False, "coefficient": -0.05},
            "generated_tokens_avg": {"higher_is_better": False, "coefficient": -0.1},
            "root_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
            "sub_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
        },
    },
    "oolong_pairs": {
        "description": (
            "Scaled OOLONG-Pairs smoke slice: Quadratic-complexity task requiring "
            "pairwise aggregation of all entries. Local reproduction evaluates one "
            "synthetic instance. O(N^2) processing complexity."
        ),
        "primary_metric": "f1",
        "metrics": {
            "f1": {"higher_is_better": True, "coefficient": 1.0},
            "pair_precision": {"higher_is_better": True, "coefficient": 0.25},
            "pair_recall": {"higher_is_better": True, "coefficient": 0.25},
            "coverage": {"higher_is_better": True, "coefficient": 0.2},
            "model_params_B": {"higher_is_better": False, "coefficient": -0.05},
            "generated_tokens_avg": {"higher_is_better": False, "coefficient": -0.1},
            "root_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
            "sub_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
        },
    },
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate RLM paper reproduction results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_PROJECT_ROOT / "checkpoints",
        help=(
            "Directory containing result JSON files "
            "(sniah_results.json, oolong_results.json, oolong_pairs_results.json). "
            "Defaults to checkpoints/ under the repository root."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_PROJECT_ROOT / "scoring" / "scores.json",
        help="Path to write scores.json. Defaults to scoring/scores.json under the repository root.",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print per-experiment details."
    )
    return parser


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------


def load_results(filepath: Path) -> list[dict]:
    """
    Load and validate a result JSON file.

    Expected structure: a list of dicts, each with at least
    'question', 'answer', and 'predicted' string fields.

    Args:
        filepath: Path to the JSON file.

    Returns:
        List of result dicts.

    Raises:
        SystemExit: If the file is missing, malformed, or has the wrong schema.
    """
    if not filepath.exists():
        print(f"ERROR: Result file not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(filepath, encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        print(f"ERROR: Could not parse {filepath}: {exc}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, list):
        print(
            f"ERROR: {filepath} does not contain a JSON list (got {type(data).__name__}).",
            file=sys.stderr,
        )
        sys.exit(1)

    for i, item in enumerate(data):
        if not isinstance(item, dict):
            print(
                f"ERROR: Item {i} in {filepath} is not a dict (got {type(item).__name__}).",
                file=sys.stderr,
            )
            sys.exit(1)
        for field in ("answer", "predicted"):
            if field not in item:
                print(
                    f"WARNING: Item {i} in {filepath} is missing '{field}' field. "
                    "This item will be skipped in scoring.",
                    file=sys.stderr,
                )

    return data


def load_gold_answers(dataset_name: str) -> dict[int, Any]:
    """Load immutable gold answers from data/<dataset>.jsonl by instance id."""
    path = _DATA_DIR / f"{dataset_name}.jsonl"
    if not path.exists():
        print(f"ERROR: Gold dataset not found: {path}", file=sys.stderr)
        sys.exit(1)

    gold: dict[int, Any] = {}
    with open(path, encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"ERROR: Could not parse {path}:{idx + 1}: {exc}", file=sys.stderr)
                sys.exit(1)
            if "answer" not in item:
                print(f"ERROR: Gold item {idx} in {path} is missing 'answer'", file=sys.stderr)
                sys.exit(1)
            gold[idx] = item["answer"]
    return gold


def attach_gold_answers(results: list[dict], dataset_name: str) -> list[dict]:
    """
    Return result rows with `answer` replaced by trusted labels from data/.

    Checkpoint files are method outputs and must not be trusted for ground truth:
    future methods should only control predictions.  We keep all other output
    fields intact for metric and constraint reporting.
    """
    gold = load_gold_answers(dataset_name)
    scored: list[dict] = []
    for fallback_id, item in enumerate(results):
        instance_id = item.get("instance_id", fallback_id)
        if not isinstance(instance_id, int):
            print(
                f"ERROR: Result item {fallback_id} has non-integer instance_id={instance_id!r}",
                file=sys.stderr,
            )
            sys.exit(1)
        if instance_id not in gold:
            print(
                f"ERROR: Result item {fallback_id} references missing gold instance {instance_id} "
                f"for dataset {dataset_name}",
                file=sys.stderr,
            )
            sys.exit(1)
        row = dict(item)
        row["answer"] = gold[instance_id]
        row["instance_id"] = instance_id
        scored.append(row)
    return scored


def compute_metric(results: list[dict], metric_name: str) -> float:
    """
    Dispatch to the appropriate metric function.

    Args:
        results: List of result dicts.
        metric_name: One of 'compute_sniah_accuracy', 'compute_oolong_score',
                     'compute_f1_score'.

    Returns:
        The computed metric value (0.0–100.0).

    Raises:
        ValueError: If metric_name is unknown.
    """
    dispatch = {
        "compute_sniah_accuracy": metrics.compute_sniah_accuracy,
        "compute_oolong_score": metrics.compute_oolong_score,
        "compute_f1_score": metrics.compute_f1_score,
    }
    if metric_name not in dispatch:
        raise ValueError(f"Unknown metric: {metric_name!r}")
    return dispatch[metric_name](results)


def _canonical_method_name(method_token: str) -> str:
    """Return the score key for a filename method token."""
    token = re.sub(r"[^a-zA-Z0-9_.-]+", "_", method_token.strip().lower()).strip("_")
    return _KNOWN_METHOD_ALIASES.get(token, token)


def _parse_result_filename(stem: str) -> tuple[str, str] | None:
    """
    Parse a result filename stem into (experiment_prefix, method_name).

    Supported patterns:
      sniah_results.json                    -> baseline
      sniah_rlm_results.json                -> reproduced method alias
      sniah_results_rlm.json                -> reproduced method alias
      sniah_results_my_new_method.json      -> my_new_method
      oolong_pairs_results_candidate.json   -> candidate
    """
    stem_lower = stem.lower()
    for prefix in sorted(_RESULT_FILE_PREFIXES, key=len, reverse=True):
        prefix_lower = prefix.lower()
        dataset_prefix = prefix_lower.removesuffix("_results")

        if stem_lower == prefix_lower:
            return prefix, _canonical_method_name("")

        suffix_marker = f"{prefix_lower}_"
        if stem_lower.startswith(suffix_marker):
            token = stem_lower[len(suffix_marker) :]
            return prefix, _canonical_method_name(token)

        middle_prefix = f"{dataset_prefix}_"
        if stem_lower.startswith(middle_prefix) and stem_lower.endswith("_results"):
            token = stem_lower[len(middle_prefix) : -len("_results")]
            return prefix, _canonical_method_name(token)

    return None


def build_scores_json(
    results_dir: Path,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Load all result files, compute metrics, and assemble the scores dict.

    Files are discovered dynamically: any JSON file in results_dir whose
    filename matches a known experiment prefix is evaluated. The method key
    is read from the filename so alternative methods can be scored directly.

    Supported filename patterns:
      sniah_results.json           -> sniah_retrieval, baseline
      sniah_rlm_results.json       -> sniah_retrieval, RLM method
      oolong_results.json          -> oolong_aggregation, baseline
      oolong_rlm_results.json      -> oolong_aggregation, RLM method
      oolong_pairs_results.json    -> oolong_pairs, baseline
      oolong_pairs_rlm_results.json -> oolong_pairs, reproduced method
      oolong_pairs_results_new.json -> oolong_pairs, method key "new"

    Args:
        results_dir: Directory containing result JSON files.
        verbose: If True, print per-experiment details.

    Returns:
        A dict suitable for serialisation as scores.json.
    """
    experiments: dict[str, Any] = {}

    json_files = sorted(results_dir.glob("*.json"))
    if not json_files:
        if verbose:
            print("  [SKIP] No .json files found in results directory")
        return {"experiments": experiments}

    for filepath in json_files:
        stem = filepath.stem
        parsed = _parse_result_filename(stem)

        if parsed is None:
            if verbose:
                print(f"  [SKIP] {filepath.name}: no matching experiment")
            continue

        prefix, model_name = parsed
        exp_key, metric_fn_name = _RESULT_FILE_PREFIXES[prefix]
        dataset_name = _EXPERIMENT_DATASETS[exp_key]

        # Load results
        results = attach_gold_answers(load_results(filepath), dataset_name)

        # Compute the primary metric
        primary_metric = _EXPERIMENT_META[exp_key]["primary_metric"]
        score = compute_metric(results, metric_fn_name)

        if verbose:
            print(
                f"  {exp_key} | {model_name} | n={len(results)} | "
                f"{primary_metric}={score:.2f}"
            )

        # Build or update the experiment entry
        if exp_key not in experiments:
            experiments[exp_key] = {
                "description": _EXPERIMENT_META[exp_key]["description"],
                "primary_metric": _EXPERIMENT_META[exp_key]["primary_metric"],
                "metrics": _EXPERIMENT_META[exp_key]["metrics"],
                "results": {},
            }

        result_metrics = {
            primary_metric: round(score, 4),
            "model_params_B": round(_model_params(results, model_name), 4),
            "generated_tokens_avg": round(_average_numeric(results, "tokens_used"), 4),
            "root_calls_avg": round(_average_calls(results, model_name, "root_calls"), 4),
            "sub_calls_avg": round(_average_calls(results, model_name, "sub_calls"), 4),
        }
        result_metrics.update(_auxiliary_metrics(results, dataset_name, exp_key))
        experiments[exp_key]["results"][model_name] = result_metrics

    return {"experiments": experiments}


def _normalise_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _exact_match_rate(results: list[dict]) -> float:
    if not results:
        return 0.0
    correct = sum(
        1
        for item in results
        if _normalise_text(item.get("predicted", "")) == _normalise_text(item.get("answer", ""))
    )
    return 100.0 * correct / len(results)


def _numeric_parse_rate(results: list[dict]) -> float:
    numeric = [item for item in results if _parse_number_for_eval(item.get("answer")) is not None]
    if not numeric:
        return 0.0
    parsed = sum(1 for item in numeric if _parse_number_for_eval(item.get("predicted")) is not None)
    return 100.0 * parsed / len(numeric)


def _parse_number_for_eval(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        return None


def _normalise_pair_items(value: Any) -> set[str]:
    """Normalize scalar labels or user-id pairs into comparable set keys."""
    import ast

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
        parsed_items = _normalise_pair_items(parsed)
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


def _pair_precision_recall(results: list[dict]) -> tuple[float, float]:
    if not results:
        return 0.0, 0.0
    precisions = []
    recalls = []
    for item in results:
        gt_set = _normalise_pair_items(item.get("answer", ""))
        pred_set = _normalise_pair_items(item.get("predicted", ""))
        if not pred_set:
            precisions.append(0.0 if gt_set else 1.0)
        else:
            precisions.append(len(gt_set & pred_set) / len(pred_set))
        if not gt_set:
            recalls.append(0.0 if pred_set else 1.0)
        else:
            recalls.append(len(gt_set & pred_set) / len(gt_set))
    return 100.0 * sum(precisions) / len(precisions), 100.0 * sum(recalls) / len(recalls)


def _coverage(results: list[dict], dataset_name: str) -> float:
    gold = load_gold_answers(dataset_name)
    if not gold:
        return 0.0
    covered = {item.get("instance_id") for item in results if str(item.get("predicted", "")).strip()}
    return 100.0 * len(covered) / len(gold)


def _auxiliary_metrics(results: list[dict], dataset_name: str, exp_key: str) -> dict[str, float]:
    aux: dict[str, float] = {"coverage": round(_coverage(results, dataset_name), 4)}
    if exp_key in {"sniah_retrieval", "oolong_aggregation"}:
        aux["exact_match_rate"] = round(_exact_match_rate(results), 4)
    if exp_key == "oolong_aggregation":
        aux["numeric_parse_rate"] = round(_numeric_parse_rate(results), 4)
    if exp_key == "oolong_pairs":
        precision, recall = _pair_precision_recall(results)
        aux["pair_precision"] = round(precision, 4)
        aux["pair_recall"] = round(recall, 4)
    return aux


def _average_numeric(results: list[dict], field: str) -> float:
    values = []
    for item in results:
        value = item.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
    if not values:
        return 0.0
    return sum(values) / len(values)


def _model_params(results: list[dict], model_name: str) -> float:
    """Use artifact-reported parameter count when present, else known local defaults."""
    observed = _average_numeric(results, "model_params_B")
    if observed:
        return observed
    return MODEL_PARAMS_B.get(model_name, 1.7)


def _average_calls(results: list[dict], model_name: str, field: str) -> float:
    """Average call counters, with conservative fallbacks for older artifacts."""
    values = []
    for item in results:
        value = item.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
            continue
        if field == "root_calls":
            values.append(float(item.get("num_iterations") or 1))
        elif field == "sub_calls":
            values.append(0.0)
    if not values:
        return 0.0
    return sum(values) / len(values)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = _build_argparser()
    args = parser.parse_args(argv)

    results_dir = args.results_dir
    if not results_dir.is_dir():
        print(
            f"ERROR: Results directory does not exist: {results_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Loading results from: {results_dir}")
    scores = build_scores_json(results_dir, verbose=args.verbose)

    if not scores.get("experiments"):
        print("WARNING: No experiments were evaluated. Check that result files exist.", file=sys.stderr)
    else:
        n_exps = len(scores["experiments"])
        print(f"Wrote scores for {n_exps} experiment(s).")

    # Ensure output directory exists
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(scores, fh, indent=2)

    print(f"Scores written to: {args.output}")


if __name__ == "__main__":
    main()
