#!/usr/bin/env python3
"""
Evaluation driver for the RLM paper reproduction.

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

# Mapping from result filename prefix -> (experiment_key, metric_fn)
# The prefix is the filename stem with any _rlm/_base/_baseline suffix stripped.
# Both base and RLM variants of each experiment are supported automatically.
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

# Model name variants written to scores.json. These are local scaled
# reproduction rows; the paper reports Qwen3-8B, Qwen3-Coder, and GPT-5 rows,
# not Qwen3-1.7B accuracy numbers.
RLM_MODEL_NAME = "local_qwen3_1.7b_rlm"
BASE_MODEL_NAME = "local_qwen3_1.7b_base"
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
            "model_params_B": {"higher_is_better": False, "coefficient": -0.05},
            "generated_tokens_avg": {"higher_is_better": False, "coefficient": -0.1},
            "root_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
            "sub_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
        },
    },
    "oolong_aggregation": {
        "description": (
            "OOLONG (trec_coarse split): Long-context reasoning benchmark "
            "requiring semantic transformation of input chunks then aggregation. "
            "~131K tokens. Linear O(N) processing complexity."
        ),
        "primary_metric": "accuracy",
        "metrics": {
            "accuracy": {"higher_is_better": True, "coefficient": 1.0},
            "model_params_B": {"higher_is_better": False, "coefficient": -0.05},
            "generated_tokens_avg": {"higher_is_better": False, "coefficient": -0.1},
            "root_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
            "sub_calls_avg": {"higher_is_better": False, "coefficient": -0.05},
        },
    },
    "oolong_pairs": {
        "description": (
            "OOLONG-Pairs: Quadratic-complexity task requiring pairwise "
            "aggregation of all entries. ~32K tokens. O(N^2) processing complexity."
        ),
        "primary_metric": "f1",
        "metrics": {
            "f1": {"higher_is_better": True, "coefficient": 1.0},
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


# Regex to detect variant markers in filename stems; used by both
# _get_model_variant and _strip_variant so they are always in sync.
_VARIANT_RE = re.compile(r"_(?:rlm|base|baseline)(?=_)|(?:_rlm|_base|_baseline)$", re.IGNORECASE)


def _get_model_variant(stem: str) -> str:
    """
    Determine model variant from a result filename stem.

    Convention:
      - foo_results           -> baseline
      - foo_rlm_results       -> RLM method
      - foo_base_results      -> baseline
      - foo_baseline_results  -> baseline
      - foo_results_rlm       -> RLM method (marker at end)
    """
    stem_lower = stem.lower()
    # Check for variant markers anywhere in the stem (middle or at end)
    if "_rlm" in stem_lower:
        return RLM_MODEL_NAME
    return BASE_MODEL_NAME


def _strip_variant(stem: str) -> str:
    """
    Strip the _rlm/_base/_baseline marker from a filename stem,
    returning the experiment-key prefix (e.g. "sniah_results").

    Handles marker appearing anywhere in the stem:
      sniah_rlm_results  -> sniah_results
      sniah_results_rlm  -> sniah_results
      sniah_base_results -> sniah_results
      sniah_results      -> sniah_results
    """
    return _VARIANT_RE.sub("", stem)


def build_scores_json(
    results_dir: Path,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Load all result files, compute metrics, and assemble the scores dict.

    Files are discovered dynamically: any JSON file in results_dir whose
    stripped filename matches a known experiment prefix is evaluated.
    Both baseline and RLM variants are supported per experiment.

    Supported filename patterns:
      sniah_results.json           -> sniah_retrieval, baseline
      sniah_rlm_results.json       -> sniah_retrieval, RLM method
      oolong_results.json          -> oolong_aggregation, baseline
      oolong_rlm_results.json      -> oolong_aggregation, RLM method
      oolong_pairs_results.json    -> oolong_pairs, baseline
      oolong_pairs_rlm_results.json -> oolong_pairs, RLM method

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
        stripped = _strip_variant(stem)

        if stripped not in _RESULT_FILE_PREFIXES:
            if verbose:
                print(f"  [SKIP] {filepath.name}: no matching experiment")
            continue

        exp_key, metric_fn_name = _RESULT_FILE_PREFIXES[stripped]
        model_name = _get_model_variant(stem)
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

        experiments[exp_key]["results"][model_name] = {
            primary_metric: round(score, 4),
            "model_params_B": MODEL_PARAMS_B.get(model_name, 1.7),
            "generated_tokens_avg": round(_average_numeric(results, "tokens_used"), 4),
            "root_calls_avg": round(_average_calls(results, model_name, "root_calls"), 4),
            "sub_calls_avg": round(_average_calls(results, model_name, "sub_calls"), 4),
        }

    return {"experiments": experiments}


def _average_numeric(results: list[dict], field: str) -> float:
    values = []
    for item in results:
        value = item.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
    if not values:
        return 0.0
    return sum(values) / len(values)


def _average_calls(results: list[dict], model_name: str, field: str) -> float:
    """Average call counters, with conservative fallbacks for older artifacts."""
    values = []
    for item in results:
        value = item.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
            continue
        if field == "root_calls":
            if model_name == RLM_MODEL_NAME:
                values.append(float(item.get("num_iterations") or 0))
            else:
                values.append(1.0)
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
