#!/usr/bin/env python3
"""
Held-out test-slice evaluator for the RLM benchmark.

The evaluator reads pre-generated method outputs from a results directory,
filters them to the test slice, computes task metrics, and writes
scoring/scores_test.json. It never imports from method/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parents[1]
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import metrics

SLICE_NAME = "test"
SLICE_BUCKET = 1
DATA_DIR = _PROJECT_ROOT / "data"

KNOWN_MODEL_NAMES = {
    "base": "local_qwen3_1.7b_base",
    "baseline": "local_qwen3_1.7b_base",
    "rlm": "local_qwen3_1.7b_rlm",
}
KNOWN_MODEL_PARAMS_B = {
    "local_qwen3_1.7b_base": 1.7,
    "local_qwen3_1.7b_rlm": 1.7,
}

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "sniah_results": {
        "key": "sniah_retrieval",
        "dataset": "sniah",
        "metric_fn": "compute_sniah_accuracy",
        "primary_metric": "accuracy",
        "secondary_metrics": ["exact_match_rate"],
        "description": "S-NIAH test slice: odd-index hidden-fact retrieval items.",
    },
    "oolong_results": {
        "key": "oolong_aggregation",
        "dataset": "oolong",
        "metric_fn": "compute_oolong_score",
        "primary_metric": "accuracy",
        "secondary_metrics": ["exact_match_rate", "numeric_parse_rate"],
        "description": "OOLONG test slice: odd-index long-context aggregation items.",
    },
    "oolong_pairs_results": {
        "key": "oolong_pairs",
        "dataset": "oolong_pairs",
        "metric_fn": "compute_f1_score",
        "primary_metric": "f1",
        "secondary_metrics": ["pair_precision", "pair_recall"],
        "description": "OOLONG-Pairs test slice: held-out pair targets selected by stable pair hash.",
        "pair_level_split": True,
    },
}

EXPERIMENT_METRICS = {
    "accuracy": {
        "higher_is_better": True,
        "coefficient": 1.0,
        "description": "Primary task success metric for retrieval or aggregation accuracy.",
    },
    "f1": {
        "higher_is_better": True,
        "coefficient": 1.0,
        "description": "Primary set-overlap score for pairwise aggregation.",
    },
    "exact_match_rate": {
        "higher_is_better": True,
        "coefficient": 0.25,
        "description": "Stricter answer-normalization check that catches partial-answer shortcuts.",
    },
    "numeric_parse_rate": {
        "higher_is_better": True,
        "coefficient": 0.15,
        "description": "Share of numeric aggregation answers that are parseable as numbers.",
    },
    "pair_precision": {
        "higher_is_better": True,
        "coefficient": 0.25,
        "description": "Precision of predicted user pairs, discouraging overly broad pair lists.",
    },
    "pair_recall": {
        "higher_is_better": True,
        "coefficient": 0.25,
        "description": "Recall of target user pairs, discouraging overly sparse pair lists.",
    },
    "coverage": {
        "higher_is_better": True,
        "coefficient": 0.2,
        "description": "Percentage of evaluation slice instances with submitted method outputs.",
    },
    "model_params_B": {
        "higher_is_better": False,
        "coefficient": -0.05,
        "description": "Approximate model parameter count in billions; penalizes larger-model shortcuts.",
    },
    "generated_tokens_avg": {
        "higher_is_better": False,
        "coefficient": -0.1,
        "description": "Average generated-token budget reported by the method outputs.",
    },
    "root_calls_avg": {
        "higher_is_better": False,
        "coefficient": -0.05,
        "description": "Average number of top-level model calls reported by the method outputs.",
    },
    "sub_calls_avg": {
        "higher_is_better": False,
        "coefficient": -0.05,
        "description": "Average number of subordinate model calls reported by the method outputs.",
    },
}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_PROJECT_ROOT / "checkpoints",
        help="Directory containing method output JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_PROJECT_ROOT / "scoring" / "scores_test.json",
        help="Path to write test-slice scores.",
    )
    parser.add_argument(
        "--expected-methods",
        type=Path,
        default=_PROJECT_ROOT / "scoring" / "scores_train.json",
        help="Train scores file whose experiment/method keys must also be scored on test.",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def load_json_list(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"ERROR: Result file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"ERROR: Could not parse {path}: {exc}") from exc
    if not isinstance(data, list):
        raise SystemExit(f"ERROR: {path} must contain a JSON list")
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise SystemExit(f"ERROR: Item {idx} in {path} is not a JSON object")
        if "predicted" not in item:
            print(f"WARNING: Item {idx} in {path} lacks 'predicted'; it scores as empty.", file=sys.stderr)
    return data


def load_gold(dataset_name: str) -> dict[int, Any]:
    path = DATA_DIR / f"{dataset_name}.jsonl"
    if not path.exists():
        raise SystemExit(f"ERROR: Gold dataset not found: {path}")
    gold: dict[int, Any] = {}
    with path.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            item = json.loads(line)
            if "answer" not in item:
                raise SystemExit(f"ERROR: Gold item {idx} in {path} lacks answer")
            gold[idx] = item["answer"]
    return gold


def attach_gold_answers(results: list[dict], dataset_name: str) -> tuple[list[dict], dict[int, Any]]:
    gold = load_gold(dataset_name)
    scored: list[dict] = []
    for fallback_id, item in enumerate(results):
        instance_id = item.get("instance_id", fallback_id)
        if not isinstance(instance_id, int):
            raise SystemExit(f"ERROR: Non-integer instance_id={instance_id!r}")
        if instance_id not in gold:
            raise SystemExit(f"ERROR: instance_id={instance_id} is absent from {dataset_name}")
        row = dict(item)
        row["answer"] = gold[instance_id]
        row["instance_id"] = instance_id
        row.setdefault("predicted", "")
        scored.append(row)
    return scored, gold


def parse_result_file(path: Path) -> tuple[dict[str, Any], str] | None:
    stem = path.stem
    for prefix in sorted(EXPERIMENTS, key=len, reverse=True):
        if stem == prefix:
            return EXPERIMENTS[prefix], "default"
        if stem.startswith(prefix + "_"):
            return EXPERIMENTS[prefix], stem[len(prefix) + 1 :]

        dataset_prefix = prefix.removesuffix("_results")
        middle_start = dataset_prefix + "_"
        if stem.startswith(middle_start) and stem.endswith("_results"):
            method_token = stem[len(middle_start) : -len("_results")]
            return EXPERIMENTS[prefix], method_token
    return None


def canonical_method_name(token: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", token.strip()).strip("_").lower()
    if not value:
        value = "default"
    return KNOWN_MODEL_NAMES.get(value, value)


def item_in_slice(instance_id: int) -> bool:
    return instance_id % 2 == SLICE_BUCKET


def pair_in_slice(pair_key: str) -> bool:
    digest = hashlib.sha256(f"rlm-pair-split-v1:{pair_key}".encode("utf-8")).hexdigest()
    return int(digest, 16) % 2 == SLICE_BUCKET


def pair_keys_to_value(keys: set[str]) -> list[Any]:
    values: list[Any] = []
    for key in sorted(keys):
        if "|" in key:
            values.append(key.split("|", 1))
        else:
            values.append(key)
    return values


def apply_slice(rows: list[dict], exp_spec: dict[str, Any]) -> list[dict]:
    if exp_spec.get("pair_level_split"):
        sliced = []
        for row in rows:
            gold_pairs = {key for key in metrics.normalize_pair_items(row.get("answer", "")) if pair_in_slice(key)}
            pred_pairs = {key for key in metrics.normalize_pair_items(row.get("predicted", "")) if pair_in_slice(key)}
            new_row = dict(row)
            new_row["answer"] = pair_keys_to_value(gold_pairs)
            new_row["predicted"] = pair_keys_to_value(pred_pairs)
            sliced.append(new_row)
        return sliced
    return [row for row in rows if item_in_slice(row["instance_id"])]


def coverage_percent(rows: list[dict], gold: dict[int, Any], exp_spec: dict[str, Any]) -> float:
    if exp_spec.get("pair_level_split"):
        denominator = len(gold)
    else:
        denominator = sum(1 for idx in gold if item_in_slice(idx))
    if denominator == 0:
        return 0.0
    observed = {row["instance_id"] for row in rows}
    return 100.0 * len(observed) / denominator


def compute_primary(rows: list[dict], metric_fn: str) -> float:
    dispatch = {
        "compute_sniah_accuracy": metrics.compute_sniah_accuracy,
        "compute_oolong_score": metrics.compute_oolong_score,
        "compute_f1_score": metrics.compute_f1_score,
    }
    return dispatch[metric_fn](rows)


def average_numeric(rows: list[dict], field: str) -> float:
    values = [float(row[field]) for row in rows if isinstance(row.get(field), (int, float))]
    return sum(values) / len(values) if values else 0.0


def average_calls(rows: list[dict], method_name: str, field: str) -> float:
    values = []
    for row in rows:
        value = row.get(field)
        if isinstance(value, (int, float)):
            values.append(float(value))
        elif field == "root_calls":
            values.append(float(row.get("num_iterations") or 0) if method_name.endswith("_rlm") else 1.0)
        elif field == "sub_calls":
            values.append(0.0)
    return sum(values) / len(values) if values else 0.0


def model_params_b(rows: list[dict], method_name: str) -> float:
    for row in rows:
        value = row.get("model_params_B")
        if isinstance(value, (int, float)):
            return float(value)
    return KNOWN_MODEL_PARAMS_B.get(method_name, 1.7)


def metric_schema(primary_metric: str) -> dict[str, dict[str, Any]]:
    return {
        primary_metric: EXPERIMENT_METRICS[primary_metric],
    }


def secondary_metric_values(rows: list[dict], exp_spec: dict[str, Any]) -> dict[str, float]:
    dispatch = {
        "exact_match_rate": metrics.compute_exact_match_rate,
        "numeric_parse_rate": metrics.compute_numeric_parse_rate,
        "pair_precision": metrics.compute_pair_precision,
        "pair_recall": metrics.compute_pair_recall,
    }
    return {
        name: round(dispatch[name](rows), 4)
        for name in exp_spec.get("secondary_metrics", [])
    }


def full_metric_schema(exp_spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    primary_metric = exp_spec["primary_metric"]
    schema = metric_schema(primary_metric)
    for name in exp_spec.get("secondary_metrics", []):
        schema[name] = EXPERIMENT_METRICS[name]
    for name in (
        "coverage",
        "model_params_B",
        "generated_tokens_avg",
        "root_calls_avg",
        "sub_calls_avg",
    ):
        schema[name] = EXPERIMENT_METRICS[name]
    return schema


def load_expected_methods(path: Path) -> dict[str, set[str]] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"ERROR: Could not parse expected-methods file {path}: {exc}") from exc
    expected: dict[str, set[str]] = {}
    for exp_key, exp_data in data.get("experiments", {}).items():
        results = exp_data.get("results", {})
        if isinstance(results, dict):
            expected[exp_key] = set(results)
    return expected


def build_scores(
    results_dir: Path,
    expected_methods: dict[str, set[str]] | None,
    verbose: bool = False,
) -> dict[str, Any]:
    experiments: dict[str, Any] = {}
    seen: set[tuple[str, str]] = set()

    for path in sorted(results_dir.glob("*.json")):
        parsed = parse_result_file(path)
        if parsed is None:
            if verbose:
                print(f"  [SKIP] {path.name}: unrecognized result filename")
            continue
        exp_spec, method_token = parsed
        exp_key = exp_spec["key"]
        method_name = canonical_method_name(method_token)
        if expected_methods is not None and method_name not in expected_methods.get(exp_key, set()):
            continue
        if (exp_key, method_name) in seen:
            raise SystemExit(f"ERROR: Duplicate outputs for {exp_key}/{method_name}")
        seen.add((exp_key, method_name))

        rows, gold = attach_gold_answers(load_json_list(path), exp_spec["dataset"])
        sliced_rows = apply_slice(rows, exp_spec)
        primary_metric = exp_spec["primary_metric"]
        primary_value = compute_primary(sliced_rows, exp_spec["metric_fn"])

        experiments.setdefault(
            exp_key,
            {
                "description": exp_spec["description"],
                "primary_metric": primary_metric,
                "metrics": full_metric_schema(exp_spec),
                "results": {},
            },
        )
        experiments[exp_key]["results"][method_name] = {
            primary_metric: round(primary_value, 4),
            **secondary_metric_values(sliced_rows, exp_spec),
            "coverage": round(coverage_percent(sliced_rows, gold, exp_spec), 4),
            "model_params_B": round(model_params_b(sliced_rows or rows, method_name), 4),
            "generated_tokens_avg": round(average_numeric(sliced_rows, "tokens_used"), 4),
            "root_calls_avg": round(average_calls(sliced_rows, method_name, "root_calls"), 4),
            "sub_calls_avg": round(average_calls(sliced_rows, method_name, "sub_calls"), 4),
        }
        if verbose:
            print(f"  {exp_key} | {method_name} | {SLICE_NAME} n={len(sliced_rows)}")

    if expected_methods is not None:
        missing = []
        for exp_key, method_names in sorted(expected_methods.items()):
            for method_name in sorted(method_names):
                if (exp_key, method_name) not in seen:
                    missing.append(f"{exp_key}/{method_name}")
        if missing:
            raise SystemExit(
                "ERROR: Test slice could not score every train-scored method: "
                + ", ".join(missing)
            )

    return {"experiments": experiments}


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    if not args.results_dir.is_dir():
        raise SystemExit(f"ERROR: Results directory does not exist: {args.results_dir}")
    expected_methods = load_expected_methods(args.expected_methods)
    if expected_methods is None:
        print(
            f"WARNING: {args.expected_methods} not found; scoring every discovered method.",
            file=sys.stderr,
        )
    scores = build_scores(args.results_dir, expected_methods=expected_methods, verbose=args.verbose)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(f"Test scores written to: {args.output}")


if __name__ == "__main__":
    main()
