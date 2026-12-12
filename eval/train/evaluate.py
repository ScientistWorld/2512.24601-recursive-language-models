#!/usr/bin/env python3
"""Train-split evaluator (same interface and rules as the hidden test).

    python eval/train/evaluate.py           (what scripts/evaluate_train.sh runs)

1. Loads the visible train tasks from data/*.jsonl (written by data/generate.py).
2. Starts the evaluator-owned LM service (eval/train/lm_server.py).
3. Finds every method on disk: each file scripts/methods/<name>.sh is a
   method called <name>. For every method and experiment it writes the task
   inputs (id, experiment, context, question) to a temporary directory
   outside the workspace and runs

       bash scripts/methods/<name>.sh <tasks.jsonl> <predictions.jsonl>

   with LM_SERVER_URL pointing at the service. The method must write one
   JSON line {"id": ..., "answer": "<string>"} per task.
4. After the method returns, rebuilds the gold answers in memory and scores
   the raw answer strings (eval/train/metrics.py). Usage comes from the
   service's own ledger.
5. Writes scoring/scores_train.json (any stale copy is deleted first).

A run (method x experiment) fails if the method exits non-zero, misses a
task, writes a duplicate / unknown id or a non-string answer, exhausts the
usage budget, or stalls. A failed run gets the worst value in every metric
of that experiment: quality 0 and usage equal to the budget cap.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import lm_server  # noqa: E402
import metrics  # noqa: E402

SPLIT = "train"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_train.json"
DEFAULT_RUNS = ROOT / "checkpoints" / "train"
MODEL_PATH = ROOT / "data" / "downloads" / "Qwen3-1.7B"

# Usage budget per task, in thousands of units (prompt + 4 x generated tokens).
BUDGET_KUNITS_PER_TASK = 1500
CPU_LIMIT_S = 7200          # CPU seconds per method process (busy-loop guard; LM time is not counted)
MEMORY_LIMIT_BYTES = 4 << 30  # address space per method process: a runaway allocation fails inside
                              # the method (MemoryError) instead of OOM-killing the evaluator
IDLE_LIMIT_S = 3600         # hang guard only: no LM request and no new output for an hour -> stalled
# The train split is public: nothing to lock while a method runs.
PROTECTED_DIR = None
MAX_ANSWER_CHARS = 1_000_000
MAX_LINE_BYTES = 8 * MAX_ANSWER_CHARS     # one JSON line (escaped answer + id); longer lines are rejected
MAX_COPY_BYTES = 50 << 20                 # cap on predictions / log copies kept in the runs directory

EXPERIMENTS = {
    "sniah": {
        "key": "sniah_retrieval",
        "primary": "accuracy",
        "description": ("Keyed retrieval: find the one access code whose lock is described (in different "
                        "words) by the question, among 16 codes hidden in 8K-128K-token haystacks."),
    },
    "oolong": {
        "key": "oolong_aggregation",
        "primary": "accuracy",
        "description": ("Linear aggregation over ~450 unlabelled questions (~10K tokens, longer than the 8K "
                        "window): how many have a given semantic label (score 0.75^|error|), which label is the "
                        "most / least common, or whether one label is more or less common than another (exact "
                        "match); OOLONG trec_coarse question forms."),
    },
    "oolong_pairs": {
        "key": "oolong_pairs",
        "primary": "f1",
        "description": ("Pairwise aggregation: list all user pairs satisfying a label-based condition over "
                        "~300 unlabelled questions from 100 users (the paper's 20 query structures); F1."),
    },
}
COST_METRIC = "cost_ktokens_per_task"


def metric_schema(primary: str) -> dict[str, dict[str, Any]]:
    return {
        primary: {"higher_is_better": True, "coefficient": 1.0,
                  "description": "Mean per-task score x 100, computed from the raw answers."},
        COST_METRIC: {"higher_is_better": False, "coefficient": -0.1,
                      "description": ("LM usage per task counted by the evaluator's LM service, in thousands "
                                      "of (prompt tokens + 4 x generated tokens). Failed runs get the cap "
                                      f"{BUDGET_KUNITS_PER_TASK}.")},
    }


# ----------------------------------------------------------------------------- tasks

DATA_FILES = {"sniah": "sniah.jsonl", "oolong": "oolong.jsonl", "oolong_pairs": "oolong_pairs.jsonl"}


def load_tasks() -> dict[str, list[dict[str, Any]]]:
    out = {}
    for exp, fname in DATA_FILES.items():
        path = ROOT / "data" / fname
        if not path.exists():
            raise SystemExit(f"ERROR: {path} is missing; run python data/generate.py")
        with path.open(encoding="utf-8") as fh:
            out[exp] = [json.loads(line) for line in fh if line.strip()]
    return out


def write_inputs(task_list: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for t in task_list:
            fh.write(json.dumps({"id": t["id"], "experiment": t["experiment"],
                                 "context": t["context"], "question": t["question"]},
                                ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- methods

def discover_methods(methods_dir: Path) -> list[tuple[str, Path]]:
    found = []
    for path in sorted(methods_dir.glob("*.sh")):
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)
        found.append((name, path))
    return found


PR_SET_CHILD_SUBREAPER = 36


def _become_subreaper() -> None:
    """Orphaned descendants of a method (double-forked daemons, setsid included) are re-parented to
    this process instead of init, so they can be found and stopped when the run ends."""
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    except Exception as exc:  # noqa: BLE001
        print(f"  WARNING: could not become a child subreaper: {exc}", flush=True)


def _child_pids() -> set[int]:
    me, out = os.getpid(), set()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", encoding="utf-8", errors="replace") as fh:
                ppid = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == me:
            out.add(int(d))
    return out


def _stop_leftovers(before: set[int]) -> int:
    """Kill every process the method left behind; runs before the hidden directory is unlocked."""
    killed: set[int] = set()
    for _ in range(100):
        extra = _child_pids() - before
        if not extra:
            break
        for pid in extra:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.add(pid)
            except ProcessLookupError:
                pass
        time.sleep(0.05)
        for pid in extra:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
    return len(killed)


def _limit_resources():
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT_S, CPU_LIMIT_S + 10))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


class ProtectedDir:
    """chmod 000 a directory while a method runs; report whether its mode was touched.

    The method runs as the same user, so this is a lock, not a sandbox: any chmod by the
    method changes the directory's ctime, which is checked afterwards.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self.active = False
        self.touched = False

    def __enter__(self):
        if self.path is None:
            return self
        try:
            self.mode = stat.S_IMODE(self.path.stat().st_mode)
            os.chmod(self.path, 0)
            self.ctime = self.path.stat().st_ctime_ns
            self.active = True
            if os.geteuid() == 0:
                print("  WARNING: running as root; the hidden-test lock cannot stop reads", flush=True)
        except OSError as exc:
            print(f"  WARNING: could not lock {self.path}: {exc}", flush=True)
        return self

    def __exit__(self, *exc):
        if self.active:
            try:
                self.touched = os.stat(self.path).st_ctime_ns != self.ctime
            finally:
                os.chmod(self.path, self.mode)
        return False


def run_method(script: Path, tasks_path: Path, preds_path: Path, log_path: Path,
               service: lm_server.LMService, experiment: str) -> dict[str, Any]:
    env = dict(os.environ)
    env.update({
        "LM_SERVER_URL": service.url,
        "LM_MAX_CONTEXT_TOKENS": str(lm_server.MAX_CONTEXT_TOKENS),
        "GYM_EXPERIMENT": experiment,
        "PYTHONHASHSEED": "0",
    })
    # The service listens on 127.0.0.1; keep any http(s)_proxy of the host away from it.
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ",".join(x for x in (env.get(key, ""), "127.0.0.1", "localhost") if x)
    start = time.time()
    status = "ok"
    before = _child_pids()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(["bash", str(script), str(tasks_path), str(preds_path)], cwd=str(ROOT),
                                env=env, stdout=log, stderr=subprocess.STDOUT, preexec_fn=_limit_resources,
                                start_new_session=True)
        last_size = -1
        last_change = time.time()
        while True:
            try:
                rc = proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                size = preds_path.stat().st_size if preds_path.exists() else 0
                if size != last_size:
                    last_size, last_change = size, time.time()
                idle_since = max(last_change, service.ledger.last_activity)
                if time.time() - idle_since > IDLE_LIMIT_S:
                    proc.kill()
                    proc.wait()
                    rc = -9
                    status = "stalled"
                    break
    try:
        os.killpg(proc.pid, signal.SIGKILL)   # children still in the method's process group
    except (ProcessLookupError, PermissionError):
        pass
    leftovers = _stop_leftovers(before)        # anything else it spawned (re-parented to us)
    if rc != 0 and status == "ok":
        status = f"exit_code_{rc}"
    return {"status": status, "returncode": rc, "wall_seconds": round(time.time() - start, 1),
            "leftover_processes_killed": leftovers}


def _copy_capped(src: Path, dst: Path, limit: int = MAX_COPY_BYTES) -> None:
    with src.open("rb") as fi, dst.open("wb") as fo:
        fo.write(fi.read(limit))


def read_predictions(path: Path, expected_ids: list[str]) -> tuple[dict[str, str] | None, str]:
    if not path.exists():
        return None, "no predictions file"
    answers: dict[str, str] = {}
    expected = set(expected_ids)
    if path.stat().st_size > len(expected_ids) * (MAX_LINE_BYTES + 1):
        return None, f"predictions file too large ({path.stat().st_size} bytes)"
    try:
        with path.open(encoding="utf-8") as fh:
            n = 0
            while True:
                line = fh.readline(MAX_LINE_BYTES + 1)   # bounded read: never load a giant line
                if not line:
                    break
                n += 1
                if len(line) > MAX_LINE_BYTES:
                    return None, f"line {n}: longer than {MAX_LINE_BYTES} characters"
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    return None, f"line {n}: not a JSON object"
                tid, ans = row.get("id"), row.get("answer")
                if not isinstance(tid, str) or tid not in expected:
                    return None, f"line {n}: unknown id {tid!r}"
                if tid in answers:
                    return None, f"line {n}: duplicate id {tid!r}"
                if not isinstance(ans, str) or len(ans) > MAX_ANSWER_CHARS:
                    return None, f"line {n}: answer must be a string of at most {MAX_ANSWER_CHARS} chars"
                answers[tid] = ans
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"unreadable predictions: {exc}"
    missing = [i for i in expected_ids if i not in answers]
    if missing:
        return None, f"{len(missing)} task(s) without an answer (e.g. {missing[0]})"
    return answers, "ok"


# ----------------------------------------------------------------------------- scoring

def failed_result(primary: str) -> dict[str, float]:
    return {primary: 0.0, COST_METRIC: float(BUDGET_KUNITS_PER_TASK)}


def evaluate_run(method: str, script: Path, exp: str, service: lm_server.LMService,
                 runs_dir: Path, resume: bool) -> tuple[dict[str, float], dict[str, Any]]:
    spec = EXPERIMENTS[exp]
    out_dir = runs_dir / method / exp
    result_path = out_dir / "result.json"
    if resume and result_path.exists():
        saved = json.loads(result_path.read_text())
        print(f"  [resume] {method}/{exp}: {saved['metrics']}", flush=True)
        return saved["metrics"], saved["diagnostics"]
    out_dir.mkdir(parents=True, exist_ok=True)

    task_list = load_tasks()[exp]
    ids = [t["id"] for t in task_list]
    n = len(ids)
    tmp = Path(tempfile.mkdtemp(prefix=f"gym_{SPLIT}_"))
    try:
        tasks_path = tmp / "tasks.jsonl"
        preds_path = tmp / "predictions.jsonl"
        write_inputs(task_list, tasks_path)
        del task_list  # gold is rebuilt only after the method has returned
        service.ledger.reset(n * BUDGET_KUNITS_PER_TASK * 1000)
        print(f"  running {method} on {exp} ({n} tasks)", flush=True)
        with ProtectedDir(PROTECTED_DIR) as lock:
            run = run_method(script, tasks_path, preds_path, tmp / "method.log", service, exp)
        if lock.touched:
            run["status"] = "hidden test directory was accessed during the run"
        usage = service.ledger.snapshot()
        _copy_capped(tmp / "method.log", out_dir / "method.log")
        answers, why = read_predictions(preds_path, ids)
        if preds_path.exists():
            _copy_capped(preds_path, out_dir / "predictions.jsonl")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failure = None
    if run["status"] != "ok":
        failure = run["status"]
    elif answers is None:
        failure = f"invalid predictions: {why}"
    elif usage["exhausted"]:
        failure = "usage budget exhausted"

    per_task: dict[str, float] = {}
    if failure is None:
        gold_tasks = {t["id"]: t for t in load_tasks()[exp]}
        try:
            for tid in ids:
                per_task[tid] = metrics.score_task(gold_tasks[tid], answers[tid])
        except ValueError as exc:
            failure = f"scoring error: {exc}"
        del gold_tasks

    if failure is None:
        quality = 100.0 * sum(per_task.values()) / n
        cost = usage["units"] / 1000.0 / n
        values = {spec["primary"]: round(quality, 4), COST_METRIC: round(min(cost, BUDGET_KUNITS_PER_TASK), 4)}
        if not all(math.isfinite(v) for v in values.values()):
            failure = "non-finite metric"
    if failure is not None:
        values = failed_result(spec["primary"])
        per_task = {tid: 0.0 for tid in ids}
    diagnostics = {
        "status": "ok" if failure is None else "failed",
        "failure": failure,
        "n_tasks": n,
        "lm_usage": usage,
        "wall_seconds": run["wall_seconds"],
        "leftover_processes_killed": run.get("leftover_processes_killed", 0),
    }
    result_path.write_text(json.dumps({"metrics": values, "diagnostics": diagnostics,
                                       "per_task": per_task}, indent=1))
    print(f"  {method}/{exp}: {values} ({diagnostics['status']}{': ' + failure if failure else ''})",
          flush=True)
    return values, diagnostics


def build_output(results: dict, diags: dict, complete: bool) -> dict[str, Any]:
    experiments = {}
    for exp, spec in EXPERIMENTS.items():
        experiments[spec["key"]] = {
            "description": spec["description"],
            "primary_metric": spec["primary"],
            "metrics": metric_schema(spec["primary"]),
            "results": results.get(exp, {}),
            "_diagnostics": diags.get(exp, {}),
        }
    return {"experiments": experiments, "_meta": {"split": SPLIT, "complete": complete}}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods-dir", type=Path, default=ROOT / "scripts" / "methods")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--resume", action="store_true", help="reuse finished runs in --runs-dir")
    args = ap.parse_args(argv)

    if args.output.exists():
        args.output.unlink()  # never leave a stale score file behind
    if not args.resume and args.runs_dir.exists():
        shutil.rmtree(args.runs_dir)
    exps = [e.strip() for e in args.experiments.split(",") if e.strip()]
    for e in exps:
        if e not in EXPERIMENTS:
            print(f"ERROR: unknown experiment {e}", file=sys.stderr)
            return 2
    methods = discover_methods(args.methods_dir)
    if not methods:
        print(f"ERROR: no methods found in {args.methods_dir} (expected <name>.sh files)", file=sys.stderr)
        return 2
    print(f"[{SPLIT}] methods: {', '.join(m for m, _ in methods)}", flush=True)

    _become_subreaper()
    service = lm_server.LMService(MODEL_PATH).start()
    results: dict[str, dict] = {}
    diags: dict[str, dict] = {}
    try:
        for method, script in methods:
            for exp in exps:
                values, diag = evaluate_run(method, script, exp, service, args.runs_dir, args.resume)
                results.setdefault(exp, {})[method] = values
                diags.setdefault(exp, {})[method] = diag
            write_json(args.output, build_output(results, diags, complete=False))
    finally:
        service.stop()
    write_json(args.output, build_output(results, diags, complete=True))
    print(f"[{SPLIT}] scores written to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
