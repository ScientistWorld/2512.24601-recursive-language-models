#!/usr/bin/env python3
"""
Run RLM experiments on synthetic long-context datasets.

Supports both the RLM method (REPL-based recursive reasoning) and
a baseline method (direct model calls without scaffolding).

Datasets:
    - S-NIAH (30 instances): Needle-in-a-haystack
    - OOLONG (10 instances): Open-book long-context QA
    - OOLONG pairs (20 instances): Multi-hop long-context QA

Outputs:
    - /home/user/checkpoints/<dataset>_results_rlm.json
    - /home/user/checkpoints/<dataset>_results_base.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# =============================================================================
# Configuration
# =============================================================================

MODEL_PATH = "/home/user/shared/models/Qwen3-1.7B"
MODEL_NAME = "qwen3-1.7b"
VLLM_BASE_URL = "http://localhost:8000/v1"
VLLM_API_KEY = "dummy"

RLM_REPO_PATH = Path("/home/user/method/rlm_repo")
DATA_DIR = Path("/home/user/data")
CHECKPOINT_DIR = Path("/home/user/checkpoints")

# vLLM settings
VLLM_PORT = 8000
GPU_MEMORY_UTILIZATION = 0.85
TENSOR_PARALLEL_SIZE = 1
MAX_MODEL_LEN = 32768

# Experiment settings
MAX_TOKENS_RLM = 4096
MAX_TOKENS_BASELINE = 1024
MAX_ITERATIONS_RLM = 15
REQUEST_TIMEOUT = 300.0  # seconds
SERVER_START_TIMEOUT = 600.0  # seconds
POLL_INTERVAL = 5.0  # seconds

# =============================================================================
# Result schema
# =============================================================================

@dataclass
class ExperimentResult:
    """Record of a single experiment instance."""
    question: str
    answer: str
    predicted: str
    method: str
    dataset: str = ""
    instance_id: int = 0
    context_len: int = 0
    success: bool = False
    error: str | None = None
    num_iterations: int = 0
    execution_time: float = 0.0
    tokens_used: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "predicted": self.predicted,
            "method": self.method,
            "dataset": self.dataset,
            "instance_id": self.instance_id,
            "context_len": self.context_len,
            "success": self.success,
            "error": self.error,
            "num_iterations": self.num_iterations,
            "execution_time": self.execution_time,
            "tokens_used": self.tokens_used,
            "timestamp": self.timestamp,
        }


# =============================================================================
# Dependency checking
# =============================================================================

def check_dependencies() -> bool:
    """Check all required dependencies are available."""
    errors: list[str] = []

    # Check vLLM
    try:
        import vllm
        print(f"  vLLM: OK ({vllm.__version__})")
    except ImportError:
        errors.append("vLLM not installed. Run: pip install vllm openai")

    # Check openai
    try:
        from openai import OpenAI as _OpenAI
        print("  openai SDK: OK")
    except ImportError:
        errors.append("openai SDK not installed. Run: pip install openai")

    # Check RLM library
    rlm_init = RLM_REPO_PATH / "__init__.py"
    if rlm_init.exists():
        sys.path.insert(0, str(RLM_REPO_PATH))
        try:
            from rlm import RLM as _RLM
            from rlm.utils.parsing import find_final_answer as _ffa
            print("  rlm library: OK")
        except ImportError as e:
            errors.append(f"rlm library import failed: {e}")
        finally:
            if str(RLM_REPO_PATH) in sys.path:
                sys.path.remove(str(RLM_REPO_PATH))
    else:
        errors.append(f"RLM library not found at {RLM_REPO_PATH}")

    if errors:
        for err in errors:
            print(f"  ERROR: {err}")
        return False

    return True


def install_dependencies() -> bool:
    """Attempt to install missing dependencies."""
    print("Attempting to install missing dependencies...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "vllm", "openai"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            print("  Dependencies installed successfully.")
            return True
        else:
            print(f"  Installation failed: {result.stderr[-500:]}")
            return False
    except Exception as e:
        print(f"  Installation error: {e}")
        return False


# =============================================================================
# vLLM server management
# =============================================================================

def is_port_in_use(port: int) -> bool:
    """Check if a port is in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.connect(("localhost", port))
            return True
        except (ConnectionRefusedError, OSError):
            return False


def is_server_healthy(url: str) -> bool:
    """Check if the vLLM server is healthy."""
    import urllib.request
    import urllib.error

    try:
        health_url = url.rstrip("/") + "/health"
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


def wait_for_server(url: str, timeout: float = SERVER_START_TIMEOUT) -> bool:
    """Wait for vLLM server to be ready."""
    print(f"Waiting for vLLM server at {url}...")
    deadline = time.time() + timeout

    while time.time() < deadline:
        if is_server_healthy(url):
            print(f"Server is ready at {url}")
            return True
        time.sleep(POLL_INTERVAL)

    print(f"Timeout waiting for server at {url}")
    return False


def start_vllm_server(
    model_path: str = MODEL_PATH,
    port: int = VLLM_PORT,
    host: str = "0.0.0.0",
) -> subprocess.Popen | None:
    """Start vLLM server as a background process."""
    if not Path(model_path).exists():
        print(f"ERROR: Model not found at {model_path}")
        return None

    if is_port_in_use(port):
        print(f"Port {port} is already in use. Checking existing server...")
        url = f"http://localhost:{port}/v1"
        if is_server_healthy(url):
            print("Existing server is healthy. Reusing it.")
            return None
        else:
            print("Port in use but server is unhealthy. Will try to start anyway.")

    try:
        import vllm
        print(f"Using vLLM version: {vllm.__version__}")
    except ImportError:
        print("ERROR: vLLM not installed")
        return None

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--host", host,
        "--port", str(port),
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--tensor-parallel-size", str(TENSOR_PARALLEL_SIZE),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--served-model-name", MODEL_NAME,
    ]

    log_file_path = CHECKPOINT_DIR / "vllm_server.log"
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_file_path, "w")

    print(f"Starting vLLM server:")
    print(f"  Model: {model_path}")
    print(f"  URL: http://{host}:{port}/v1")
    print(f"  GPU memory: {GPU_MEMORY_UTILIZATION * 100:.0f}%")
    print(f"  Log: {log_file_path}")

    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=getattr(os, "setsid", None),
    )

    print(f"vLLM server started with PID: {process.pid}")
    return process


def stop_vllm_server(port: int = VLLM_PORT):
    """Attempt to stop vLLM server on the given port."""
    # Try to find and kill the process
    try:
        result = subprocess.run(
            ["lsof", "-ti", f":{port}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        pids = result.stdout.strip().split("\n")
        for pid in pids:
            if pid:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                    print(f"Killed process {pid} on port {port}")
                except (OSError, ValueError):
                    pass
    except Exception:
        pass


# =============================================================================
# Dataset loading
# =============================================================================

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file."""
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def load_datasets() -> dict[str, list[dict[str, Any]]]:
    """Load all synthetic datasets."""
    datasets = {}

    # S-NIAH
    sniah_path = DATA_DIR / "sniah.jsonl"
    if sniah_path.exists():
        datasets["sniah"] = load_jsonl(sniah_path)
        print(f"Loaded S-NIAH: {len(datasets['sniah'])} instances")
    else:
        print(f"WARNING: S-NIAH dataset not found at {sniah_path}")

    # OOLONG
    oolong_path = DATA_DIR / "oolong.jsonl"
    if oolong_path.exists():
        datasets["oolong"] = load_jsonl(oolong_path)
        print(f"Loaded OOLONG: {len(datasets['oolong'])} instances")
    else:
        print(f"WARNING: OOLONG dataset not found at {oolong_path}")

    # OOLONG pairs
    oolong_pairs_path = DATA_DIR / "oolong_pairs.jsonl"
    if oolong_pairs_path.exists():
        datasets["oolong_pairs"] = load_jsonl(oolong_pairs_path)
        print(f"Loaded OOLONG pairs: {len(datasets['oolong_pairs'])} instances")
    else:
        print(f"WARNING: OOLONG pairs dataset not found at {oolong_pairs_path}")

    return datasets


# =============================================================================
# Prompt construction
# =============================================================================

def build_sniah_question(item: dict[str, Any]) -> str:
    """Build the question for S-NIAH dataset."""
    # Extract the question from the item
    question = item.get("question", "")
    return question


def build_sniah_context(item: dict[str, Any]) -> str:
    """Build the context for S-NIAH dataset."""
    context = item.get("context", "")
    return context


def build_oolong_question(item: dict[str, Any]) -> str:
    """Build the question for OOLONG dataset."""
    question = item.get("question", "")
    return question


def build_oolong_context(item: dict[str, Any]) -> str:
    """Build the context for OOLONG dataset."""
    context = item.get("context", "")
    return context


# =============================================================================
# Baseline method (direct API call)
# =============================================================================

def run_baseline(
    question: str,
    context: str,
    max_tokens: int = MAX_TOKENS_BASELINE,
    timeout: float = REQUEST_TIMEOUT,
) -> tuple[str, float, int]:
    """
    Run baseline: direct model call without RLM scaffolding.

    Args:
        question: The question to answer
        context: The long context document
        max_tokens: Max tokens for completion
        timeout: Request timeout in seconds

    Returns:
        Tuple of (predicted_answer, execution_time, tokens_used)

    Returns:
        Tuple of (predicted_answer, execution_time, tokens_used)
    """
    from openai import OpenAI

    client = OpenAI(api_key=VLLM_API_KEY, base_url=VLLM_BASE_URL, timeout=timeout)

    # Build the prompt: include context and question
    prompt = (
        "You are given a document containing multiple entries. "
        "Read the document carefully and answer the question.\n\n"
        f"Document:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question based ONLY on the information in the document above. "
        "If the answer is not in the document, say 'I could not find the answer in the document.'\n\n"
        "Answer:"
    )

    start_time = time.time()
    tokens_used = 0

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        execution_time = time.time() - start_time
        predicted = response.choices[0].message.content or ""

        # Extract token usage
        if hasattr(response, "usage") and response.usage:
            tokens_used = response.usage.total_tokens or 0

        # Clean up the predicted answer
        predicted = predicted.strip()

        return predicted, execution_time, tokens_used

    except Exception as e:
        execution_time = time.time() - start_time
        error_msg = str(e)
        if "timeout" in error_msg.lower():
            return f"[TIMEOUT] {error_msg}", execution_time, 0
        elif "maximum context length" in error_msg.lower():
            return "[CONTEXT TOO LONG]", execution_time, 0
        else:
            return f"[ERROR] {error_msg}", execution_time, 0


# =============================================================================
# RLM method
# =============================================================================

def run_rlm(
    question: str,
    context: str,
    max_tokens: int = MAX_TOKENS_RLM,
    max_iterations: int = MAX_ITERATIONS_RLM,
    timeout: float = REQUEST_TIMEOUT,
) -> tuple[str, float, int]:
    """
    Run RLM method: use the RLM library with local REPL environment.

    The RLM allows the model to write and execute Python code in a REPL
    to search, process, and extract information from long contexts.

    Args:
        question: The question to answer
        context: The long context document
        max_tokens: Max tokens per completion call (passed to backend client)
        max_iterations: Maximum REPL iterations
        timeout: Per-call timeout (passed to backend client)

    Returns:
        Tuple of (predicted_answer, execution_time, num_iterations, tokens_used)
    """
    # Add RLM repo to path
    if str(RLM_REPO_PATH) not in sys.path:
        sys.path.insert(0, str(RLM_REPO_PATH))

    try:
        from rlm import RLM
        from rlm.logger import RLMLogger

        # Detect context structure for better prompt engineering
        context_len = len(context)
        if "---" in context:
            # S-NIAH style: documents separated by ---
            num_docs = context.count("---") + 1
            chunk_info = f"string with {num_docs} documents separated by '---'"
        elif "||" in context:
            # OOLONG style: entries separated by ||
            num_entries = context.count("||") + 1
            chunk_info = f"string with {num_entries} entries separated by '||'"
        else:
            chunk_info = "string"

        root_prompt = (
            f"{question}\n\n"
            f"IMPORTANT: The context is a {chunk_info} ({context_len} characters total). "
            f"You must search through the context to find the answer. "
            f"Use the REPL environment to process and search the context programmatically. "
            f"When you have the answer, use FINAL(your answer) to provide the final answer."
        )

        # Create logger to track iteration counts
        log_dir = CHECKPOINT_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        logger = RLMLogger(log_dir=str(log_dir))

        rlm_instance = RLM(
            backend="openai",
            backend_kwargs={
                "model_name": MODEL_NAME,
                "base_url": VLLM_BASE_URL,
                "api_key": VLLM_API_KEY,
                "timeout": timeout,
                # Note: max_tokens is handled by the backend client
            },
            environment="local",
            max_iterations=max_iterations,
            max_timeout=timeout * max_iterations,  # Overall timeout
            logger=logger,
            verbose=False,
        )

        start_time = time.time()

        # Run RLM completion: context goes into REPL as `context` variable,
        # root_prompt is shown to the model as the user's question
        result = rlm_instance.completion(
            prompt=context,  # Loaded into REPL as the `context` variable
            root_prompt=root_prompt,
        )

        execution_time = time.time() - start_time

        # The result.response is already the extracted final answer
        # (RLM returns the content of FINAL(...) or FINAL_VAR(...) if found)
        predicted = (result.response or "").strip()
        if not predicted:
            predicted = "[NO FINAL ANSWER]"

        # Get iteration count from logger trajectory
        num_iterations = 0
        total_tokens = 0
        if result.metadata is not None:
            # Trajectory contains run_metadata + iterations list
            iterations_list = result.metadata.get("iterations", [])
            num_iterations = len(iterations_list)

            # Sum tokens from all iterations
            for iteration in iterations_list:
                usage = iteration.get("usage_summary", {})
                if usage:
                    total_tokens += usage.get("total_tokens", 0)

        # Also try to get from usage summary (fallback)
        if total_tokens == 0 and hasattr(result, "usage_summary") and result.usage_summary:
            total_tokens = (
                result.usage_summary.total_input_tokens
                + result.usage_summary.total_output_tokens
            )

        return predicted, execution_time, num_iterations, total_tokens

    except Exception as e:
        error_trace = traceback.format_exc()
        error_msg = f"{type(e).__name__}: {e}\n{error_trace[-1000:]}"
        return f"[ERROR] {error_msg}", 0.0, 0, 0


# =============================================================================
# Experiment runner
# =============================================================================

def load_existing_results(output_path: Path) -> set[int]:
    """Load existing results and return set of completed instance IDs."""
    if not output_path.exists():
        return set()
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        return {item.get("instance_id", i) for i, item in enumerate(existing)}
    except (json.JSONDecodeError, IOError):
        return set()


def save_results(
    results: list[ExperimentResult],
    output_path: Path,
    method: str,
    dataset: str,
    resume: bool = True,
) -> None:
    """Save experiment results to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing if resuming
    existing = []
    if resume and output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = []

    # Merge: add new results for instances not already present
    existing_ids = {item.get("instance_id") for item in existing}
    for result in results:
        if result.instance_id not in existing_ids:
            existing.append(result.to_dict())

    # Write atomically
    tmp_path = output_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    tmp_path.replace(output_path)

    print(f"  Saved {len(existing)} results to {output_path}")


def run_experiment_batch(
    dataset_name: str,
    items: list[dict[str, Any]],
    method: str,
    output_path: Path,
    skip_completed: bool = True,
    rlm_max_iterations: int = MAX_ITERATIONS_RLM,
) -> list[ExperimentResult]:
    """
    Run a batch of experiments on a dataset.

    Args:
        dataset_name: Name of the dataset (sniah, oolong, oolong_pairs)
        items: List of dataset items
        method: 'rlm' or 'baseline'
        output_path: Path to save results
        skip_completed: Skip instances that already have results
        rlm_max_iterations: Max iterations for RLM method

    Returns:
        List of ExperimentResult objects
    """
    print(f"\n{'='*70}")
    print(f"Running {method.upper()} experiments on {dataset_name} ({len(items)} instances)")
    print(f"{'='*70}")

    results: list[ExperimentResult] = []
    completed_ids = load_existing_results(output_path) if skip_completed else set()

    for i, item in enumerate(items):
        # Check if already completed
        if i in completed_ids:
            print(f"  [{i+1}/{len(items)}] Skipping completed instance {i}")
            continue

        print(f"\n  [{i+1}/{len(items)}] Instance {i}")

        question = item.get("question", "")
        context = item.get("context", "")
        answer = item.get("answer", "")
        context_len = len(context)

        print(f"    Question: {question[:100]}{'...' if len(question) > 100 else ''}")
        print(f"    Context length: {context_len:,} chars")
        print(f"    Expected answer: {answer}")

        result = ExperimentResult(
            question=question,
            answer=answer,
            predicted="",
            method=method,
            dataset=dataset_name,
            instance_id=i,
            context_len=context_len,
            timestamp=datetime.now().isoformat(),
        )

        try:
            if method == "rlm":
                predicted, exec_time, num_iters, tokens_used = run_rlm(
                    question=question,
                    context=context,
                    max_tokens=MAX_TOKENS_RLM,
                    max_iterations=rlm_max_iterations,
                )
                result.num_iterations = num_iters
                result.tokens_used = tokens_used
            elif method == "baseline":
                predicted, exec_time, tokens_used = run_baseline(
                    question=question,
                    context=context,
                    max_tokens=MAX_TOKENS_BASELINE,
                )
                result.tokens_used = tokens_used
            else:
                raise ValueError(f"Unknown method: {method}")

            result.predicted = predicted
            result.execution_time = exec_time

            # Check if prediction matches answer (case-insensitive, stripped)
            predicted_clean = predicted.lower().strip()
            answer_clean = answer.lower().strip()

            # Partial match for longer answers
            if answer_clean in predicted_clean or predicted_clean in answer_clean:
                result.success = True
            elif len(answer_clean) > 3 and any(
                ans_word in predicted_clean
                for ans_word in answer_clean.split()
                if len(ans_word) > 4
            ):
                result.success = True
            else:
                result.success = False

            status = "CORRECT" if result.success else "INCORRECT"
            print(f"    Prediction: {predicted[:150]}{'...' if len(predicted) > 150 else ''}")
            print(f"    Result: {status} | Time: {exec_time:.1f}s")

        except Exception as e:
            result.error = f"{type(e).__name__}: {e}"
            result.predicted = f"[EXCEPTION] {e}"
            print(f"    ERROR: {e}")
            traceback.print_exc()

        results.append(result)

        # Save incrementally every 5 instances
        if len(results) >= 5:
            save_results(results, output_path, method, dataset_name, resume=True)
            results = []

    # Save remaining results
    if results:
        save_results(results, output_path, method, dataset_name, resume=True)

    # Summary
    total = len(items)
    completed = len(items) - len(results) if skip_completed else total
    successful = sum(1 for r in results if r.success)
    print(f"\n  Batch complete: {completed}/{total} completed, {successful}/{len(results)} correct")

    return results


# =============================================================================
# Main
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RLM experiments on synthetic long-context datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["sniah", "oolong", "oolong_pairs", "all"],
        default="all",
        help="Which dataset to run (default: all)",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["rlm", "baseline", "both"],
        default="both",
        help="Which method to run (default: both)",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=0,
        help="Max instances per dataset (0 = all, default: 0)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS_RLM,
        help=f"Max RLM iterations (default: {MAX_ITERATIONS_RLM})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS_RLM,
        help=f"Max tokens for RLM calls (default: {MAX_TOKENS_RLM})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=VLLM_PORT,
        help=f"vLLM server port (default: {VLLM_PORT})",
    )
    parser.add_argument(
        "--skip-server-start",
        action="store_true",
        help="Skip starting vLLM server (assume already running)",
    )
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Install dependencies before running",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(CHECKPOINT_DIR),
        help=f"Directory for result files (default: {CHECKPOINT_DIR})",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*70}")
    print("RLM Experiment Runner")
    print(f"{'='*70}")
    print(f"  Started: {datetime.now().isoformat()}")
    print(f"  Model: {MODEL_NAME}")
    print(f"  vLLM URL: {VLLM_BASE_URL}")
    print(f"  RLM repo: {RLM_REPO_PATH}")
    print(f"  Data dir: {DATA_DIR}")
    print(f"  Results dir: {CHECKPOINT_DIR}")

    # Install deps if requested
    if args.install_deps:
        if not install_dependencies():
            print("FATAL: Could not install dependencies")
            sys.exit(1)

    # Check dependencies
    print("\nChecking dependencies...")
    if not check_dependencies():
        print("\nFATAL: Missing dependencies. Install with: pip install vllm openai")
        print("Or run with --install-deps flag.")
        sys.exit(1)

    # Update config from args (globals used by run_baseline/run_rlm)
    global MAX_ITERATIONS_RLM, MAX_TOKENS_RLM, CHECKPOINT_DIR, VLLM_BASE_URL
    MAX_ITERATIONS_RLM = args.max_iterations
    MAX_TOKENS_RLM = args.max_tokens
    CHECKPOINT_DIR = Path(args.results_dir)
    VLLM_BASE_URL = f"http://localhost:{args.port}/v1"
    port = args.port
    base_url = VLLM_BASE_URL
    results_dir = CHECKPOINT_DIR

    # Start vLLM server if not running and not skipping
    server_process: subprocess.Popen | None = None
    if not args.skip_server_start:
        if is_port_in_use(port) and is_server_healthy(base_url):
            print(f"\nUsing existing vLLM server on port {port}")
        else:
            print(f"\nStarting vLLM server on port {port}...")
            server_process = start_vllm_server(port=port)
            if server_process is None and not is_port_in_use(port):
                print("FATAL: Could not start vLLM server")
                sys.exit(1)

            if not wait_for_server(base_url):
                print("FATAL: vLLM server did not become ready")
                if server_process:
                    server_process.terminate()
                sys.exit(1)
    else:
        print(f"\nSkipping server start (--skip-server-start). Assuming server at {base_url}")

        # Verify server is accessible
        if not is_port_in_use(port):
            print(f"ERROR: No server found on port {port}")
            sys.exit(1)
        if not is_server_healthy(base_url):
            print(f"WARNING: Server on port {port} is not responding to health checks")

    # Load datasets
    print("\nLoading datasets...")
    datasets = load_datasets()

    if not datasets:
        print("FATAL: No datasets found")
        sys.exit(1)

    # Determine which datasets to run
    if args.dataset == "all":
        run_datasets = list(datasets.keys())
    else:
        run_datasets = [args.dataset] if args.dataset in datasets else []

    if not run_datasets:
        print(f"FATAL: Dataset '{args.dataset}' not found")
        sys.exit(1)

    # Determine which methods to run
    methods = []
    if args.method in ("rlm", "both"):
        methods.append("rlm")
    if args.method in ("baseline", "both"):
        methods.append("baseline")

    # Run experiments
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, list[ExperimentResult]] = {}

    for dataset_name in run_datasets:
        items = datasets[dataset_name]

        # Limit instances if requested
        if args.max_instances > 0:
            items = items[: args.max_instances]

        for method in methods:
            output_path = results_dir / f"{dataset_name}_results_{method}.json"

            results = run_experiment_batch(
                dataset_name=dataset_name,
                items=items,
                method=method,
                output_path=output_path,
                skip_completed=True,
                rlm_max_iterations=max_iterations,
            )

            key = f"{dataset_name}_{method}"
            all_results[key] = results

    # Print summary
    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*70}")

    for key, results in all_results.items():
        if not results:
            continue
        total = len(results)
        correct = sum(1 for r in results if r.success)
        errors = sum(1 for r in results if r.error)
        avg_time = sum(r.execution_time for r in results) / total if total else 0
        print(f"\n  {key}:")
        print(f"    Instances: {total}")
        print(f"    Correct: {correct}/{total} ({100*correct/total:.1f}%)")
        print(f"    Errors: {errors}")
        print(f"    Avg time: {avg_time:.1f}s")

    print(f"\n  Results saved to: {results_dir}/")
    print(f"  Completed: {datetime.now().isoformat()}")

    # Cleanup
    if server_process is not None:
        print(f"\nStopping vLLM server (PID: {server_process.pid})...")
        try:
            server_process.terminate()
            server_process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server_process.kill()
        print("Server stopped.")


if __name__ == "__main__":
    main()
