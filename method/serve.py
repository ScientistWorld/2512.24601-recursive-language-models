#!/usr/bin/env python3
"""
Start vLLM server for Qwen3-1.7B and keep it running.

Usage:
    python serve.py                    # Start server (blocking)
    python serve.py --stop             # Stop existing server on port 8000
    python serve.py --check             # Check if server is running
    python serve.py --port 8001        # Start on custom port
"""

import argparse
from importlib import import_module
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parents[1] / "data" / "downloads" / "Qwen3-1.7B")
DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"
GPU_MEMORY_UTILIZATION = 0.85
TENSOR_PARALLEL_SIZE = 1
MAX_MODEL_LEN = 32768  # Qwen3-1.7B context window


def is_port_in_use(port: int, host: str = "localhost") -> bool:
    """Check if a port is already in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.connect((host, port))
            return True
        except (ConnectionRefusedError, OSError):
            return False


def wait_for_server(url: str, timeout: float = 300.0, poll_interval: float = 5.0) -> bool:
    """Poll the server health endpoint until ready or timeout."""
    import urllib.request
    import urllib.error

    health_url = url.rstrip("/") + "/health"
    deadline = time.time() + timeout

    print(f"Waiting for server at {url} (health: {health_url})...")
    while time.time() < deadline:
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    print(f"Server is ready at {url}")
                    return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            pass
        time.sleep(poll_interval)

    print(f"Timeout waiting for server at {url}")
    return False


def check_vllm_available() -> bool:
    """Check if vLLM is importable."""
    try:
        import vllm
        return True
    except ImportError:
        return False


def install_dependencies() -> bool:
    """Install vLLM and openai using pip."""
    print("vLLM not found. Attempting to install...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "vllm", "openai", "-q"],
            check=True,
        )
        return check_vllm_available()
    except subprocess.CalledProcessError as e:
        print(f"Failed to install dependencies: {e}")
        return False


def start_vllm_server(
    model_path: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    gpu_memory_utilization: float = GPU_MEMORY_UTILIZATION,
    tensor_parallel_size: int = TENSOR_PARALLEL_SIZE,
    max_model_len: int = MAX_MODEL_LEN,
    log_file=None,
) -> subprocess.Popen:
    """
    Start vLLM server as a background process.

    Returns:
        subprocess.Popen handle to the server process.
    """
    if not check_vllm_available():
        if not install_dependencies():
            raise RuntimeError(
                "vLLM is not available and could not be installed. "
                "Please install with: pip install vllm openai"
            )

    if is_port_in_use(port, "localhost"):
        print(f"Port {port} is already in use. Server may already be running.")
        raise RuntimeError(f"Port {port} is already in use")

    # Build vLLM command
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--host", host,
        "--port", str(port),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--max-model-len", str(max_model_len),
        "--model-names", "qwen3-1.7b",
        # Qwen3 specific: disable default reasoning (no chain-of-thought)
        "--served-model-name", "qwen3-1.7b",
    ]

    print(f"Starting vLLM server:")
    print(f"  Model: {model_path}")
    print(f"  Host: {host}:{port}")
    print(f"  GPU memory: {gpu_memory_utilization * 100:.0f}%")
    print(f"  Tensor parallel: {tensor_parallel_size}")
    print(f"  Max model len: {max_model_len}")
    print(f"  Command: {' '.join(cmd)}")

    # Redirect output to log file or devnull
    if log_file:
        log_out = open(log_file, "w")
    else:
        log_out = subprocess.PIPE

    process = subprocess.Popen(
        cmd,
        stdout=log_out,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid if hasattr(os, "setsid") else None,
    )

    print(f"vLLM server started with PID: {process.pid}")
    return process


def stop_server(port: int = DEFAULT_PORT) -> bool:
    """Stop any process using the given port."""
    import urllib.request

    base_url = f"http://localhost:{port}"
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/models", method="GET"
        )
        urllib.request.urlopen(req, timeout=5)
        print(f"Server is running on port {port}. To stop it, kill the process using the port.")
        return True
    except Exception:
        print(f"No server found running on port {port}.")
        return False


def main():
    parser = argparse.ArgumentParser(description="Manage vLLM server for Qwen3-1.7B")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT,
        help=f"Port to serve on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--host", type=str, default=DEFAULT_HOST,
        help=f"Host to bind to (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=GPU_MEMORY_UTILIZATION,
        help=f"GPU memory fraction (default: {GPU_MEMORY_UTILIZATION})",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=MAX_MODEL_LEN,
        help=f"Max model context length (default: {MAX_MODEL_LEN})",
    )
    parser.add_argument(
        "--log-file", type=str, default=None,
        help="Write server output to log file",
    )
    parser.add_argument(
        "--stop", action="store_true",
        help="Check and report server status on port (does not kill)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Check if server is already running on the port",
    )
    parser.add_argument(
        "--install", action="store_true",
        help="Install vLLM and openai packages",
    )

    args = parser.parse_args()

    if args.install:
        success = install_dependencies()
        if success:
            print("vLLM and openai installed successfully.")
            print(f"vLLM version: {import_module('vllm').__version__}")
        else:
            print("Failed to install vLLM. Please install manually: pip install vllm openai")
            sys.exit(1)
        return

    if args.check:
        if is_port_in_use(args.port):
            print(f"Server is running on port {args.port}.")
            sys.exit(0)
        else:
            print(f"No server found on port {args.port}.")
            sys.exit(1)

    if args.stop:
        stop_server(args.port)
        return

    # Check if already running
    if is_port_in_use(args.port):
        base_url = f"http://localhost:{args.port}/v1"
        print(f"Server already running on port {args.port} at {base_url}")
        if wait_for_server(base_url):
            print("Server is healthy and ready.")
        return

    # Validate model path
    if not Path(args.model).exists():
        print(f"ERROR: Model not found at {args.model}")
        sys.exit(1)

    # Install if needed
    if not check_vllm_available():
        if not install_dependencies():
            print("ERROR: vLLM is not available. Please install: pip install vllm openai")
            sys.exit(1)

    # Start server
    print(f"\n{'='*60}")
    print(f"Starting vLLM server for Qwen3-1.7B")
    print(f"{'='*60}\n")

    process = start_vllm_server(
        model_path=args.model,
        host=args.host,
        port=args.port,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_model_len=args.max_model_len,
        log_file=args.log_file,
    )

    base_url = f"http://{args.host}:{args.port}/v1"

    # Wait for server to be ready
    if wait_for_server(base_url, timeout=600, poll_interval=10):
        print(f"\nServer ready at: {base_url}")
        print(f"Model: qwen3-1.7b")
        print(f"PID: {process.pid}")
        print(f"\nTo stop: kill {process.pid}")
        print("Press Ctrl+C to stop the server.\n")

        # Keep server running, handle signals
        def signal_handler(sig, frame):
            print(f"\nShutting down vLLM server (PID: {process.pid})...")
            if hasattr(os, "killpg"):
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            else:
                process.terminate()
            process.wait(timeout=30)
            print("Server stopped.")
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Block until process exits
        try:
            process.wait()
        except KeyboardInterrupt:
            signal_handler(None, None)
    else:
        print("ERROR: Server failed to start within timeout.")
        process.terminate()
        sys.exit(1)


if __name__ == "__main__":
    main()
