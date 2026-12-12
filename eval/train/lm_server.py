"""The evaluator-owned language model service.

Every method reaches the model only through this HTTP service. The evaluator
owns it, so the evaluator alone decides:
  * which model answers (Qwen3-1.7B from data/downloads/Qwen3-1.7B),
  * the context window (prompt + new tokens <= 8192 tokens per request),
  * how usage is counted: every request's prompt and generated tokens are
    tallied in a ledger the method cannot reach,
  * the usage budget per experiment run (requests beyond it get HTTP 429).

Endpoints (JSON over POST, 127.0.0.1 only):
  /v1/generate  {"messages": [...]} or {"prompt": "..."},
                "max_new_tokens" (default 256), "temperature" (default 0 = greedy),
                "top_p", "top_k", "seed", "top_logprobs" (0-20), "enable_thinking" (false)
             -> {"text", "prompt_tokens", "completion_tokens", "finish_reason", "logprobs"?}
  /v1/count     {"messages": [...]} or {"prompt": "..."} -> {"prompt_tokens"}   (free)
  /v1/info      (GET) -> {"model", "max_context_tokens", "budget_units", "used_units"}

Usage unit: prompt_tokens + 4 * completion_tokens (generated tokens cost more).
The model is loaded lazily on the first request that needs it.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_CONTEXT_TOKENS = 8192
MAX_NEW_TOKENS_CAP = 4096
OUTPUT_TOKEN_WEIGHT = 4
MODEL_NAME = "Qwen3-1.7B"


class Backend:
    """Greedy / seeded-sampling generation with a fixed local model."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.tokenizer = None
        self.model = None
        self.device = None
        self._load_lock = threading.Lock()

    def _load_tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        return self.tokenizer

    def _load_model(self):
        with self._load_lock:
            if self.model is not None:
                return
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            import torch
            from transformers import AutoModelForCausalLM

            self._load_tokenizer()
            device = os.environ.get("LM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True, warn_only=True)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_path), local_files_only=True, dtype=dtype)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_path), local_files_only=True, torch_dtype=dtype)
            model.to(device)
            model.eval()
            self.model = model
            self.device = device
            print(f"[lm_server] loaded {self.model_path.name} on {device} ({dtype})", flush=True)

    def render(self, req: dict[str, Any]) -> str:
        tok = self._load_tokenizer()
        if "messages" in req:
            messages = req["messages"]
            if not isinstance(messages, list) or not all(
                isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
                for m in messages
            ):
                raise ValueError("messages must be a list of {role, content} string dicts")
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=bool(req.get("enable_thinking", False)))
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("request needs 'messages' or a string 'prompt'")
        return prompt

    def count(self, text: str) -> int:
        return len(self._load_tokenizer()(text, add_special_tokens=False)["input_ids"])

    def generate(self, text: str, req: dict[str, Any]) -> dict[str, Any]:
        self._load_model()
        import torch
        from transformers import GenerationConfig

        tok = self.tokenizer
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        n_prompt = int(ids.shape[1])
        if n_prompt >= MAX_CONTEXT_TOKENS:
            raise WindowError(f"prompt has {n_prompt} tokens; the window is {MAX_CONTEXT_TOKENS}")
        max_new = int(req.get("max_new_tokens", 256))
        if max_new < 1:
            raise ValueError("max_new_tokens must be >= 1")
        max_new = min(max_new, MAX_NEW_TOKENS_CAP, MAX_CONTEXT_TOKENS - n_prompt)
        temperature = float(req.get("temperature", 0.0))
        top_logprobs = int(req.get("top_logprobs", 0) or 0)
        if not 0 <= top_logprobs <= 20:
            raise ValueError("top_logprobs must be in [0, 20]")
        eos = self.model.generation_config.eos_token_id
        pad = tok.pad_token_id if tok.pad_token_id is not None else (eos[0] if isinstance(eos, list) else eos)
        if temperature > 0:
            torch.manual_seed(int(req.get("seed", 0)))
            gc = GenerationConfig(max_new_tokens=max_new, do_sample=True, temperature=temperature,
                                  top_p=float(req.get("top_p", 1.0)), top_k=int(req.get("top_k", 0) or 0),
                                  eos_token_id=eos, pad_token_id=pad)
        else:
            gc = GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=eos, pad_token_id=pad)
        ids = ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=gc,
                return_dict_in_generate=True, output_logits=top_logprobs > 0)
        gen = out.sequences[0][n_prompt:]
        n_gen = int(gen.shape[0])
        eos_set = set(eos if isinstance(eos, list) else [eos])
        finish = "stop" if n_gen and int(gen[-1]) in eos_set else "length"
        result = {
            "text": tok.decode(gen, skip_special_tokens=True),
            "prompt_tokens": n_prompt,
            "completion_tokens": n_gen,
            "finish_reason": finish,
        }
        if top_logprobs > 0:
            steps = []
            for logits in out.logits:
                lp = torch.log_softmax(logits[0].float(), dim=-1)
                vals, idx = torch.topk(lp, top_logprobs)
                steps.append([[tok.decode([int(i)]), float(v)] for v, i in zip(vals.tolist(), idx.tolist())])
            result["logprobs"] = steps
        return result


class WindowError(ValueError):
    pass


class Ledger:
    """Usage counted by the evaluator. Reset per (method, experiment) run."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset(0)

    def reset(self, budget_units: int):
        with self.lock:
            self.budget_units = int(budget_units)
            self.calls = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.refused = 0
            self.errors = 0
            self.exhausted = False
            self.last_activity = time.time()

    @property
    def units(self) -> int:
        return self.prompt_tokens + OUTPUT_TOKEN_WEIGHT * self.completion_tokens

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "units": self.units,
                "budget_units": self.budget_units, "refused": self.refused,
                "errors": self.errors, "exhausted": self.exhausted,
            }


class LMService:
    def __init__(self, model_path: Path):
        self.backend = Backend(model_path)
        self.ledger = Ledger()
        # Every tokenizer / model call runs on one persistent worker thread (serialised, and the
        # model never sees a fresh thread per HTTP request).
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lm-worker")
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                return

            def _send(self, code: int, payload: dict):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.rstrip("/") == "/v1/info":
                    snap = service.ledger.snapshot()
                    self._send(200, {"model": MODEL_NAME, "max_context_tokens": MAX_CONTEXT_TOKENS,
                                     "max_new_tokens_cap": MAX_NEW_TOKENS_CAP,
                                     "output_token_weight": OUTPUT_TOKEN_WEIGHT,
                                     "budget_units": snap["budget_units"], "used_units": snap["units"]})
                else:
                    self._send(404, {"error": "unknown endpoint"})

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("request body must be a JSON object")
                except Exception as exc:  # noqa: BLE001
                    self._send(400, {"error": f"bad request: {exc}"})
                    return
                path = self.path.rstrip("/")
                led = service.ledger
                try:
                    if path == "/v1/count":
                        n = service.worker.submit(
                            lambda: service.backend.count(service.backend.render(req))).result()
                        self._send(200, {"prompt_tokens": n})
                        return
                    if path != "/v1/generate":
                        self._send(404, {"error": "unknown endpoint"})
                        return
                    with led.lock:
                        led.last_activity = time.time()
                        if led.units >= led.budget_units:
                            led.exhausted = True
                            led.refused += 1
                            refuse = True
                        else:
                            refuse = False
                    if refuse:
                        self._send(429, {"error": "usage budget for this run is exhausted"})
                        return
                    result = service.worker.submit(
                        lambda: service.backend.generate(service.backend.render(req), req)).result()
                    with led.lock:
                        led.calls += 1
                        led.prompt_tokens += result["prompt_tokens"]
                        led.completion_tokens += result["completion_tokens"]
                        led.last_activity = time.time()
                    self._send(200, result)
                except WindowError as exc:
                    with led.lock:
                        led.errors += 1
                    self._send(400, {"error": f"context window exceeded: {exc}"})
                except (ValueError, TypeError, KeyError) as exc:
                    with led.lock:
                        led.errors += 1
                    self._send(400, {"error": f"bad request: {exc}"})
                except Exception as exc:  # noqa: BLE001  (model failure)
                    with led.lock:
                        led.errors += 1
                    self._send(500, {"error": f"server error: {type(exc).__name__}: {exc}"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.worker.shutdown(wait=False)
