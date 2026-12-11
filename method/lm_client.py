"""Client for the evaluator's LM service (URL in the LM_SERVER_URL env var).

The gym serves one fixed model (Qwen3-1.7B) behind an HTTP endpoint; every
method reaches the model only through it. The service enforces an 8192-token
window per request (prompt + new tokens) and counts usage.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class LMError(RuntimeError):
    pass


class WindowExceeded(LMError):
    pass


class BudgetExhausted(LMError):
    pass


class LMClient:
    def __init__(self, url: str | None = None):
        self.url = (url or os.environ.get("LM_SERVER_URL", "")).rstrip("/")
        if not self.url:
            raise LMError("LM_SERVER_URL is not set; methods are run by scripts/evaluate_*.sh")
        self.max_context = int(os.environ.get("LM_MAX_CONTEXT_TOKENS", "8192"))
        # The service is on 127.0.0.1: never route it through an http(s)_proxy from the environment.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self._opener.open(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code == 429:
                raise BudgetExhausted(body) from None
            if exc.code == 400 and "context window" in body:
                raise WindowExceeded(body) from None
            raise LMError(f"HTTP {exc.code}: {body}") from None

    def count(self, messages: list[dict[str, str]] | None = None, prompt: str | None = None) -> int:
        payload = {"messages": messages} if messages is not None else {"prompt": prompt}
        return int(self._post("/v1/count", payload)["prompt_tokens"])

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 256,
                 temperature: float = 0.0, **extra: Any) -> dict[str, Any]:
        payload = {"messages": messages, "max_new_tokens": int(max_new_tokens),
                   "temperature": float(temperature), **extra}
        out = self._post("/v1/generate", payload)
        self.calls += 1
        self.prompt_tokens += out["prompt_tokens"]
        self.completion_tokens += out["completion_tokens"]
        return out

    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 256,
             temperature: float = 0.0) -> str:
        return self.generate(messages, max_new_tokens=max_new_tokens, temperature=temperature)["text"]
