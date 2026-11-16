"""Streaming client for an OpenAI-compatible chat endpoint, with spend caps. OFF by default.

Retrieval, citations and number verification need no model and no key. This module is only
used to phrase the final answer. Every setting is read from the environment at call time.


  SFA_LLM_ENABLED=1            turn generation on
  SFA_LLM_BASE_URL             default http://localhost:11434/v1 (a local Ollama server: free)
  SFA_LLM_MODEL                default llama3.1
  SFA_LLM_API_KEY              only for hosted endpoints; never written to disk or logs
  SFA_LLM_MAX_CALLS            calls allowed per process (default 50)
  SFA_LLM_MONTHLY_USD          spend allowed per calendar month (default 2.00)
  SFA_LLM_USD_PER_MTOK_IN/OUT  provider prices; a hosted endpoint is refused without them
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Iterator


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, max_calls: int | None = None, monthly_usd: float | None = None,
                 usd_in: float | None = None, usd_out: float | None = None, ledger: Path | None = None):
        env = os.environ
        self.max_calls = int(env.get("SFA_LLM_MAX_CALLS", 50)) if max_calls is None else max_calls
        self.monthly_usd = float(env.get("SFA_LLM_MONTHLY_USD", 2.0)) if monthly_usd is None else monthly_usd
        self.usd_in = float(env.get("SFA_LLM_USD_PER_MTOK_IN") or 0) if usd_in is None else usd_in
        self.usd_out = float(env.get("SFA_LLM_USD_PER_MTOK_OUT") or 0) if usd_out is None else usd_out
        self.ledger = ledger or Path(env.get("SFA_LEDGER", Path.home() / ".sfa" / "spend.json"))
        self.calls = 0

    def _month(self) -> str:
        return time.strftime("%Y-%m")

    def spent(self) -> float:
        try:
            return float(json.loads(self.ledger.read_text()).get(self._month(), 0.0))
        except (OSError, ValueError):
            return 0.0

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.usd_in + tokens_out * self.usd_out) / 1_000_000

    def check(self, tokens_in: int, max_tokens_out: int) -> None:
        """Called before a request is sent. Uses the worst case for the reply length."""
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"call cap reached ({self.max_calls} per run)")
        if self.spent() + self.cost(tokens_in, max_tokens_out) > self.monthly_usd:
            raise BudgetExceeded(f"monthly cap of ${self.monthly_usd:.2f} would be exceeded")

    def record(self, tokens_in: int, tokens_out: int) -> None:
        self.calls += 1
        try:
            data = json.loads(self.ledger.read_text())
        except (OSError, ValueError):
            data = {}
        data[self._month()] = round(float(data.get(self._month(), 0.0)) + self.cost(tokens_in, tokens_out), 6)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps(data))


def enabled() -> bool:
    return os.environ.get("SFA_LLM_ENABLED") == "1"


def is_local(url: str) -> bool:
    host = url.split("//", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]
    return host in ("localhost", "127.0.0.1", "[::1]")


def _sse(url: str, payload: dict, key: str | None) -> Iterator[str]:
    """Yield text deltas from a streaming chat completion."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                try:
                    delta = json.loads(line[5:])["choices"][0]["delta"].get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta
    except Exception as exc:  # the key must never travel inside an error message
        msg = str(exc).replace(key, "***") if key else str(exc)
        raise RuntimeError(f"LLM request failed: {msg}") from None


def stream_chat(system: str, user: str, budget: Budget | None = None, max_tokens: int = 500, transport=_sse) -> Iterator[str]:
    base = os.environ.get("SFA_LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    key = os.environ.get("SFA_LLM_API_KEY") or None
    budget = budget or Budget()
    if not is_local(base) and (budget.usd_in <= 0 or budget.usd_out <= 0):
        raise BudgetExceeded("hosted endpoint without prices set: refusing to call, spend could not be capped")
    tokens_in = (len(system) + len(user)) // 3
    budget.check(tokens_in, max_tokens)
    produced = 0
    try:
        for piece in transport(f"{base}/chat/completions", dict(
                model=os.environ.get("SFA_LLM_MODEL", "llama3.1"), temperature=0, max_tokens=max_tokens, stream=True,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]), key):
            produced += len(piece)
            yield piece
    finally:
        budget.record(tokens_in, max(1, produced // 3))
