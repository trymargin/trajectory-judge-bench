"""The two OpenRouter calls the runner makes: a chat completion and a Decisions request.

Standard library only. The key comes from ``OPENROUTER_API_KEY``.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"


def api_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY")


@dataclass
class ChatResult:
    text: str
    model: str
    cost_usd: float | None
    input_tokens: int
    cache_read_tokens: int
    latency_ms: int


def _post(url: str, payload: dict, timeout_s: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST", headers={
        "Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat(messages: list[dict], *, model: str, max_tokens: int, timeout_s: float = 600,
         allow_fallbacks: bool = True, reasoning_effort: str | None = None, retries: int = 4) -> ChatResult:
    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens,
               "provider": {"allow_fallbacks": allow_fallbacks}, "usage": {"include": True}}
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    for attempt in range(1, retries + 1):
        t0 = time.perf_counter()
        try:
            data = _post(CHAT_URL, payload, timeout_s)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 502, 503) or attempt == retries:
                raise
            time.sleep(15 * attempt)
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    return ChatResult(
        text=((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "",
        model=data.get("model") or model, cost_usd=usage.get("cost"),
        input_tokens=(usage.get("prompt_tokens") or 0) - cached, cache_read_tokens=cached,
        latency_ms=int((time.perf_counter() - t0) * 1000))


def decide(questions: dict, state, *, model: str, timeout_s: float = 600) -> dict:
    return _post(DECISIONS_URL, {"model": model, "questions": questions, "state": state}, timeout_s)
