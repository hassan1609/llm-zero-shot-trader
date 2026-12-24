"""Thin, provider-agnostic wrapper around chat models.

Supported providers (set in config.yaml -> models[].provider):
  - "openai"     : OpenAI Chat Completions (needs OPENAI_API_KEY)
  - "anthropic"  : Anthropic Messages API (needs ANTHROPIC_API_KEY)
  - "gemini"     : Google Gemini API via its OpenAI-compatible endpoint (needs GEMINI_API_KEY; has a free tier)
  - "openrouter" : OpenRouter, OpenAI-compatible; model ids ending in ":free" cost nothing (needs OPENROUTER_API_KEY)
  - "mock"       : deterministic fake model for smoke tests, no network, no cost

Every call returns an LLMResult with the text, token counts and latency so the
analysis can report cost the way the GT RAIL Astra study reported tokens/time.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# OpenAI-compatible services: base URL and the env var holding the key
COMPAT = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
# free tiers are rate limited: minimum seconds between calls (override with LLM_MIN_INTERVAL_S)
_last_call = [0.0]


def _pace(provider: str) -> None:
    if provider not in COMPAT:
        return
    gap = float(os.environ.get("LLM_MIN_INTERVAL_S", "4"))
    wait = _last_call[0] + gap - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()


def _with_retry(fn, tries: int = 6):
    """Retry on rate limits / transient errors with exponential backoff (5s, 10s, 20s, ...)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - provider SDKs raise different classes
            msg = str(e).lower()
            transient = any(k in msg for k in ("429", "rate", "quota", "overloaded", "503", "timeout", "resource_exhausted"))
            if not transient or i == tries - 1:
                raise
            time.sleep(5 * 2 ** i)


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def complete(
    *,
    provider: str,
    model: str,
    system: str,
    user: str | list[dict[str, Any]],
    max_tokens: int = 4096,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
) -> LLMResult:
    """Send one system + user turn and return the reply.

    `user` may be a plain string or a list of content parts (for images):
      [{"type": "text", "text": "..."}, {"type": "image_png", "path": "chart.png"}]
    """
    _load_dotenv()
    t0 = time.time()

    if provider == "mock":
        text = _mock_reply(system, user)
        return LLMResult(text=text, model=model, provider=provider, latency_s=time.time() - t0)

    if provider == "openai" or provider in COMPAT:
        from openai import OpenAI

        if provider in COMPAT:
            base_url, key_env = COMPAT[provider]
            client = OpenAI(base_url=base_url, api_key=os.environ[key_env])
            _pace(provider)
        else:
            client = OpenAI()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": _openai_parts(user)},
            ],
            "max_completion_tokens": max_tokens,
        }
        if reasoning_effort and provider != "openrouter":
            kwargs["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            kwargs["temperature"] = temperature
        if provider in COMPAT:  # not every compatible service accepts max_completion_tokens
            kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
        resp = _with_retry(lambda: client.chat.completions.create(**kwargs))
        usage = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            model=resp.model,
            provider=provider,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.time() - t0,
            raw={"id": resp.id},
        )

    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()
        kwargs = {
            "model": model,
            "system": system,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": _anthropic_parts(user)}],
        }
        if reasoning_effort:
            # Mapped to an extended-thinking budget; adjust if the API changes.
            budget = {"low": 2048, "medium": 8192, "high": 24000}.get(reasoning_effort, 8192)
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
            kwargs["max_tokens"] = max(max_tokens, budget + 4096)
        elif temperature is not None:
            kwargs["temperature"] = temperature
        resp = _with_retry(lambda: client.messages.create(**kwargs))
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return LLMResult(
            text=text,
            model=resp.model,
            provider=provider,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=time.time() - t0,
            raw={"id": resp.id},
        )

    raise ValueError(f"unknown provider: {provider}")


def extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    s = text.strip()
    if "```" in s:
        for chunk in s.split("```"):
            chunk = chunk.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                s = chunk
                break
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------- helpers


def _openai_parts(user: str | list[dict[str, Any]]) -> Any:
    if isinstance(user, str):
        return user
    import base64

    parts = []
    for p in user:
        if p["type"] == "text":
            parts.append({"type": "text", "text": p["text"]})
        elif p["type"] == "image_png":
            b64 = base64.b64encode(open(p["path"], "rb").read()).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return parts


def _anthropic_parts(user: str | list[dict[str, Any]]) -> Any:
    if isinstance(user, str):
        return user
    import base64

    parts = []
    for p in user:
        if p["type"] == "text":
            parts.append({"type": "text", "text": p["text"]})
        elif p["type"] == "image_png":
            b64 = base64.b64encode(open(p["path"], "rb").read()).decode()
            parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
    return parts


def _mock_reply(system: str, user: Any) -> str:
    """A fixed, schema-valid answer so pipelines can be tested offline."""
    s = system.lower()
    if "embedded rtos" in s:
        return json.dumps(
            {
                "findings": [
                    {
                        "file": "unknown.c",
                        "line_start": 1,
                        "line_end": 2,
                        "cwe": "CWE-120",
                        "trigger": "mock",
                        "confidence": 0.5,
                        "patch": "",
                    }
                ],
                "is_vulnerable": True,
            }
        )
    if "opening range breakout" in s:
        # deterministic pseudo-decision from the prompt text so arms differ in smoke tests
        h = sum(map(ord, str(user))) % 3
        action = "skip" if h == 0 else "take"
        return json.dumps({"action": action, "size": [None, 0.5, 1.0][h], "stop": None, "target": None,
                           "reason": "mock", "confidence": [0.3, 0.55, 0.7][h]})
    return json.dumps({"answer": "mock"})
