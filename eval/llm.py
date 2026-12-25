"""Thin, provider-agnostic wrapper around chat models.

Supported providers (set in config.yaml -> models[].provider):
  - "openai"     : OpenAI Chat Completions (needs OPENAI_API_KEY)
  - "anthropic"  : Anthropic Messages API (needs ANTHROPIC_API_KEY)
  - "gemini"     : Google Gemini API via its OpenAI-compatible endpoint (needs GEMINI_API_KEY; has a free tier)
  - "openrouter" : OpenRouter, OpenAI-compatible; model ids ending in ":free" cost nothing (needs OPENROUTER_API_KEY)
  - "claude_cli" : Claude Code headless (`claude -p`), uses your Claude Pro/Max login, no API key
  - "codex_cli"  : Codex CLI (`codex exec`), uses your ChatGPT plan login
  - "gemini_cli" : Gemini CLI headless, uses your Google AI Pro login
  - "antigravity_cli" : Antigravity CLI (`agy -p`), Gemini models via your Google login
                   (CLI runs go through each vendor's agent harness: report them as
                    "model as shipped in its CLI", and log the model each run used)
  - "mock"       : deterministic fake model for smoke tests, no network, no cost

Every call returns an LLMResult with the text, token counts and latency so the
analysis can report cost the way the GT RAIL Astra study reported tokens/time.
"""
from __future__ import annotations

import json
import re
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


def _with_retry(fn, tries: int = 6, max_limit_waits: int = 4):
    """Retry on rate limits / transient errors with exponential backoff (5s, 10s, 20s, ...).

    A subscription usage limit ("You've hit your usage limit ... try again at 6:19 PM") is not an error
    in the study: wait until the stated reset time (plus a margin, at most 8 hours) and carry on.
    """
    i = waits = 0
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - provider SDKs raise different classes
            msg = str(e).lower()
            wait = _usage_limit_wait(msg)
            if wait is not None and waits < max_limit_waits:
                waits += 1
                print(f"[llm] usage limit reached; sleeping {wait / 60:.0f} min until it resets", flush=True)
                time.sleep(wait)
                continue
            transient = any(k in msg for k in ("429", "rate", "quota", "overloaded", "503", "timeout", "resource_exhausted"))
            if not transient or i >= tries - 1:
                raise
            time.sleep(5 * 2 ** i)
            i += 1


def _usage_limit_wait(msg: str) -> float | None:
    """Seconds to wait for a plan usage limit to reset, or None if msg is not a usage-limit error."""
    import datetime as _dt
    import re as _re

    if not any(k in msg for k in ("usage limit", "limit reached", "quota reached", "quota exceeded")):
        return None
    m = _re.search(r"resets? in (?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?", msg)  # antigravity: "Resets in 3h52m32s"
    if m and (m.group(1) or m.group(2)):
        n = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60
        return min(n + 180, 8 * 3600)
    m = _re.search(r"try again at (\d{1,2}):(\d{2})\s*(am|pm)?", msg)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if m.group(3) == "pm" and h != 12:
            h += 12
        if m.group(3) == "am" and h == 12:
            h = 0
        now = _dt.datetime.now()
        at = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if at <= now:
            at += _dt.timedelta(days=1)
        return min((at - now).total_seconds() + 120, 8 * 3600)
    m = _re.search(r"in (\d+)\s*(minute|min|hour|hr)", msg)
    if m:
        n = int(m.group(1)) * (3600 if m.group(2).startswith("h") else 60)
        return min(n + 120, 8 * 3600)
    return 30 * 60  # reset time not stated: try again in half an hour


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

    if provider in ("claude_cli", "codex_cli", "gemini_cli", "antigravity_cli"):
        return _cli_complete(provider, model, system, user, t0, reasoning_effort)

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


def _cli_complete(provider: str, model: str, system: str, user: Any, t0: float, reasoning_effort: str | None = None) -> LLMResult:
    """Run one prompt through a subscription-backed CLI agent in a fresh, empty folder.

    The system prompt is sent as the first part of the message for all three CLIs, so
    the setup is the same across vendors. Images are not supported on this path.
    model="default" lets the CLI pick its default model; the model actually used is logged.
    """
    import shutil
    import subprocess
    import tempfile

    if not isinstance(user, str):
        raise ValueError("CLI providers take text prompts only (no images)")
    prompt = f"{system}\n\n---\n\n{user}\n\nReply with your final answer only. Do not run tools or edit files."
    exe = {"claude_cli": "claude", "codex_cli": "codex", "gemini_cli": "gemini", "antigravity_cli": "agy"}[provider]
    # where the tools live when they are not on PATH (macOS installs seen in practice)
    fallbacks = {
        "claude": [os.path.expanduser("~/.local/bin/claude")],
        "codex": ["/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex", "/Applications/Codex.app/Contents/Resources/codex"],
        "agy": [os.path.expanduser("~/.gemini/bin/agy")],
    }
    path = os.environ.get(f"{exe.upper()}_BIN") or shutil.which(exe) or next(
        (f for f in fallbacks.get(exe, []) if os.path.exists(f)), None)
    if not path:
        raise RuntimeError(f"`{exe}` not found on PATH; install and sign in to it first")
    timeout = int(os.environ.get("LLM_CLI_TIMEOUT_S", "600"))
    with tempfile.TemporaryDirectory() as wd:
        used_model, tin, tout = model, 0, 0
        if provider == "claude_cli":
            cmd = [path, "-p", "--output-format", "json", "--max-turns", "1"]
            if model and model != "default":
                cmd += ["--model", model]
            out = _with_retry(lambda: _run(cmd, prompt, wd, timeout))
            d = json.loads(out)
            if d.get("is_error"):
                raise RuntimeError(f"claude error: {str(d.get('result'))[:300]}")
            text = d.get("result", "")
            u = d.get("usage") or {}
            tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
            used_model = ",".join((d.get("modelUsage") or {}).keys()) or model
        elif provider == "codex_cli":
            last = os.path.join(wd, "last.txt")
            cmd = [path, "exec", "--skip-git-repo-check", "--ephemeral", "--sandbox", "read-only", "-o", last]
            if model and model != "default":
                cmd += ["--model", model]
            if reasoning_effort:
                cmd += ["-c", f'model_reasoning_effort="{reasoning_effort}"']
            cmd.append("-")  # prompt from stdin
            err = _with_retry(lambda: _run(cmd, prompt, wd, timeout, want_stderr=True))
            text = open(last, encoding="utf-8").read() if os.path.exists(last) else ""
            # codex prints a header (model, reasoning effort) and a "tokens used" total on stderr
            mm = re.search(r"^model:\s*(\S+)", err, re.M)
            used_model = mm.group(1) if mm else model
            me = re.search(r"^reasoning effort:\s*(\S+)", err, re.M)
            if me:
                used_model += f" (reasoning {me.group(1)})"
            mt = re.search(r"tokens used\s*\n?\s*([\d,]+)", err)
            if mt:
                tin = int(mt.group(1).replace(",", ""))  # total (input+output); codex reports only the sum
        elif provider == "antigravity_cli":
            cmd = [path, "-p", prompt, "--output-format", "json", "--sandbox", "--disable-slash-commands",
                   "--print-timeout", f"{timeout}s"]
            if model and model != "default":
                cmd += ["--model", model]
            out = _with_retry(lambda: _run(cmd, "", wd, timeout + 30))
            d = json.loads(out[out.find("{"):])
            if d.get("status") != "SUCCESS":
                raise RuntimeError(f"agy error: {str(d)[:300]}")
            text = d.get("response", "")
            u = d.get("usage") or {}
            tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
            used_model = d.get("model") or model
        else:
            cmd = [path, "--output-format", "json"]
            if model and model != "default":
                cmd += ["-m", model]
            out = _with_retry(lambda: _run(cmd, prompt, wd, timeout))
            d = json.loads(out[out.find("{"):])
            if d.get("error"):
                raise RuntimeError(f"gemini error: {d['error']}")
            text = d.get("response", "")
            models = (d.get("stats") or {}).get("models") or {}
            used_model = ",".join(models.keys()) or model
            for mm in models.values():
                tin += (mm.get("tokens") or {}).get("prompt", 0)
                tout += (mm.get("tokens") or {}).get("candidates", 0)
    return LLMResult(text=text, model=used_model, provider=provider, input_tokens=tin,
                     output_tokens=tout, latency_s=time.time() - t0)


def _run(cmd: list[str], stdin_text: str, cwd: str, timeout: int, want_stderr: bool = False) -> str:
    import subprocess

    r = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, cwd=cwd,
                       timeout=timeout, encoding="utf-8")
    if r.returncode != 0:
        # include stderr so _with_retry can spot rate-limit messages
        raise RuntimeError(f"{cmd[0]} exit {r.returncode}: {(r.stderr or r.stdout)[-500:]}")
    return r.stderr if want_stderr else r.stdout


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
