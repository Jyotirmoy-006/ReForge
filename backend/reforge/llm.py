"""
ReForge – Minimal standard-library LLM HTTP client (Phase 3B).

Supports:
  - gemini (Google Generative Language API, key sent in x-goog-api-key header)
  - openai_compatible (OpenAI Chat Completions API, key sent in Authorization header)

Configuration via environment variables or git-ignored .env file (UTF-8 / UTF-8-SIG):
  LLM_PROVIDER, LLM_API_KEY, LLM_MODEL (required), LLM_BASE_URL

Security:
  - Never prints, logs, or saves the API key.
  - Never puts the API key in URLs.
  - Redacts the API key from all error messages and HTTP error response bodies.
  - Enforces a hard cap of MAX_HTTP_CALLS (15) per run, including retries.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MAX_HTTP_CALLS = 15
DEFAULT_TIMEOUT_SECONDS = 90.0
MAX_RETRY_AFTER_SECONDS = 5.0
MAX_ERROR_BODY_CHARS = 300


class LLMError(RuntimeError):
    """Base error for LLM client failures."""


class LLMCallCapError(LLMError):
    """Raised when the per-run HTTP call cap is reached."""


class LLMAuthOrModelError(LLMError):
    """Raised on authentication (401/403) or model-not-found (404/400) errors."""


class LLMTransientError(LLMError):
    """Raised on network/transport errors, timeouts, rate limits (429), or 5xx."""


class LLMResponseError(LLMError):
    """Raised when the LLM returns invalid JSON after retry."""


@dataclass
class LLMConfig:
    provider: str
    api_key: str
    model: str
    base_url: str = ""


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        values[k] = v
    return values


def _dotenv_paths() -> list[Path]:
    here = Path(__file__).resolve()
    return [here.parent.parent / ".env", here.parent.parent.parent / ".env"]


def load_llm_config() -> LLMConfig | None:
    """
    Load LLMConfig from environment variables, falling back to .env in
    backend/ or repo root (read as utf-8-sig).
    Returns None if LLM_API_KEY is missing/placeholder.
    Raises LLMError if LLM_API_KEY is configured but LLM_MODEL is missing.
    """
    env_vals: dict[str, str] = {}
    for candidate in _dotenv_paths():
        if candidate.exists():
            env_vals.update(_parse_dotenv(candidate))

    def _get(name: str, default: str = "") -> str:
        if name in os.environ:
            return os.environ[name]
        return env_vals.get(name, default)

    api_key = _get("LLM_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        return None

    provider = _get("LLM_PROVIDER", "gemini").lower()
    model = _get("LLM_MODEL").strip()
    if not model:
        raise LLMError("LLM_MODEL is required when LLM_API_KEY is configured")
    base_url = _get("LLM_BASE_URL", "")
    return LLMConfig(provider=provider, api_key=api_key, model=model, base_url=base_url)


def redact_secret(text: str, secret: str) -> str:
    """Replace any occurrence of *secret* in *text* with '***'."""
    if not secret:
        return text
    return text.replace(secret, "***")


def redact_configured_secrets(text: str) -> str:
    """
    Redact all non-empty LLM_API_KEY values from os.environ and .env files
    (without requiring LLM_MODEL). Never raises or leaks lookup exceptions.
    """
    keys: set[str] = set()
    lookup_failed = False

    try:
        env_key = os.environ.get("LLM_API_KEY", "").strip()
        if env_key:
            keys.add(env_key)
    except Exception:
        lookup_failed = True

    try:
        for candidate in _dotenv_paths():
            try:
                if candidate.exists():
                    vals = _parse_dotenv(candidate)
                    k = vals.get("LLM_API_KEY", "").strip()
                    if k:
                        keys.add(k)
            except Exception:
                lookup_failed = True
    except Exception:
        lookup_failed = True

    out = text
    for k in sorted(keys, key=len, reverse=True):
        out = redact_secret(out, k)

    if lookup_failed and not keys:
        return "[redacted: key lookup unavailable]"
    return out


def _extract_json_text(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
        return min(max(0.0, val), MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        return None


class LLMClient:
    """
    Stateful per-run LLM client with call cap (15), timeout, rate-limit backoff
    (respecting Retry-After with bounded wait), and one JSON-repair retry.
    """

    def __init__(
        self,
        config: LLMConfig,
        max_calls: int = MAX_HTTP_CALLS,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: Callable[[str, dict[str, str], dict[str, Any], float], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.max_calls = max_calls
        self.timeout = timeout
        self.calls_used = 0
        self._transport = transport or self._urllib_post
        self._sleep = sleep_fn

    def _urllib_post(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> str:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8")

    def _build_request(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.config.provider == "gemini":
            base = (self.config.base_url or "https://generativelanguage.googleapis.com").rstrip("/")
            url = f"{base}/v1beta/models/{self.config.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.config.api_key,
            }
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            }
            return url, headers, payload

        if self.config.provider == "openai_compatible":
            base = (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
            url = f"{base}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            }
            payload = {
                "model": self.config.model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            return url, headers, payload

        raise LLMAuthOrModelError(f"Unsupported LLM_PROVIDER: {self.config.provider}")

    def _extract_content(self, raw_response: str) -> str:
        data = json.loads(raw_response)
        if self.config.provider == "gemini":
            candidates = data.get("candidates") or []
            if not candidates:
                raise LLMResponseError("Gemini response contained no candidates")
            parts = candidates[0].get("content", {}).get("parts") or []
            return "".join(p.get("text", "") for p in parts)
        if self.config.provider == "openai_compatible":
            choices = data.get("choices") or []
            if not choices:
                raise LLMResponseError("OpenAI-compatible response contained no choices")
            return choices[0].get("message", {}).get("content", "")
        raise LLMAuthOrModelError(f"Unsupported LLM_PROVIDER: {self.config.provider}")

    def _call_once(self, system_prompt: str, user_prompt: str) -> str:
        url, headers, payload = self._build_request(system_prompt, user_prompt)
        backoffs = [1.0, 2.0]
        last_err: LLMError | None = None

        for attempt in range(len(backoffs) + 1):
            if self.calls_used >= self.max_calls:
                raise LLMCallCapError(f"HTTP call cap ({self.max_calls}) reached")
            self.calls_used += 1
            try:
                raw_resp = self._transport(url, headers, payload, self.timeout)
                return self._extract_content(raw_resp)
            except urllib.error.HTTPError as exc:
                body_snippet = ""
                try:
                    raw_body = exc.read()
                    if raw_body:
                        body_snippet = raw_body.decode("utf-8", errors="replace")[:MAX_ERROR_BODY_CHARS]
                except Exception:
                    body_snippet = ""
                safe_err = redact_secret(str(exc), self.config.api_key)
                safe_body = redact_secret(body_snippet, self.config.api_key)
                msg = f"HTTP {exc.code}: {safe_err}" + (f" | body: {safe_body}" if safe_body else "")

                if exc.code in (401, 403, 404):
                    raise LLMAuthOrModelError(msg) from None
                if exc.code == 400 and any(
                    tok in safe_body.lower() for tok in ("model", "api key", "api_key", "not found", "invalid")
                ):
                    raise LLMAuthOrModelError(msg) from None

                last_err = LLMTransientError(msg)
                if exc.code in (429, 503) and attempt < len(backoffs):
                    wait_s = _parse_retry_after(getattr(exc, "headers", None))
                    if wait_s is None:
                        wait_s = backoffs[attempt]
                    self._sleep(wait_s)
                    continue
                raise last_err from None
            except LLMError:
                raise
            except Exception as exc:
                safe_msg = redact_secret(str(exc), self.config.api_key)
                raise LLMTransientError(f"LLM request failed: {safe_msg}") from None

        raise last_err or LLMTransientError("LLM request failed")

    def call_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """
        Call the LLM and parse a JSON object. Retries once if the returned
        text is not valid JSON.
        """
        prompt = user_prompt
        for attempt in range(2):
            text = self._call_once(system_prompt, prompt)
            cleaned = _extract_json_text(text)
            try:
                parsed = json.loads(cleaned)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected a JSON object")
                return parsed
            except Exception as exc:
                if attempt == 0:
                    prompt = (
                        f"{user_prompt}\n\n"
                        f"Your previous output was invalid JSON ({exc}). "
                        f"Return ONLY a single valid JSON object."
                    )
                    continue
                raise LLMResponseError(f"Invalid JSON after retry: {exc}") from None
        raise LLMResponseError("Unreachable")

    def call_json_once(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """
        Make at most ONE LLM HTTP call (no retry) and parse a JSON object.
        """
        text = self._call_once(system_prompt, user_prompt)
        cleaned = _extract_json_text(text)
        try:
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                raise ValueError("Expected a JSON object")
            return parsed
        except Exception as exc:
            raise LLMResponseError(f"Invalid JSON from LLM: {exc}") from None
