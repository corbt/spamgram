"""Stateless BYOK Pangram v4 proxy.

Uses only the caller-supplied API key from the request header, never persists or
logs API keys, and never stores user-submitted posts for training.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import quote

PANGRAM_TASK_URL = "https://text.external-api.pangram.com/task"


class PangramProxyError(Exception):
    """User-safe error returned to the extension."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def _request(api_key: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    req = urllib.request.Request(
        PANGRAM_TASK_URL + path,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=12) as response:
        return json.load(response)


def summarize_pangram_result(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("stage") != "STAGE_SUCCESS" or not result.get("prediction_short"):
        raise PangramProxyError("Pangram returned no verdict.", status_code=502)
    tones = {"Human Written": "human_strong", "AI-Generated": "ai_strong", "AI-Assisted": "ai_mild"}
    text = result.get("text") or ""
    # Pangram indexes Unicode code points; browser DOM ranges use UTF-16 code units.
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    highlights: list[dict[str, Any]] = []
    for window in result.get("windows") or []:
        start, end = window.get("start_index"), window.get("end_index")
        tone = tones.get(window.get("label"))
        if (
            tone
            and isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(text)
        ):
            highlights.append({"start": offsets[start], "end": offsets[end], "tone": tone})
    return {
        "cached": False,
        "prediction_short": result["prediction_short"],
        "fraction_ai": result.get("fraction_ai"),
        "fraction_ai_assisted": result.get("fraction_ai_assisted"),
        "cleaned_text": text,
        "highlights": highlights,
    }


def check_with_user_key(text: str, api_key: str, *, poll_timeout_s: float = 18.0) -> dict[str, Any]:
    """Submit cleaned text to Pangram using the caller's own API key (stateless)."""
    key = str(api_key or "").strip()
    if not key or len(key) < 8 or any(ch.isspace() for ch in key):
        raise PangramProxyError(
            "Add your Pangram API key in the SpamGram extension settings to run a Pangram check.",
            status_code=401,
        )
    if not text or not text.strip():
        raise PangramProxyError("Post text is empty.", status_code=400)

    try:
        submitted = _request(
            key,
            "",
            {
                "text": text,
                "model": "pangram-4",
                "public_dashboard_link": False,
            },
        )
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise PangramProxyError("Pangram rejected your API key.", status_code=401) from exc
        if exc.code == 402:
            raise PangramProxyError("Pangram account has insufficient credits.", status_code=402) from exc
        if exc.code == 429:
            raise PangramProxyError("Pangram rate limit reached. Try again shortly.", status_code=429) from exc
        if exc.code in (400, 422):
            raise PangramProxyError("Pangram could not score this text.", status_code=400) from exc
        raise PangramProxyError(f"Pangram returned HTTP {exc.code}.", status_code=502) from exc
    except Exception as exc:
        raise PangramProxyError("Could not reach Pangram right now.", status_code=502) from exc

    task_id = str(submitted.get("task_id") or "").strip()
    if not task_id:
        raise PangramProxyError("Pangram did not return a task ID.", status_code=502)

    deadline = time.monotonic() + float(poll_timeout_s)
    while True:
        try:
            result = _request(key, "/" + quote(task_id, safe=""))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise PangramProxyError("Pangram rejected your API key.", status_code=401) from exc
            raise PangramProxyError(f"Pangram polling failed (HTTP {exc.code}).", status_code=502) from exc
        except Exception as exc:
            raise PangramProxyError("Timed out while waiting for Pangram.", status_code=502) from exc

        stage = result.get("stage")
        if stage in ("STAGE_SUCCESS", "STAGE_FAILED"):
            return summarize_pangram_result(result)
        if time.monotonic() >= deadline:
            raise PangramProxyError("Pangram is still processing. Please try again in a moment.", status_code=504)
        time.sleep(0.5)
