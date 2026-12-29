"""Ephemeral in-memory LRU+TTL cache for public post scores.

Never persists posts, browsing activity, or training logs to disk.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Any


class EphemeralScoreCache:
    """Thread-safe in-memory score cache with bounded size and TTL expiration."""

    def __init__(self, *, max_entries: int = 20_000, ttl_seconds: float = 86_400.0) -> None:
        self.max_entries = max(100, int(max_entries))
        self.ttl_seconds = max(60.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, str, dict[str, Any]]] = OrderedDict()

    @staticmethod
    def hash_text(cleaned_text: str, raw_text: str = "") -> str:
        basis = cleaned_text if cleaned_text else str(raw_text or "")
        return hashlib.sha256(basis.encode("utf-8")).hexdigest()

    @staticmethod
    def make_key(tweet_id: str, text_sha256: str, model_key: str) -> str:
        return f"{tweet_id}:{text_sha256}:{model_key}"

    def _evict_expired_locked(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        while self._entries:
            oldest_key, (ts, _, _) = next(iter(self._entries.items()))
            if ts >= cutoff:
                break
            self._entries.pop(oldest_key, None)

    def get_many(self, keys: list[str]) -> dict[str, dict[str, Any]]:
        if not keys:
            return {}
        now = time.monotonic()
        cutoff = now - self.ttl_seconds
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            self._evict_expired_locked(now)
            for k in keys:
                item = self._entries.get(k)
                if item is None:
                    continue
                ts, _, row = item
                if ts < cutoff:
                    self._entries.pop(k, None)
                    continue
                self._entries.move_to_end(k)
                out[k] = dict(row)
        return out

    def put_many(self, entries: list[tuple[str, str, dict[str, Any]]]) -> None:
        """Store `(cache_key, author_handle_lower, scored_row)` pairs in memory."""
        if not entries:
            return
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            for key, handle_lower, row in entries:
                stored = {k: v for k, v in row.items() if k != "cached"}
                self._entries[key] = (now, handle_lower, stored)
                self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def get_author_tweets(self, handle: str, model_key: str, *, limit: int = 100) -> list[dict[str, Any]]:
        lower = str(handle or "").lstrip("@").strip().lower()
        if not lower:
            return []
        capped = max(1, min(int(limit), 200))
        now = time.monotonic()
        cutoff = now - self.ttl_seconds
        suffix = f":{model_key}"
        matched: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        with self._lock:
            self._evict_expired_locked(now)
            for key, (ts, h, row) in reversed(self._entries.items()):
                if ts < cutoff or h != lower or not key.endswith(suffix):
                    continue
                if not row.get("scorable"):
                    continue
                tid = str(row.get("id") or "")
                if not tid or tid in seen_ids:
                    continue
                seen_ids.add(tid)
                rec = dict(row)
                rec["cached"] = True
                matched.append(rec)
                if len(matched) >= capped:
                    break
        return matched

    def stats(self) -> dict[str, int]:
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            authors = {h for _, (_, h, _) in self._entries.items() if h}
            return {
                "cached_posts": len(self._entries),
                "cached_authors": len(authors),
            }
