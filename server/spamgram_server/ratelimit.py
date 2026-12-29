"""Thread-safe per-IP sliding-window rate limiter for public API protection."""

from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window token/request counter."""

    def __init__(self, *, max_events: int, window_seconds: float, max_keys: int = 20_000) -> None:
        self.max_events = max(1, int(max_events))
        self.window_seconds = max(1.0, float(window_seconds))
        self.max_keys = max(100, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[tuple[float, int]]] = {}
        self._counts: dict[str, int] = {}

    def allow(self, key: str, cost: int = 1) -> tuple[bool, int]:
        """Consume `cost` units for `key`. Returns `(allowed, retry_after_seconds)`."""
        c = max(1, int(cost))
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._buckets) >= self.max_keys and key not in self._buckets:
                # Prune oldest stale buckets
                stale = [
                    k for k, dq in self._buckets.items()
                    if not dq or dq[-1][0] < cutoff
                ]
                for k in stale[: max(1, len(stale))]:
                    self._buckets.pop(k, None)
                    self._counts.pop(k, None)
                if len(self._buckets) >= self.max_keys:
                    oldest_k = next(iter(self._buckets))
                    self._buckets.pop(oldest_k, None)
                    self._counts.pop(oldest_k, None)

            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
                self._counts[key] = 0

            cur = self._counts[key]
            while dq and dq[0][0] <= cutoff:
                _, old_cost = dq.popleft()
                cur -= old_cost
            if cur < 0:
                cur = 0

            if cur + c > self.max_events:
                self._counts[key] = cur
                retry = int(max(1.0, (dq[0][0] + self.window_seconds - now))) if dq else int(self.window_seconds)
                return False, retry

            dq.append((now, c))
            self._counts[key] = cur + c
            return True, 0
