from __future__ import annotations

from collections import defaultdict, deque
from threading import RLock
from time import monotonic


class RateLimitExceeded(RuntimeError):
    pass


class SlidingWindowRateLimiter:
    def __init__(self, requests_per_minute: int = 600) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self._limit = requests_per_minute
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = RLock()

    def check(self, principal: str, *, now: float | None = None) -> None:
        timestamp = monotonic() if now is None else now
        cutoff = timestamp - 60.0
        with self._lock:
            window = self._requests[principal]
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self._limit:
                raise RateLimitExceeded("rate limit exceeded")
            window.append(timestamp)
