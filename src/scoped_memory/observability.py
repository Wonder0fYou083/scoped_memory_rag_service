from __future__ import annotations

import json
import logging
from collections import Counter, deque
from datetime import datetime, timezone
from threading import RLock


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in ("request_id", "method", "path", "status_code", "latency_ms"):
            if hasattr(record, name):
                payload[name] = getattr(record, name)
        return json.dumps(payload, separators=(",", ":"))


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())


class MetricsRegistry:
    def __init__(self) -> None:
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._latencies: deque[float] = deque(maxlen=10_000)
        self._rerank_fallbacks = 0
        self._lock = RLock()

    def observe_request(
        self, *, method: str, path: str, status_code: int, latency_ms: float
    ) -> None:
        with self._lock:
            self._requests[(method, path, status_code)] += 1
            self._latencies.append(latency_ms)

    def observe_rerank_fallback(self) -> None:
        with self._lock:
            self._rerank_fallbacks += 1

    def render(self) -> str:
        with self._lock:
            lines = [
                "# HELP scoped_memory_http_requests_total HTTP requests.",
                "# TYPE scoped_memory_http_requests_total counter",
            ]
            for (method, path, status), count in sorted(self._requests.items()):
                lines.append(
                    "scoped_memory_http_requests_total"
                    f'{{method="{method}",path="{path}",status="{status}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP scoped_memory_http_latency_ms_sum Sum of request latency.",
                    "# TYPE scoped_memory_http_latency_ms_sum counter",
                    f"scoped_memory_http_latency_ms_sum {sum(self._latencies)}",
                    "# HELP scoped_memory_http_latency_ms_count Count of latency observations.",
                    "# TYPE scoped_memory_http_latency_ms_count counter",
                    f"scoped_memory_http_latency_ms_count {len(self._latencies)}",
                    "# HELP scoped_memory_rerank_fallbacks_total Reranker fallbacks.",
                    "# TYPE scoped_memory_rerank_fallbacks_total counter",
                    f"scoped_memory_rerank_fallbacks_total {self._rerank_fallbacks}",
                ]
            )
        return "\n".join(lines) + "\n"
