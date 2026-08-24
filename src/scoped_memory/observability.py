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
        self._retrieval_modes: Counter[str] = Counter()
        self._route_sources: Counter[str] = Counter()
        self._retrieval_stage_sum: Counter[tuple[str, str]] = Counter()
        self._retrieval_stage_count: Counter[tuple[str, str]] = Counter()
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

    def observe_retrieval(self, result) -> None:
        with self._lock:
            self._retrieval_modes[result.retrieval_mode] += 1
            self._route_sources[result.route_source] += 1
            stages = (("total", result.latency_ms), *result.stage_latency_ms)
            for stage, latency in stages:
                key = (result.retrieval_mode, stage)
                self._retrieval_stage_sum[key] += latency
                self._retrieval_stage_count[key] += 1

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
            lines.extend(
                [
                    "# HELP scoped_memory_retrieval_mode_total Retrievals by mode.",
                    "# TYPE scoped_memory_retrieval_mode_total counter",
                ]
            )
            for mode, count in sorted(self._retrieval_modes.items()):
                lines.append(
                    f'scoped_memory_retrieval_mode_total{{mode="{mode}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP scoped_memory_retrieval_route_total Retrievals by route source.",
                    "# TYPE scoped_memory_retrieval_route_total counter",
                ]
            )
            for source, count in sorted(self._route_sources.items()):
                lines.append(
                    "scoped_memory_retrieval_route_total"
                    f'{{source="{source}"}} {count}'
                )
            for mode, stage in sorted(self._retrieval_stage_count):
                lines.append(
                    "scoped_memory_retrieval_stage_latency_ms_sum"
                    f'{{mode="{mode}",stage="{stage}"}} '
                    f"{self._retrieval_stage_sum[(mode, stage)]}"
                )
                lines.append(
                    "scoped_memory_retrieval_stage_latency_ms_count"
                    f'{{mode="{mode}",stage="{stage}"}} '
                    f"{self._retrieval_stage_count[(mode, stage)]}"
                )
        return "\n".join(lines) + "\n"
