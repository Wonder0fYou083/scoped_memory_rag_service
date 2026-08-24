#!/usr/bin/env python3
"""Deterministic acceptance benchmark for vector-free keyed retrieval."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import statistics

from scientific_cases import build_cases
from scoped_memory.retrieval.keyed_service import KeyedMemoryRetrievalService
from scoped_memory.storage.in_memory import InMemoryMemoryRepository


async def run() -> dict[str, object]:
    repository = InMemoryMemoryRepository()
    cases = [case for case in build_cases() if case.expected and case.query]
    for case in cases:
        repository.upsert(case.expected, now=case.session.started_at)
    service = KeyedMemoryRetrievalService(repository=repository)
    latencies = []
    matches = 0
    forbidden = 0
    for case in cases:
        result = await service.retrieve(case.query, at=case.session.started_at)
        latencies.append(result.latency_ms)
        if result.hits and result.hits[0].memory.key == case.expected.to_key():
            matches += 1
        forbidden += any(
            hit.memory.key.user_id != case.query.user_id for hit in result.hits
        )
    ordered = sorted(latencies)
    return {
        "benchmark": "keyed-personal-memory-retrieval",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "queries": len(cases),
        "recall_at_1": matches / len(cases),
        "forbidden_scope_hit_rate": forbidden / len(cases),
        "latency_ms": {
            "p50": statistics.median(ordered),
            "p95": ordered[int(len(ordered) * 0.95) - 1],
            "max": max(ordered),
        },
        "note": (
            "In-memory deterministic routing gate. Run the SQLite corpus profile "
            "separately to include indexed database I/O."
        ),
    }


def main() -> None:
    print(json.dumps(asyncio.run(run()), indent=2))


if __name__ == "__main__":
    main()
