from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from scientific_cases import build_cases
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.retrieval.filters import ScopeFilter
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.storage.postgres import PostgresMemoryRepository


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(len(ordered) * fraction) - 1))]


async def run(database_url: str) -> dict[str, object]:
    cases = [case for case in build_cases() if case.expected and case.query]
    users = sorted({case.expected.user_id for case in cases})
    embedder = HashingEmbeddingProvider()
    repository = PostgresMemoryRepository(
        database_url, vector_dimensions=embedder.dimensions, max_pool_size=12
    )
    now = datetime.now(timezone.utc)
    try:
        for user_id in users:
            repository.delete_user_data(user_id=user_id)
        vectors = await embedder.embed(
            [
                f"{case.expected.slot}: {case.expected.value}. {case.expected.content}"
                for case in cases
            ]
        )
        expected_ids = {}
        for case, vector in zip(cases, vectors, strict=True):
            stored = repository.upsert(
                case.expected,
                now=now,
                embedding=vector,
                embedding_model=embedder.model_name,
            )
            expected_ids[case.case_id] = stored.memory_id
        service = MemoryRetrievalService(
            repository=repository,
            embedder=embedder,
            reranker=LocalLexicalReranker(),
        )
        recall_1 = recall_5 = forbidden = returned = 0
        latencies: list[float] = []
        for case in cases:
            result = await service.retrieve(case.query, at=now)
            ids = [hit.memory.memory_id for hit in result.hits]
            recall_1 += bool(ids and ids[0] == expected_ids[case.case_id])
            recall_5 += expected_ids[case.case_id] in ids
            allowed = {
                item.memory_id
                for item in ScopeFilter().apply(
                    [hit.memory for hit in result.hits], query=case.query, at=now
                )
            }
            forbidden += sum(item not in allowed for item in ids)
            returned += len(ids)
            latencies.append(result.latency_ms)

        concurrent_started = perf_counter()
        concurrent = await asyncio.gather(
            *(service.retrieve(case.query, at=now) for case in cases)
        )
        concurrent_wall = perf_counter() - concurrent_started
        return {
            "benchmark": "postgres-pgvector-retrieval",
            "mode": "postgres-pgvector-with-local-models",
            "queries": len(cases),
            "memories": len(cases),
            "recall_at_1": recall_1 / len(cases),
            "recall_at_5": recall_5 / len(cases),
            "forbidden_scope_hit_rate": forbidden / max(1, returned),
            "latency_ms": {
                "mean": statistics.fmean(latencies),
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
            },
            "concurrency": {
                "requests": len(concurrent),
                "wall_time_ms": concurrent_wall * 1_000,
                "requests_per_second": len(concurrent) / concurrent_wall,
                "p95_request_latency_ms": percentile(
                    [item.latency_ms for item in concurrent], 0.95
                ),
            },
            "note": "Uses real PostgreSQL/pgvector I/O with deterministic local embedding/reranking.",
        }
    finally:
        for user_id in users:
            repository.delete_user_data(user_id=user_id)
        repository.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args.database_url))
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
